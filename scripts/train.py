import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset import (
    HuggingFaceAudioDataset,
    LocalAudioDeepfakeDataset,
    collate_fn,
)
from src.model import AudioDeepfakeClassifier
from src.utils import (
    chunk_waveform,
    compute_eer,
    load_config,
    save_checkpoint,
    seed_worker,
    set_seed,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train WavLM Large + LoRA + ASP + OC-Softmax for ArA-DF 2026."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(REPO_ROOT / "configs" / "wavlm_lora_ocsoftmax.yaml"),
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--data-source",
        type=str,
        choices=["hf", "local"],
        default="hf",
        help="Load train/dev directly from HuggingFace ('hf') or extracted local dir ('local').",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="dataset",
        help="Local dataset root containing data/{train,dev}/*.flac and metadata/{train,dev}.parquet.",
    )
    parser.add_argument(
        "--musan-dir",
        type=str,
        default=None,
        help="Override MUSAN directory path from config.",
    )
    parser.add_argument(
        "--rir-dir",
        type=str,
        default=None,
        help="Override RIRS_NOISES directory path from config.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Override output directory for checkpoints and logs.",
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--save-full-checkpoint",
        action="store_true",
        help="Also save full ~1.2GB model state_dict alongside lightweight trainable-only checkpoint.",
    )
    return parser.parse_args()


def build_dataloaders(config, args):
    sample_rate = config["data"]["sample_rate"]
    max_duration_sec = config["data"]["max_duration_sec"]
    eval_chunk_sec = config["evaluation"]["eval_chunk_sec"]
    batch_size = config["data"]["batch_size"]
    eval_batch_size = config["evaluation"]["batch_size"]
    num_workers = config["data"]["num_workers"]

    if args.data_source == "local":
        data_dir = os.path.join(args.data_dir, "data")
        metadata_dir = os.path.join(args.data_dir, "metadata")
        print(f"Loading local dataset from {args.data_dir}...")
        train_ds = LocalAudioDeepfakeDataset(
            metadata_path=os.path.join(metadata_dir, "train.parquet"),
            data_dir=data_dir,
            split_name="train",
            max_duration_sec=max_duration_sec,
            sample_rate=sample_rate,
            is_test=False,
            augment=True,
            config=config,
        )
        dev_ds = LocalAudioDeepfakeDataset(
            metadata_path=os.path.join(metadata_dir, "dev.parquet"),
            data_dir=data_dir,
            split_name="dev",
            max_duration_sec=eval_chunk_sec,
            sample_rate=sample_rate,
            is_test=False,
            augment=False,
            config=config,
        )
    else:
        repo_id = config["data"].get("repo_id", "ArabicSpeech/ArA-DF-2026")
        print(f"Loading metadata labels from HuggingFace: {repo_id}...")
        metadata_ds = load_dataset(repo_id, streaming=False)
        label_map = {}
        for split in ("train", "dev"):
            for item in metadata_ds[split]:
                label_map[item["id"]] = item["label"]

        print(f"Loading WebDataset tarballs from HuggingFace: {repo_id}...")
        data_files = {
            "train": f"hf://datasets/{repo_id}/data/train/*.tar",
            "dev": f"hf://datasets/{repo_id}/data/dev/*.tar",
        }
        hf_ds = load_dataset("webdataset", data_files=data_files, streaming=False)

        train_ds = HuggingFaceAudioDataset(
            hf_ds["train"],
            label_map=label_map,
            max_duration_sec=max_duration_sec,
            sample_rate=sample_rate,
            is_test=False,
            augment=True,
            config=config,
        )
        dev_ds = HuggingFaceAudioDataset(
            hf_ds["dev"],
            label_map=label_map,
            max_duration_sec=eval_chunk_sec,
            sample_rate=sample_rate,
            is_test=False,
            augment=False,
            config=config,
        )

    seed = config["training"].get("seed", 42)
    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=generator,
    )
    dev_loader = DataLoader(
        dev_ds,
        batch_size=eval_batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
    )
    return train_loader, dev_loader


def train_epoch(model, dataloader, optimizer, scheduler, device, config):
    model.train()
    total_loss = 0.0
    accum_steps = config["training"].get("gradient_accumulation_steps", 1)
    optimizer.zero_grad()

    device_type = "cuda" if device.type == "cuda" else "cpu"
    use_bf16 = device_type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    autocast_enabled = device_type == "cuda"
    scaler = torch.amp.GradScaler(
        device=device_type, enabled=(device_type == "cuda" and not use_bf16)
    )

    pbar = tqdm(dataloader, desc="Training")
    for step, batch in enumerate(pbar):
        waveforms, attention_mask, rel_lengths, labels, _ = batch
        waveforms = waveforms.to(device, non_blocking=True)
        attention_mask = attention_mask.to(device, non_blocking=True)
        rel_lengths = rel_lengths.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast(
            device_type=device_type, dtype=amp_dtype, enabled=autocast_enabled
        ):
            loss, _ = model(
                waveforms,
                attention_mask=attention_mask,
                lengths=rel_lengths,
                labels=labels,
            )
            loss = loss / accum_steps

        scaler.scale(loss).backward()

        if (step + 1) % accum_steps == 0 or (step + 1) == len(dataloader):
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            if scheduler is not None:
                scheduler.step()

        step_loss = loss.item() * accum_steps
        total_loss += step_loss
        pbar.set_postfix(loss=f"{step_loss:.4f}")

    return total_loss / len(dataloader)


@torch.no_grad()
def eval_epoch(model, dataloader, device, config):
    model.eval()
    total_loss = 0.0
    all_scores = []
    all_labels = []
    all_audio_ids = []

    chunk_sec = config["evaluation"].get("eval_chunk_sec", 4.0)
    overlap_sec = config["evaluation"].get("eval_overlap_sec", None)
    sub_batch_size = config["evaluation"].get("sub_batch_size", 16)
    sample_rate = config["data"]["sample_rate"]

    chunk_samples = int(chunk_sec * sample_rate)
    overlap_samples = (
        int(overlap_sec * sample_rate) if overlap_sec is not None else None
    )

    device_type = "cuda" if device.type == "cuda" else "cpu"
    use_bf16 = device_type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    autocast_enabled = device_type == "cuda"

    pbar = tqdm(dataloader, desc="Evaluating")
    for batch in pbar:
        waveforms, _, rel_lengths, labels, audio_ids = batch
        labels = labels.to(device, non_blocking=True)

        batch_loss = 0.0
        max_len = waveforms.shape[1]

        batch_chunks = []
        file_chunk_indices = []
        current_idx = 0
        for i in range(waveforms.shape[0]):
            real_length = max(1, int(rel_lengths[i].item() * max_len))
            w = waveforms[i, :real_length]
            chunks = chunk_waveform(w, chunk_samples, overlap_samples)
            batch_chunks.append(chunks)
            num_chunks = chunks.shape[0]
            file_chunk_indices.append((current_idx, current_idx + num_chunks))
            current_idx += num_chunks

        all_chunks = torch.cat(batch_chunks, dim=0)
        all_embeddings = []
        for j in range(0, all_chunks.shape[0], sub_batch_size):
            sub_chunks = all_chunks[j : j + sub_batch_size].to(device)
            with torch.amp.autocast(
                device_type=device_type, dtype=amp_dtype, enabled=autocast_enabled
            ):
                sub_embeddings = model.backend(model.frontend(sub_chunks))
            all_embeddings.append(sub_embeddings)
        all_embeddings = torch.cat(all_embeddings, dim=0)

        for i in range(waveforms.shape[0]):
            start_idx, end_idx = file_chunk_indices[i]
            file_embeddings = all_embeddings[start_idx:end_idx]
            mean_embedding = file_embeddings.mean(dim=0, keepdim=True)
            with torch.amp.autocast(
                device_type=device_type, dtype=amp_dtype, enabled=autocast_enabled
            ):
                loss, score = model.head(mean_embedding, labels=labels[i : i + 1])

            batch_loss += loss.item()
            all_scores.append(score.item())
            all_labels.append(labels[i].item())
            all_audio_ids.append(audio_ids[i])

        total_loss += batch_loss / waveforms.shape[0]

    avg_loss = total_loss / len(dataloader)
    all_scores = np.array(all_scores)
    all_labels = np.array(all_labels)
    global_eer, _ = compute_eer(all_labels, all_scores)

    family_scores = defaultdict(list)
    family_labels = defaultdict(list)
    for score, label, audio_id in zip(all_scores, all_labels, all_audio_ids):
        family = str(audio_id).split("_")[0]
        family_scores[family].append(score)
        family_labels[family].append(label)

    family_eers = {}
    for family in sorted(family_scores):
        if len(set(family_labels[family])) > 1:
            eer, _ = compute_eer(
                np.array(family_labels[family]), np.array(family_scores[family])
            )
            family_eers[family] = eer
        else:
            family_eers[family] = float("nan")

    return avg_loss, global_eer, family_eers


def main():
    args = parse_args()
    config = load_config(args.config)

    if args.musan_dir is not None:
        config["augmentations"]["musan_dir"] = args.musan_dir
    if args.rir_dir is not None:
        config["augmentations"]["rir_dir"] = args.rir_dir
    if args.output_dir is not None:
        config["training"]["output_dir"] = args.output_dir
    if args.batch_size is not None:
        config["data"]["batch_size"] = args.batch_size
        config["evaluation"]["batch_size"] = args.batch_size
    if args.grad_accum is not None:
        config["training"]["gradient_accumulation_steps"] = args.grad_accum
    if args.num_workers is not None:
        config["data"]["num_workers"] = args.num_workers
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs
    if args.seed is not None:
        config["training"]["seed"] = args.seed

    seed = config["training"].get("seed", 42)
    set_seed(seed)

    import peft
    import transformers

    req_device = config["training"].get("device", "cuda")
    device = torch.device(req_device if torch.cuda.is_available() else "cpu")
    print(
        f"Using device: {device} | torch={torch.__version__} | "
        f"transformers={transformers.__version__} | peft={peft.__version__}"
    )

    train_loader, dev_loader = build_dataloaders(config, args)

    model = AudioDeepfakeClassifier(config).to(device)
    print(f"WavLM internal layerdrop: {model.frontend.wavlm.config.layerdrop}")
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"Parameters: {trainable_params:,} trainable / {total_params:,} total "
        f"({100.0 * trainable_params / total_params:.2f}%)"
    )

    layer_weights_params = []
    base_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "layer_weights" in name:
            layer_weights_params.append(param)
        else:
            base_params.append(param)

    base_lr = float(config["training"]["learning_rate"])
    layer_weights_lr = float(config["training"].get("layer_weights_lr", base_lr))
    weight_decay = float(config["training"]["weight_decay"])

    optimizer = torch.optim.AdamW(
        [
            {"params": base_params, "lr": base_lr},
            {"params": layer_weights_params, "lr": layer_weights_lr},
        ],
        weight_decay=weight_decay,
    )

    epochs = config["training"]["epochs"]
    if config["training"].get("use_scheduler", False):
        from transformers import get_linear_schedule_with_warmup

        accum_steps = config["training"].get("gradient_accumulation_steps", 1)
        total_steps = (len(train_loader) // accum_steps) * epochs
        warmup_steps = int(0.1 * total_steps)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )
    else:
        scheduler = None

    output_dir = config["training"]["output_dir"]
    os.makedirs(output_dir, exist_ok=True)

    best_eer = float("inf")
    history = []

    for epoch in range(1, epochs + 1):
        print(f"\nEpoch {epoch}/{epochs}")
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, device, config)
        print(f"Train Loss: {train_loss:.4f}")

        val_loss, global_eer, family_eers = eval_epoch(model, dev_loader, device, config)
        print(f"Val Loss: {val_loss:.4f} | Global Val EER: {global_eer * 100:.2f}%")
        for family, eer in family_eers.items():
            if not np.isnan(eer):
                print(f"  -> {family} EER: {eer * 100:.2f}%")

        epoch_record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "global_val_eer": global_eer,
            "family_eers": {
                k: (None if np.isnan(v) else v) for k, v in family_eers.items()
            },
        }
        history.append(epoch_record)

        if global_eer < best_eer:
            best_eer = global_eer
            best_path = os.path.join(output_dir, "best_model.pth")
            save_checkpoint(
                model,
                best_path,
                trainable_only=True,
                metadata=epoch_record,
            )
            print(f"Saved best trainable checkpoint to {best_path}")

            if args.save_full_checkpoint:
                full_path = os.path.join(output_dir, "best_model_full.pth")
                save_checkpoint(model, full_path, trainable_only=False)
                print(f"Saved best full checkpoint to {full_path}")

        if config["training"].get("save_every_epoch", False):
            epoch_path = os.path.join(output_dir, f"model_epoch_{epoch}.pth")
            save_checkpoint(
                model,
                epoch_path,
                trainable_only=True,
                metadata=epoch_record,
            )

    history_path = os.path.join(output_dir, "training_history.json")
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"\nTraining complete. Best Global Val EER: {best_eer * 100:.2f}%")
    print(f"Saved training history to {history_path}")


if __name__ == "__main__":
    main()
