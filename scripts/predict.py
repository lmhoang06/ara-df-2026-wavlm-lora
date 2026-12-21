import argparse
import gc
import os
import sys
import time
import zipfile
from pathlib import Path

import torch
from datasets import load_dataset
from huggingface_hub import snapshot_download
from huggingface_hub.utils import HfHubHTTPError
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset import HuggingFaceAudioIterableDataset, collate_fn
from src.model import AudioDeepfakeClassifier
from src.utils import chunk_waveform, load_checkpoint, load_config, set_seed

TRACK_MAP = {
    "track1": ("track-1_test", "track1_preds.csv", "final_submission_sub1.zip"),
    "track2": ("track-2_test", "track2_preds.csv", "final_submission_sub2.zip"),
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Track 1 and Track 2 inference for ArA-DF 2026."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(REPO_ROOT / "configs" / "wavlm_lora_ocsoftmax.yaml"),
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to trained checkpoint (trainable-only or full state_dict).",
    )
    parser.add_argument(
        "--dataset-dir",
        type=str,
        default="./dataset",
        help="Local cache directory for downloaded HuggingFace test tarballs.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./predictions",
        help="Directory to write prediction CSVs and submission ZIPs.",
    )
    parser.add_argument(
        "--tracks",
        nargs="+",
        choices=["track1", "track2"],
        default=["track1", "track2"],
        help="Which test tracks to run inference on.",
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip HuggingFace snapshot_download if tarballs are already present.",
    )
    parser.add_argument(
        "--hf-workers",
        type=int,
        default=2,
        help="Max concurrent HuggingFace download workers (lower avoids HTTP 429).",
    )
    parser.add_argument(
        "--hf-retries",
        type=int,
        default=5,
        help="Max retry attempts with exponential backoff on HuggingFace HTTP 429.",
    )
    parser.add_argument(
        "--hf-token",
        type=str,
        default=None,
        help="Optional HuggingFace token (defaults to HF_TOKEN env var).",
    )
    return parser.parse_args()


def download_test_tarballs(repo_id, patterns, local_dir, max_workers=2, max_retries=5, token=None):
    token = token or os.environ.get("HF_TOKEN")
    wait_sec = 30
    for attempt in range(1, max_retries + 1):
        try:
            snapshot_download(
                repo_id=repo_id,
                repo_type="dataset",
                allow_patterns=patterns,
                local_dir=local_dir,
                max_workers=max_workers,
                token=token,
            )
            return
        except HfHubHTTPError as e:
            status = getattr(getattr(e, "response", None), "status_code", None)
            if status == 429 and attempt < max_retries:
                print(
                    f"Hit HuggingFace HTTP 429 (attempt {attempt}/{max_retries}). "
                    f"Waiting {wait_sec}s before resuming download..."
                )
                time.sleep(wait_sec)
                wait_sec = min(wait_sec * 2, 300)
            else:
                raise


@torch.no_grad()
def predict_track(model, dataloader, device, config, output_csv):
    model.eval()

    chunk_sec = config["evaluation"].get("eval_chunk_sec", 4.0)
    overlap_sec = config["evaluation"].get("eval_overlap_sec", None)
    sub_batch_size = config["evaluation"].get("sub_batch_size", 16)
    sample_rate = config["data"]["sample_rate"]

    chunk_samples = int(chunk_sec * sample_rate)
    overlap_samples = (
        int(overlap_sec * sample_rate) if overlap_sec is not None else None
    )

    device_type = "cuda" if device.type == "cuda" else "cpu"
    autocast_enabled = device_type == "cuda"
    amp_dtype = torch.bfloat16
    if device_type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    pbar = tqdm(
        dataloader,
        desc=f"Predicting {os.path.basename(output_csv)}",
        mininterval=15.0,
        miniters=50,
        dynamic_ncols=False,
    )
    with open(output_csv, "w", encoding="utf-8") as f:
        f.write("audio_id,logit\n")
        for step, batch in enumerate(pbar, start=1):
            waveforms, _, rel_lengths, _, audio_ids = batch
            max_len = waveforms.shape[1]

            flat_chunks = []
            file_chunk_indices = []
            current_idx = 0
            for i in range(waveforms.shape[0]):
                real_length = max(1, int(rel_lengths[i].item() * max_len))
                w = waveforms[i, :real_length]
                chunks = chunk_waveform(w, chunk_samples, overlap_samples)
                num_chunks = chunks.shape[0]
                flat_chunks.append(chunks)
                file_chunk_indices.append((current_idx, current_idx + num_chunks))
                current_idx += num_chunks

            flat_chunks = torch.cat(flat_chunks, dim=0).to(device)

            flat_embeddings = []
            for offset in range(0, flat_chunks.shape[0], sub_batch_size):
                sub_chunks = flat_chunks[offset : offset + sub_batch_size]
                with torch.amp.autocast(
                    device_type=device_type, dtype=amp_dtype, enabled=autocast_enabled
                ):
                    sub_emb = model.backend(model.frontend(sub_chunks))
                flat_embeddings.append(sub_emb)
            flat_embeddings = torch.cat(flat_embeddings, dim=0)

            for i in range(waveforms.shape[0]):
                start_idx, end_idx = file_chunk_indices[i]
                file_embeddings = flat_embeddings[start_idx:end_idx]
                mean_embedding = file_embeddings.mean(dim=0, keepdim=True)
                with torch.amp.autocast(
                    device_type=device_type, dtype=amp_dtype, enabled=autocast_enabled
                ):
                    logit = model.head(mean_embedding)
                f.write(f"{audio_ids[i]},{logit.item()}\n")

            if step % 50 == 0:
                f.flush()

            del waveforms, rel_lengths, flat_chunks, flat_embeddings
            if step % 100 == 0:
                gc.collect()
                if device_type == "cuda":
                    torch.cuda.empty_cache()

    gc.collect()
    if device_type == "cuda":
        torch.cuda.empty_cache()


def main():
    args = parse_args()
    config = load_config(args.config)
    set_seed(config["training"].get("seed", 42))

    req_device = config["evaluation"].get("device", "cuda")
    device = torch.device(req_device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = AudioDeepfakeClassifier(config)
    print(f"Loading checkpoint: {args.checkpoint}")
    meta = load_checkpoint(model, args.checkpoint, map_location="cpu")
    if meta:
        print(f"Checkpoint metadata: {meta}")
    model = model.to(device)

    os.makedirs(args.dataset_dir, exist_ok=True)
    os.makedirs(args.output_dir, exist_ok=True)

    repo_id = config["data"].get("repo_id", "ArabicSpeech/ArA-DF-2026")
    if not args.skip_download:
        patterns = [f"data/{TRACK_MAP[t][0]}/*.tar" for t in args.tracks]
        print(
            f"Downloading test tarballs from {repo_id}: {patterns} "
            f"(max_workers={args.hf_workers})"
        )
        download_test_tarballs(
            repo_id=repo_id,
            patterns=patterns,
            local_dir=args.dataset_dir,
            max_workers=args.hf_workers,
            max_retries=args.hf_retries,
            token=args.hf_token,
        )

    batch_size = args.batch_size or config["evaluation"].get("predict_batch_size", 48)

    for track_key in args.tracks:
        track_name, csv_name, zip_name = TRACK_MAP[track_key]
        tar_pattern = os.path.join(args.dataset_dir, f"data/{track_name}/*.tar")
        print(f"\n--- Processing {track_name} ({tar_pattern}) ---")

        dataset = load_dataset(
            "webdataset", data_files={"test": tar_pattern}, streaming=True
        )
        test_ds = HuggingFaceAudioIterableDataset(
            dataset["test"],
            label_map=None,
            max_duration_sec=config["data"]["max_duration_sec"],
            sample_rate=config["data"]["sample_rate"],
            is_test=True,
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=args.num_workers,
        )

        output_csv = os.path.join(args.output_dir, csv_name)
        predict_track(model, test_loader, device, config, output_csv)
        print(f"Saved predictions to {output_csv}")

        output_zip = os.path.join(args.output_dir, zip_name)
        with zipfile.ZipFile(output_zip, "w", zipfile.ZIP_DEFLATED) as zipf:
            zipf.write(output_csv, arcname=csv_name)
        print(f"Created submission archive: {output_zip}")


if __name__ == "__main__":
    main()
