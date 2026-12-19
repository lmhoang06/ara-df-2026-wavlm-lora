import argparse
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from scipy.stats import pearsonr, spearmanr
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset import HuggingFaceAudioIterableDataset, collate_fn
from src.model import AudioDeepfakeClassifier
from src.utils import chunk_waveform, load_config, set_seed


def load_reference_map(path):
    path = Path(path)
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path, "r") as zf:
            csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
            with zf.open(csv_names[0]) as f:
                df = pd.read_csv(f)
    else:
        df = pd.read_csv(path)
    return dict(zip(df["audio_id"], df["logit"]))


def cache_first_n_samples(dataset_dir, track_name, config, max_samples, batch_size):
    tar_pattern = str(Path(dataset_dir) / f"data/{track_name}/*.tar")
    print(f"Caching first {max_samples} audio samples from {tar_pattern}...")
    ds = load_dataset("webdataset", data_files={"test": tar_pattern}, streaming=True)
    test_ds = HuggingFaceAudioIterableDataset(
        ds["test"],
        label_map=None,
        max_duration_sec=config["data"]["max_duration_sec"],
        sample_rate=config["data"]["sample_rate"],
        is_test=True,
    )
    loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    cached = []
    seen = 0
    for waveforms, _, rel_lengths, _, audio_ids in tqdm(loader, desc="Caching samples"):
        max_len = waveforms.shape[1]
        for i in range(waveforms.shape[0]):
            real_len = max(1, int(rel_lengths[i].item() * max_len))
            cached.append((waveforms[i, :real_len].clone(), audio_ids[i]))
            seen += 1
            if seen >= max_samples:
                return cached
    return cached


def infer_config_from_state_dict(state_dict, base_config):
    cfg = {
        k: (dict(v) if isinstance(v, dict) else v) for k, v in base_config.items()
    }
    cfg["model"] = {
        "wavlm": dict(base_config["model"]["wavlm"]),
        "lora": dict(base_config["model"]["lora"]),
        "asp": dict(base_config["model"].get("asp", {})),
        "ocsoftmax": dict(base_config["model"].get("ocsoftmax", {})),
    }

    keys = list(state_dict.keys())
    target_modules = []
    for mod in ("q_proj", "k_proj", "v_proj", "out_proj"):
        if any(f".{mod}.lora_A." in k for k in keys):
            target_modules.append(mod)
    if target_modules:
        cfg["model"]["lora"]["target_modules"] = target_modules

    for k in keys:
        if "q_proj.lora_A.default.weight" in k:
            cfg["model"]["lora"]["r"] = int(state_dict[k].shape[0])
            break

    has_layer_weights = any("layer_weights" in k for k in keys)
    cfg["model"]["wavlm"]["layer_selection"] = (
        "weighted_sum" if has_layer_weights else "last_layer"
    )
    return cfg


@torch.no_grad()
def score_cached_samples(model, cached_samples, device, config):
    model.eval()
    chunk_samples = int(config["evaluation"].get("eval_chunk_sec", 4.0) * config["data"]["sample_rate"])
    overlap_sec = config["evaluation"].get("eval_overlap_sec", None)
    overlap_samples = int(overlap_sec * config["data"]["sample_rate"]) if overlap_sec is not None else None
    sub_batch_size = config["evaluation"].get("sub_batch_size", 16)

    device_type = "cuda" if device.type == "cuda" else "cpu"
    use_bf16 = device_type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    autocast_enabled = device_type == "cuda"

    flat_chunks = []
    file_ranges = []
    idx = 0
    for w, _ in cached_samples:
        chunks = chunk_waveform(w, chunk_samples, overlap_samples)
        flat_chunks.append(chunks)
        file_ranges.append((idx, idx + chunks.shape[0]))
        idx += chunks.shape[0]
    flat_chunks = torch.cat(flat_chunks, dim=0)

    embs = []
    for offset in range(0, flat_chunks.shape[0], sub_batch_size):
        sub = flat_chunks[offset : offset + sub_batch_size].to(device)
        with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=autocast_enabled):
            embs.append(model.backend(model.frontend(sub)))
    embs = torch.cat(embs, dim=0)

    preds = {}
    for (_, aid), (s, e) in zip(cached_samples, file_ranges):
        mean_emb = embs[s:e].mean(dim=0, keepdim=True)
        with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=autocast_enabled):
            logit = model.head(mean_emb)
        preds[aid] = float(logit.item())
    return preds


def find_checkpoints(search_root, folder_prefix):
    root = Path(search_root)
    ckpts = []
    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        if folder_prefix and not d.name.startswith(folder_prefix):
            continue
        for ext in ("*.pth", "*.pt"):
            ckpts.extend(sorted(d.rglob(ext)))
    return ckpts


def main():
    parser = argparse.ArgumentParser(
        description="Scan Drive/local folders for .pth checkpoints matching an official submission."
    )
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "wavlm_lora_ocsoftmax.yaml"))
    parser.add_argument("--search-root", required=True, help="Root folder (e.g. /content/drive/MyDrive)")
    parser.add_argument("--prefix", default="aradf", help="Only scan folders starting with this prefix.")
    parser.add_argument("--reference", required=True, help="Path to official_final_submission_sub1.zip or CSV.")
    parser.add_argument("--dataset-dir", default="/content/ara_df_test_cache")
    parser.add_argument("--track", default="track-1_test")
    parser.add_argument("--max-samples", type=int, default=500)
    args = parser.parse_args()

    set_seed(42)
    base_config = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ref_map = load_reference_map(args.reference)
    ckpts = find_checkpoints(args.search_root, args.prefix)
    print(f"Found {len(ckpts)} checkpoint file(s) under {args.search_root} (prefix='{args.prefix}').")
    if not ckpts:
        return

    cached = cache_first_n_samples(args.dataset_dir, args.track, base_config, args.max_samples, batch_size=32)
    print(f"Cached {len(cached)} samples. Starting comparison...\n")

    results = []
    skipped_summary = {}
    for ckpt_path in ckpts:
        rel_path = ckpt_path.relative_to(args.search_root)
        try:
            raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            state_dict = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw
            if not isinstance(state_dict, dict):
                print(f"SKIP {rel_path} (not a state_dict)")
                continue

            # Fast pre-filter before instantiating WavLM Large
            if "head.center" not in state_dict:
                reason = "missing head.center"
                skipped_summary[rel_path.parts[0]] = reason
                print(f"SKIP {rel_path} ({reason})")
                continue
            head_dim = int(state_dict["head.center"].shape[-1])
            has_asp = any(k.startswith("backend.attention.") for k in state_dict)
            if not has_asp or head_dim != 2048:
                reason = f"different backend (head_dim={head_dim}, asp={has_asp})"
                skipped_summary[rel_path.parts[0]] = reason
                print(f"SKIP {rel_path} ({reason})")
                continue

            cfg = infer_config_from_state_dict(state_dict, base_config)
            model = AudioDeepfakeClassifier(cfg)
            strict = not (isinstance(raw, dict) and raw.get("checkpoint_type") == "trainable_only")
            model.load_state_dict(state_dict, strict=strict)
            model = model.to(device)

            preds = score_cached_samples(model, cached, device, cfg)
            matched_ids = [aid for aid in preds if aid in ref_map]
            p_arr = np.array([preds[aid] for aid in matched_ids])
            r_arr = np.array([ref_map[aid] for aid in matched_ids])

            pearson_r, _ = pearsonr(p_arr, r_arr)
            spearman_r, _ = spearmanr(p_arr, r_arr)
            mae = float(np.mean(np.abs(p_arr - r_arr)))
            max_diff = float(np.max(np.abs(p_arr - r_arr)))

            lora_mods = ",".join(cfg["model"]["lora"]["target_modules"])
            rec = {
                "path": str(ckpt_path),
                "lora": f"r={cfg['model']['lora']['r']}[{lora_mods}]",
                "mae": mae,
                "max_diff": max_diff,
                "pearson": float(pearson_r),
                "spearman": float(spearman_r),
                "mean": float(p_arr.mean()),
                "min": float(p_arr.min()),
                "max": float(p_arr.max()),
            }
            results.append(rec)
            print(
                f"OK   {rel_path} | "
                f"MAE={mae:.5f} | Pearson={pearson_r:.5f} | Spearman={spearman_r:.5f} | "
                f"range=[{p_arr.min():.3f}, {p_arr.max():.3f}] | {rec['lora']}"
            )
            del model, state_dict, raw
            if device.type == "cuda":
                torch.cuda.empty_cache()
        except Exception as e:
            short_err = str(e).splitlines()[0][:140]
            print(f"SKIP {rel_path} ({type(e).__name__}: {short_err})")

    if skipped_summary:
        print("\n=== SKIPPED FOLDERS SUMMARY ===")
        for folder, reason in sorted(skipped_summary.items()):
            print(f"  - {folder}: {reason}")

    if results:
        results.sort(key=lambda x: x["mae"])
        print("\n=== TOP MATCHES (sorted by lowest MAE) ===")
        for rank, r in enumerate(results[:10], 1):
            print(
                f"{rank:2d}. MAE={r['mae']:.5f} | max_diff={r['max_diff']:.5f} | "
                f"Pearson={r['pearson']:.5f} | Spearman={r['spearman']:.5f} | {r['path']}"
            )
    else:
        print("\nNo ASP (head_dim=2048) checkpoints found among scanned folders.")


if __name__ == "__main__":
    main()
