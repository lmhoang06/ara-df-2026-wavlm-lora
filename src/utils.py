import os
import random

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from scipy.interpolate import interp1d
from scipy.optimize import brentq
from sklearn.metrics import roc_curve


def set_seed(seed=42, deterministic=True, benchmark=True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = benchmark


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def chunk_waveform(waveform, chunk_samples, overlap_samples=None):
    if waveform.size(0) < chunk_samples:
        padding = chunk_samples - waveform.size(0)
        padded = F.pad(waveform, (0, padding))
        return padded.unsqueeze(0)
    if waveform.size(0) == chunk_samples:
        return waveform.unsqueeze(0)

    if overlap_samples is None:
        return waveform[:chunk_samples].unsqueeze(0)

    step = chunk_samples - overlap_samples
    chunks = []
    for i in range(0, waveform.size(0) - chunk_samples + 1, step):
        chunks.append(waveform[i : i + chunk_samples])

    if (waveform.size(0) - chunk_samples) % step != 0:
        chunks.append(waveform[-chunk_samples:])

    return torch.stack(chunks)


def compute_eer(y_true, y_score):
    fpr, tpr, thresholds = roc_curve(y_true, y_score, pos_label=1)
    eer = brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0)
    thresh = float(interp1d(fpr, thresholds)(eer))
    return float(eer), thresh


def get_trainable_state_dict(model):
    trainable_keys = {
        name for name, param in model.named_parameters() if param.requires_grad
    }
    full_state = model.state_dict()
    return {k: v.cpu() for k, v in full_state.items() if k in trainable_keys}


def save_checkpoint(model, save_path, trainable_only=True, metadata=None):
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    if trainable_only:
        payload = {
            "checkpoint_type": "trainable_only",
            "state_dict": get_trainable_state_dict(model),
            "metadata": metadata or {},
        }
        torch.save(payload, save_path)
    else:
        torch.save(model.state_dict(), save_path)


def load_checkpoint(model, checkpoint_path, map_location="cpu"):
    ckpt = torch.load(checkpoint_path, map_location=map_location, weights_only=True)
    if isinstance(ckpt, dict) and ckpt.get("checkpoint_type") == "trainable_only":
        state_dict = ckpt["state_dict"]
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if unexpected:
            raise RuntimeError(
                f"Unexpected keys when loading trainable checkpoint: {unexpected}"
            )
        trainable_names = {
            name for name, p in model.named_parameters() if p.requires_grad
        }
        missing_trainable = [k for k in missing if k in trainable_names]
        if missing_trainable:
            raise RuntimeError(
                f"Missing trainable keys in checkpoint: {missing_trainable}"
            )
        return ckpt.get("metadata", {})

    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        model.load_state_dict(ckpt["state_dict"], strict=True)
        return ckpt.get("metadata", {})

    model.load_state_dict(ckpt, strict=True)
    return {}
