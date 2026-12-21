import os

import pandas as pd
import soundfile as sf
import torch
import torchaudio
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, IterableDataset

from .augmentations import AudioAugmentationPipeline


def _prepare_waveform(waveform, orig_sr, target_sr, max_samples, is_test, augment):
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    elif waveform.ndim == 2 and waveform.shape[0] > waveform.shape[1]:
        waveform = waveform.transpose(0, 1)

    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    if orig_sr != target_sr:
        resampler = torchaudio.transforms.Resample(
            orig_freq=orig_sr, new_freq=target_sr
        )
        waveform = resampler(waveform)

    waveform = waveform.squeeze(0)

    if not is_test and waveform.size(0) > max_samples:
        if augment:
            start = torch.randint(0, waveform.size(0) - max_samples + 1, (1,)).item()
            waveform = waveform[start : start + max_samples]
        else:
            waveform = waveform[:max_samples]

    return waveform


class LocalAudioDeepfakeDataset(Dataset):
    """Map-style dataset reading extracted .flac files and parquet metadata."""

    def __init__(
        self,
        metadata_path,
        data_dir,
        split_name,
        max_duration_sec=9.0,
        sample_rate=16000,
        is_test=False,
        augment=False,
        config=None,
    ):
        self.metadata = pd.read_parquet(metadata_path)
        self.data_dir = data_dir
        self.split_name = split_name
        self.max_duration_sec = max_duration_sec
        self.sample_rate = sample_rate
        self.is_test = is_test
        self.max_samples = int(max_duration_sec * sample_rate)
        self.augment = augment
        self.aug_pipeline = (
            AudioAugmentationPipeline(config.get("augmentations", {}))
            if augment and config
            else None
        )

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        row = self.metadata.iloc[idx]
        audio_id = row["id"]
        audio_path = os.path.join(self.data_dir, self.split_name, f"{audio_id}.flac")

        try:
            waveform_np, sr = sf.read(audio_path, dtype="float32")
            waveform = torch.from_numpy(waveform_np)
        except Exception:
            try:
                waveform, sr = torchaudio.load(audio_path)
            except Exception:
                waveform = torch.zeros(self.sample_rate * 5, dtype=torch.float32)
                sr = self.sample_rate

        waveform = _prepare_waveform(
            waveform, sr, self.sample_rate, self.max_samples, self.is_test, self.augment
        )

        if self.aug_pipeline is not None:
            waveform = self.aug_pipeline(waveform, self.sample_rate)

        label = -1 if self.is_test else int(row["label"])
        return waveform, label, audio_id


class HuggingFaceAudioDataset(Dataset):
    """Map-style dataset wrapping HuggingFace WebDataset train/dev splits."""

    def __init__(
        self,
        hf_dataset,
        label_map=None,
        max_duration_sec=9.0,
        sample_rate=16000,
        is_test=False,
        augment=False,
        config=None,
    ):
        self.hf_dataset = hf_dataset
        self.label_map = label_map
        self.max_duration_sec = max_duration_sec
        self.sample_rate = sample_rate
        self.is_test = is_test
        self.max_samples = int(max_duration_sec * sample_rate)
        self.augment = augment
        self.aug_pipeline = (
            AudioAugmentationPipeline(config.get("augmentations", {}))
            if augment and config
            else None
        )

    def __len__(self):
        return len(self.hf_dataset)

    def __getitem__(self, idx):
        item = self.hf_dataset[idx]
        audio_array = item["flac"]["array"]
        orig_sr = item["flac"]["sampling_rate"]
        metadata = item["json"]
        audio_id = metadata.get("id", str(idx))

        waveform = torch.from_numpy(audio_array).float()
        waveform = _prepare_waveform(
            waveform,
            orig_sr,
            self.sample_rate,
            self.max_samples,
            self.is_test,
            self.augment,
        )

        if self.aug_pipeline is not None:
            waveform = self.aug_pipeline(waveform, self.sample_rate)

        label = -1
        if not self.is_test and self.label_map is not None:
            label = int(self.label_map[audio_id])

        return waveform, label, audio_id


class HuggingFaceAudioIterableDataset(IterableDataset):
    """Streaming dataset for large test WebDataset tarballs."""

    def __init__(
        self,
        hf_dataset,
        label_map=None,
        max_duration_sec=9.0,
        sample_rate=16000,
        is_test=True,
    ):
        self.hf_dataset = hf_dataset
        self.label_map = label_map
        self.max_duration_sec = max_duration_sec
        self.sample_rate = sample_rate
        self.is_test = is_test
        self.max_samples = int(max_duration_sec * sample_rate)

    def __iter__(self):
        for idx, item in enumerate(self.hf_dataset):
            audio_array = item["flac"]["array"]
            orig_sr = item["flac"]["sampling_rate"]
            metadata = item["json"]
            audio_id = metadata.get("id", str(idx))

            waveform = torch.from_numpy(audio_array).float()
            waveform = _prepare_waveform(
                waveform,
                orig_sr,
                self.sample_rate,
                self.max_samples,
                self.is_test,
                augment=False,
            )

            label = -1
            if not self.is_test and self.label_map is not None:
                label = int(self.label_map[audio_id])

            yield waveform, label, audio_id


def collate_fn(batch):
    waveforms = [item[0] for item in batch]
    labels = [item[1] for item in batch]
    audio_ids = [item[2] for item in batch]

    lengths = torch.tensor([w.size(0) for w in waveforms], dtype=torch.long)
    padded_waveforms = pad_sequence(waveforms, batch_first=True)

    max_len = padded_waveforms.size(1)
    attention_mask = torch.zeros(len(waveforms), max_len, dtype=torch.long)
    rel_lengths = torch.zeros(len(waveforms), dtype=torch.float)

    for i, length in enumerate(lengths):
        attention_mask[i, :length] = 1
        rel_lengths[i] = length.float() / max_len

    labels = torch.tensor(labels, dtype=torch.long)
    return padded_waveforms, attention_mask, rel_lengths, labels, audio_ids
