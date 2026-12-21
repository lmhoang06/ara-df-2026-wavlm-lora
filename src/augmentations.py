import glob
import io
import math
import os
import random
import subprocess
import tempfile

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import torchaudio.functional as F_audio


class AdditiveNoiseAugmentation:
    def __init__(self, prob=0.5, musan_dir="./musan", snr_low=10, snr_high=25):
        self.prob = prob
        self.snr_low = snr_low
        self.snr_high = snr_high
        self.noise_files = glob.glob(f"{musan_dir}/**/*.wav", recursive=True)

    def __call__(self, waveform, sample_rate=16000):
        if random.random() > self.prob or not self.noise_files:
            return waveform

        noise_file = random.choice(self.noise_files)
        try:
            noise, noise_sr = torchaudio.load(noise_file)
            if noise_sr != sample_rate:
                noise = torchaudio.transforms.Resample(noise_sr, sample_rate)(noise)

            if noise.shape[0] > 1:
                noise = noise.mean(dim=0, keepdim=True)

            is_2d = waveform.ndim == 2
            w = waveform.squeeze(0) if is_2d else waveform
            noise = noise.squeeze(0)

            if noise.shape[0] < w.shape[0]:
                repeats = math.ceil(w.shape[0] / noise.shape[0])
                noise = noise.repeat(repeats)
            noise = noise[: w.shape[0]]

            clean_power = w.norm(p=2)
            noise_power = noise.norm(p=2)

            snr = random.uniform(self.snr_low, self.snr_high)
            scale = clean_power / (10 ** (snr / 20)) / (noise_power + 1e-8)

            noisy = w + scale * noise
            if is_2d:
                noisy = noisy.unsqueeze(0)
            return noisy.to(waveform.dtype).to(waveform.device)
        except Exception:
            return waveform


class RIRAugmentation:
    def __init__(self, prob=0.5, rir_dir="./RIRS_NOISES"):
        self.prob = prob
        self.rir_files = glob.glob(f"{rir_dir}/**/*.wav", recursive=True)

    def __call__(self, waveform, sample_rate=16000):
        if random.random() > self.prob or not self.rir_files:
            return waveform

        rir_file = random.choice(self.rir_files)
        try:
            rir, rir_sr = torchaudio.load(rir_file)
            if rir_sr != sample_rate:
                rir = torchaudio.transforms.Resample(rir_sr, sample_rate)(rir)

            rir = rir[0:1, :]
            is_1d = waveform.ndim == 1
            w = waveform.unsqueeze(0) if is_1d else waveform

            w_batch = w.unsqueeze(0) if w.ndim == 2 else w
            rir_batch = rir.unsqueeze(0)

            convolved = F_audio.fftconvolve(w_batch, rir_batch).squeeze(0)

            orig_power = w.norm(p=2)
            conv_power = convolved.norm(p=2)
            convolved = convolved * (orig_power / (conv_power + 1e-8))
            convolved = convolved[:, : w.shape[-1]]

            if is_1d:
                convolved = convolved.squeeze(0)
            return convolved.to(waveform.dtype).to(waveform.device)
        except Exception:
            return waveform


class CompressionAugmentation:
    def __init__(self, mp3_prob=0.15, aac_prob=0.15, ogg_prob=0.20, bitrates=None):
        self.mp3_prob = mp3_prob
        self.aac_prob = aac_prob
        self.ogg_prob = ogg_prob
        self.bitrates_str = (
            bitrates if bitrates is not None else ["16k", "24k", "32k", "48k", "64k"]
        )
        self.bitrates = []
        for b in self.bitrates_str:
            if isinstance(b, str) and b.endswith("k"):
                self.bitrates.append(int(b[:-1]) * 1000)
            else:
                self.bitrates.append(int(b))

    def __call__(self, waveform, sample_rate=16000):
        r = random.random()
        if r > (self.mp3_prob + self.aac_prob + self.ogg_prob):
            return waveform

        if r < self.mp3_prob:
            fmt = "mp3"
        elif r < self.mp3_prob + self.aac_prob:
            fmt = "aac"
        else:
            fmt = "ogg"

        bitrate_idx = random.randint(0, len(self.bitrates) - 1)
        bitrate = self.bitrates[bitrate_idx]
        bitrate_str = self.bitrates_str[bitrate_idx]

        # Tier 1: torchcodec if available
        try:
            from torchcodec.encoders import AudioEncoder

            is_1d = waveform.ndim == 1
            w = waveform.unsqueeze(0) if is_1d else waveform
            ext = ".mp3" if fmt == "mp3" else (".adts" if fmt == "aac" else ".ogg")

            with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as f:
                temp_path = f.name

            try:
                encoder = AudioEncoder(samples=w.cpu(), sample_rate=sample_rate)
                encoder.to_file(temp_path, bit_rate=bitrate)
                decoded, _ = torchaudio.load(temp_path)
                decoded = decoded.to(waveform.device)
                if is_1d:
                    decoded = decoded.squeeze(0)
                return self._match_length(decoded, waveform.shape[-1])
            finally:
                if os.path.exists(temp_path):
                    os.remove(temp_path)
        except Exception:
            pass

        # Tier 2: torchaudio.io if available
        try:
            from torchaudio.io import CodecConfig

            is_1d = waveform.ndim == 1
            w = waveform.unsqueeze(0) if is_1d else waveform
            buffer = io.BytesIO()
            codec_cfg = CodecConfig(bit_rate=bitrate)
            save_fmt = "adts" if fmt == "aac" else fmt
            torchaudio.save(
                buffer, w.cpu(), sample_rate, format=save_fmt, compression=codec_cfg
            )
            buffer.seek(0)
            decoded, _ = torchaudio.load(buffer)
            decoded = decoded.to(waveform.device)
            if is_1d:
                decoded = decoded.squeeze(0)
            return self._match_length(decoded, waveform.shape[-1])
        except Exception:
            return self._fallback_ffmpeg(waveform, sample_rate, fmt, bitrate_str)

    @staticmethod
    def _match_length(decoded, target_len):
        if decoded.shape[-1] > target_len:
            return decoded[..., :target_len]
        if decoded.shape[-1] < target_len:
            return F.pad(decoded, (0, target_len - decoded.shape[-1]))
        return decoded

    def _fallback_ffmpeg(self, waveform, sample_rate, fmt, bitrate_str):
        if isinstance(waveform, torch.Tensor):
            arr = waveform.cpu().squeeze().numpy()
        else:
            arr = waveform

        pcm_bytes = (np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()

        codec_map = {
            "mp3": ("libmp3lame", "mp3", "mp3"),
            "aac": ("aac", "adts", "aac"),
            "ogg": ("libopus", "ogg", "ogg"),
        }
        codec, enc_fmt, dec_fmt = codec_map[fmt]

        try:
            p1 = subprocess.Popen(
                [
                    "ffmpeg",
                    "-y",
                    "-f",
                    "s16le",
                    "-ar",
                    str(sample_rate),
                    "-ac",
                    "1",
                    "-i",
                    "pipe:0",
                    "-c:a",
                    codec,
                    "-b:a",
                    bitrate_str,
                    "-f",
                    enc_fmt,
                    "pipe:1",
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
            p2 = subprocess.Popen(
                [
                    "ffmpeg",
                    "-y",
                    "-f",
                    dec_fmt,
                    "-i",
                    "pipe:0",
                    "-f",
                    "s16le",
                    "-ar",
                    str(sample_rate),
                    "-ac",
                    "1",
                    "pipe:1",
                ],
                stdin=p1.stdout,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
            p1.stdout.close()
            p1.stdin.write(pcm_bytes)
            p1.stdin.close()

            stdout_data = p2.stdout.read()
            p1.wait()
            p2.wait()

            decoded = (
                np.frombuffer(stdout_data, dtype=np.int16).astype(np.float32) / 32767.0
            )
            if len(decoded) > len(arr):
                decoded = decoded[: len(arr)]
            elif len(decoded) < len(arr):
                decoded = np.pad(decoded, (0, len(arr) - len(decoded)))
        except Exception:
            decoded = arr

        if isinstance(waveform, torch.Tensor):
            out_tensor = torch.tensor(
                decoded, dtype=waveform.dtype, device=waveform.device
            )
            if waveform.ndim == 2:
                out_tensor = out_tensor.unsqueeze(0)
            return out_tensor
        return decoded


class SpecAverage(nn.Module):
    def __init__(self, prob=0.5, num_bands=2, freq_mask_width=10):
        super().__init__()
        self.prob = prob
        self.num_bands = num_bands
        self.freq_mask_width = freq_mask_width

    def forward(self, waveform):
        if random.random() > self.prob:
            return waveform

        is_2d = waveform.ndim == 2
        w = waveform.squeeze(0) if is_2d else waveform

        n_fft = 512
        hop_length = 160
        window = torch.hann_window(n_fft, device=w.device)

        stft = torch.stft(
            w, n_fft=n_fft, hop_length=hop_length, window=window, return_complex=True
        )

        freq_bins, _ = stft.shape
        magnitude = torch.abs(stft)
        phase = torch.angle(stft)

        for _ in range(self.num_bands):
            if freq_bins - self.freq_mask_width - 1 <= 0:
                break
            start_idx = random.randint(0, freq_bins - self.freq_mask_width - 1)
            end_idx = start_idx + self.freq_mask_width
            band_mean = magnitude[start_idx:end_idx].mean(dim=1, keepdim=True)
            magnitude[start_idx:end_idx] = band_mean

        stft_mod = torch.polar(magnitude, phase)
        w_reconstructed = torch.istft(
            stft_mod,
            n_fft=n_fft,
            hop_length=hop_length,
            window=window,
            length=w.shape[0],
        )

        if is_2d:
            w_reconstructed = w_reconstructed.unsqueeze(0)
        return w_reconstructed


class AudioAugmentationPipeline:
    def __init__(self, aug_cfg):
        self.musan_aug = AdditiveNoiseAugmentation(
            prob=aug_cfg.get("musan_prob", 0.5),
            musan_dir=aug_cfg.get("musan_dir", "./musan"),
            snr_low=aug_cfg.get("musan_snr_low", 10),
            snr_high=aug_cfg.get("musan_snr_high", 25),
        )
        self.rir_aug = RIRAugmentation(
            prob=aug_cfg.get("rir_prob", 0.5),
            rir_dir=aug_cfg.get("rir_dir", "./RIRS_NOISES"),
        )
        self.compression_aug = CompressionAugmentation(
            mp3_prob=aug_cfg.get("compression_mp3_prob", 0.15),
            aac_prob=aug_cfg.get("compression_aac_prob", 0.15),
            ogg_prob=aug_cfg.get("compression_ogg_prob", 0.20),
        )
        self.spec_avg = SpecAverage(
            prob=aug_cfg.get("spec_average_prob", 0.5),
            num_bands=aug_cfg.get("spec_average_num_bands", 2),
            freq_mask_width=aug_cfg.get("spec_average_width", 10),
        )

    def __call__(self, waveform, sample_rate=16000):
        waveform = self.musan_aug(waveform, sample_rate)
        waveform = self.rir_aug(waveform, sample_rate)
        waveform = self.compression_aug(waveform, sample_rate)
        waveform = self.spec_avg(waveform)
        return waveform
