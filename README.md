# PogranichnyZashchitnik at ArA-DF 2026: WavLM Large with LoRA and One-Class Softmax

Official reproducibility repository for the ArA-DF 2026 shared task paper:

> **PogranichnyZashchitnik at ArA-DF 2026: WavLM Large with LoRA and One-Class Softmax for Arabic Speech Deepfake Detection**  
> Minh-Hoang Le (University of Information Technology, VNU-HCM)

## System Overview

* **Frontend:** `microsoft/wavlm-large` adapted with LoRA (`r=8`, `alpha=32`, `dropout=0.1` on `q_proj`, `k_proj`, `v_proj`, `out_proj`; ~1.7M trainable parameters) and a monkey-patched `WavLMAttention` forward pass so LoRA gradients flow cleanly through `F.multi_head_attention_forward`.
* **Layer Aggregation:** Learnable softmax-weighted sum over all 25 hidden states (`lr=1e-2`, layer drop `0.1`).
* **Pooling:** Attentive Statistics Pooling (ASP, `attention_dim=128`, 2048-D utterance embedding).
* **Classification Head:** One-Class Softmax (`r_real=0.9`, `r_fake=0.5`, `alpha=20`).
* **Online Augmentations:** MUSAN additive noise (50%, SNR 10–25 dB), RIRS_NOISES reverberation (50%), FFmpeg/codec compression (15% MP3, 15% AAC, 20% OGG), SpecAverage (50%, 2 bands, width 10), and WavLM SpecAugment (`p_t=p_f=0.05`).

## Published Official Results

| Track | Official EER (%) | Rank | Organizer Baseline (%) |
| :--- | :---: | :---: | :---: |
| Track 1 (Dialect Generalization) | **12.54** | 14 / 15 | 14.54 |
| Track 2 (Acoustic Robustness) | **5.66** | 8 / 14 | 27.11 |

Validation EER of the selected Epoch 4 checkpoint: **0.63%** (`EGY: 0.14%`, `Gulf: 0.75%`, `MSA: 0.62%`).

## Repository Layout

```text
.
├── configs/
│   └── wavlm_lora_ocsoftmax.yaml       # Exact hyperparameters from the paper
├── notebooks/
│   └── colab_train_and_eval.ipynb   # End-to-end Google Colab training & evaluation
├── scripts/
│   ├── download_augment_data.sh     # Downloads MUSAN & RIRS_NOISES
│   ├── train.py                     # Training CLI (HF WebDataset or local files)
│   ├── predict.py                   # Track 1 & Track 2 test inference
│   └── evaluate.py                  # EER & official-submission comparison
├── src/
│   ├── augmentations.py             # MUSAN, RIR, Codec, SpecAverage
│   ├── dataset.py                   # HF & local dataset loaders + collate_fn
│   ├── model.py                     # WavLM+LoRA, ASP, OC-Softmax
│   └── utils.py                     # Seeding, chunking, EER, checkpoint I/O
└── requirements.txt
```

## Setup

Install `ffmpeg` (required for codec augmentation fallback) and Python dependencies:

```bash
# Using uv (recommended)
uv venv .venv
source .venv/bin/activate
uv pip install -r requirements.txt

# Or with pip
pip install -r requirements.txt
```

Download the augmentation corpora (MUSAN and RIRS_NOISES):

```bash
bash scripts/download_augment_data.sh .
```

## Training

Train directly from Hugging Face (`ArabicSpeech/ArA-DF-2026`):

```bash
python scripts/train.py \
  --config configs/wavlm_lora_ocsoftmax.yaml \
  --data-source hf \
  --output-dir outputs
```

Or train from locally extracted `.flac` files and `.parquet` metadata (`dataset/data/{train,dev}` and `dataset/metadata/{train,dev}.parquet`):

```bash
python scripts/train.py \
  --config configs/wavlm_lora_ocsoftmax.yaml \
  --data-source local \
  --data-dir ./dataset \
  --output-dir outputs
```

> **Tip for Colab / larger GPUs:** Keep the effective batch size at 16 by adjusting `--batch-size` and `--grad-accum` (e.g., `--batch-size 8 --grad-accum 2` on T4/L4 or `--batch-size 16 --grad-accum 1` on A100).

Checkpoints saved by `train.py` store only the trainable parameters (LoRA adapters + layer weights + ASP + OC-Softmax, **~10 MB**), which load cleanly on top of `microsoft/wavlm-large`. Pass `--save-full-checkpoint` if you also want the full ~1.2 GB state dict.

## Inference & Evaluation

Generate Track 1 and Track 2 prediction CSVs and submission ZIPs:

```bash
python scripts/predict.py \
  --config configs/wavlm_lora_ocsoftmax.yaml \
  --checkpoint outputs/best_model.pth \
  --dataset-dir ./dataset \
  --output-dir ./predictions
```

Compare predictions against an official submission archive or evaluate against ground-truth labels:

```bash
python scripts/evaluate.py \
  --pred predictions/final_submission_sub1.zip \
  --reference /path/to/official_final_submission_sub1.zip \
  --labels /path/to/track1_labels.csv
```

## Pretrained Checkpoint

Trained checkpoints are published as assets under **GitHub Releases** of this repository. Download `best_model.pth` from the latest release and pass it to `scripts/predict.py --checkpoint best_model.pth`.

## Google Colab

Open [notebooks/colab_train_and_eval.ipynb](notebooks/colab_train_and_eval.ipynb) in Google Colab, set `REPO_URL` to this repository, and run the cells top-to-bottom to train, generate Track 1 & Track 2 predictions, and back up checkpoints to Google Drive.

## Citation

```bibtex
@inproceedings{le-2026-pogranichnyzashchitnik,
    title = "{P}ogranichny{Z}ashchitnik at {A}r{A}-{DF} 2026: {W}av{LM} {L}arge with {L}o{RA} and {O}ne-{C}lass {S}oftmax for {A}rabic {S}peech {D}eepfake {D}etection",
    author = "Le, Minh-Hoang",
    booktitle = "Proceedings of the ArabicNLP Workshop at EMNLP 2026",
    year = "2026"
}
```
