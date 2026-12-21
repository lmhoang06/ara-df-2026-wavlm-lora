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

## Results

| Track | Published Paper (CodaBench) | Released Checkpoint (HF Test Labels) | Organizer Baseline |
| :--- | :---: | :---: | :---: |
| Track 1 (Dialect Generalization) | **12.54%** (Rank 14/15) | **7.62%** | 14.54% |
| Track 2 (Acoustic Robustness) | **5.66%** (Rank 8/14) | **5.54%** | 27.11% |

> **Reproducibility Note:** Because the original July 2026 checkpoint file was not retained, the checkpoint provided in **GitHub Releases** is a clean retraining produced directly by this repository under the exact paper configuration (`batch_size=4`, `grad_accum=4`, `epochs=5`, `transformers==4.57.6` with native WavLM `layerdrop=0.1`). Evaluated against the official post-challenge test labels (`ArabicSpeech/ArA-DF-2026/metadata_labeled/`), the released checkpoint closely replicates the original submission on Track 2 (`5.54%` vs. `5.66%` EER; Pearson `r = 0.970`, Spearman `ρ = 0.967`) and improves Track 1 (`7.62%` vs. `12.54%` EER; Spearman `ρ = 0.954`) by avoiding `bfloat16` score saturation near `0.988`.

## Repository Layout

```text
.
├── configs/
│   └── wavlm_lora_ocsoftmax.yaml    # Exact hyperparameters from the paper
├── notebooks/
│   └── colab_train_and_eval.ipynb   # End-to-end Google Colab training & evaluation
├── scripts/
│   ├── download_augment_data.sh     # Downloads MUSAN & RIRS_NOISES
│   ├── train.py                     # Reproducible training CLI (HF WebDataset or local)
│   ├── predict.py                   # Track 1 & Track 2 test inference -> CSV & ZIP
│   └── evaluate.py                  # Official HF test-label EER & reference comparison
├── src/
│   ├── augmentations.py             # MUSAN, RIR, Codec (MP3/AAC/OGG), SpecAverage
│   ├── dataset.py                   # HF & local dataset loaders + collate_fn
│   ├── model.py                     # WavLM+LoRA, ASP, OC-Softmax
│   └── utils.py                     # Seeding, chunking, EER, checkpoint I/O
└── requirements.txt
```

## Setup

Install `ffmpeg` (required for codec augmentation fallback) and Python dependencies. Note that `transformers>=4.40.0,<5.0.0` is pinned so WavLM's native `layerdrop=0.1` returns all 25 hidden states during training (in `transformers>=5.x`, skipped layers are omitted from `outputs.hidden_states`).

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

Evaluate directly against the official labeled test sets from Hugging Face (`ArabicSpeech/ArA-DF-2026`):

```bash
python scripts/evaluate.py --pred predictions/final_submission_sub1.zip --hf-track track1
python scripts/evaluate.py --pred predictions/final_submission_sub2.zip --hf-track track2
```

## Pretrained Checkpoint

The trained checkpoint (`best_model.pth`, ~10 MB) and `training_history.json` are hosted under **GitHub Releases** of this repository. Download `best_model.pth` from the latest release and pass it directly to `scripts/predict.py --checkpoint best_model.pth`.

## Google Colab

Open [notebooks/colab_train_and_eval.ipynb](notebooks/colab_train_and_eval.ipynb) in Google Colab (GPU runtime) and run all cells top-to-bottom to train, run Track 1 & Track 2 test inference, and compute official EER against Hugging Face test labels.

## Citation

```bibtex
@inproceedings{le-2026-pogranichnyzashchitnik,
    title = "{P}ogranichny{Z}ashchitnik at {A}r{A}-{DF} 2026: {W}av{LM} {L}arge with {L}o{RA} and {O}ne-{C}lass {S}oftmax for {A}rabic {S}peech {D}eepfake {D}etection",
    author = "Le, Minh-Hoang",
    booktitle = "Proceedings of the ArabicNLP Workshop at EMNLP 2026",
    year = "2026"
}
```
