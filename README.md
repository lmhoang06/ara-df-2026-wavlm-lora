# PogranichnyZashchitnik at ArA-DF 2026: WavLM Large with LoRA and One-Class Softmax

Official reproducibility repository for the ArA-DF 2026 shared task paper:

> **PogranichnyZashchitnik at ArA-DF 2026: WavLM Large with LoRA and One-Class Softmax for Arabic Speech Deepfake Detection**  
> Minh-Hoang Le (University of Information Technology, VNU-HCM)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1An6hC3O15pmjw0fHiCYxl29EB-2WLif8?usp=sharing)

## System Overview

* **Frontend:** `microsoft/wavlm-large` adapted with LoRA (`r=8`, `alpha=32`, `dropout=0.1` on `q_proj`, `k_proj`, `v_proj`, `out_proj`; ~1.7M trainable parameters) and a monkey-patched `WavLMAttention` forward pass so LoRA gradients flow cleanly through `F.multi_head_attention_forward`.
* **Layer Aggregation:** Learnable softmax-weighted sum over all 25 hidden states (`lr=1e-2`, layer drop `0.1`).
* **Pooling:** Attentive Statistics Pooling (ASP, `attention_dim=128`, 2048-D utterance embedding).
* **Classification Head:** One-Class Softmax (`r_real=0.9`, `r_fake=0.5`, `alpha=20`).
* **Online Augmentations:** MUSAN additive noise (50%, SNR 10–25 dB), RIRS_NOISES reverberation (50%), FFmpeg/codec compression (15% MP3, 15% AAC, 20% OGG), SpecAverage (50%, 2 bands, width 10), and WavLM SpecAugment (`p_t=p_f=0.05`).

## Results

| Track | Published Paper (CodaBench) | Released Checkpoint (HF Test Labels) | Agreement vs. Official Sub | Organizer Baseline |
| :--- | :---: | :---: | :---: | :---: |
| Track 1 (Dialect Generalization) | **12.54%** *(HF eval: 12.79%, Rank 14/15)* | **7.92%** | Pearson `0.885` / Spearman `0.945` | 14.54% |
| Track 2 (Acoustic Robustness) | **5.66%** *(Rank 8/14)* | **4.94%** | Pearson `0.968` / Spearman `0.972` | 27.11% |

### Notice on Reproducibility & Score Differences

* **Late-Retrained Checkpoint:** The original July 2026 `.pth` checkpoint file used for the CodaBench submission was not retained. The checkpoint released here is a clean retraining produced directly by this repository ([notebooks/reproduce_aradf2026.ipynb](notebooks/reproduce_aradf2026.ipynb)) using the exact paper architecture, hyperparameters, and online augmentation pipeline (`transformers==4.57.6` with native WavLM `layerdrop=0.1`, effective batch size `16`, 5 epochs).
* **Why the Numbers Differ Slightly from the Paper:** Because online waveform augmentations (MUSAN, RIR, FFmpeg codecs), hardware/CUDA `bfloat16` kernels (Colab GPU vs. original RTX 4060 Laptop), and WebDataset shard ordering introduce natural run-to-run variance, exact bit-for-bit weight recovery is not possible.
* **Why Track 1 EER Improved (`12.54% → 7.92%`):** Post-evaluation analysis against the official `ArabicSpeech/ArA-DF-2026/metadata_labeled/` test sets shows that in the original July 2026 submission, ~12.9% of Track 1 spoofed utterances saturated into the top four `bfloat16` cosine buckets (`0.976–0.988`, threshold `0.977`). In the released retraining, the model maintains very high rank correlation with the original submission (`Spearman ρ = 0.945` on Track 1, `0.972` on Track 2) without that `bfloat16` ceiling pile-up (`threshold = 0.752` on Track 1, `0.494` on Track 2), yielding **7.92%** EER on Track 1 and **4.94%** EER on Track 2.

## Pretrained Checkpoint & Executed Notebook

* **Trained Checkpoint & Outputs (Google Drive):** [Download folder (`best_model.pth`, ~10 MB trainable-only + logs & predictions)](https://drive.google.com/drive/folders/1ggbuWMugX9g8GOKu8RNu7ApfiTxA0Z5J?usp=sharing) *(also mirrored under GitHub Releases)*
* **Executed Google Colab Notebook:** [Open in Google Colab](https://colab.research.google.com/drive/1An6hC3O15pmjw0fHiCYxl29EB-2WLif8?usp=sharing) or view [notebooks/reproduce_aradf2026.ipynb](notebooks/reproduce_aradf2026.ipynb)

## Repository Layout

```text
.
├── configs/
│   └── wavlm_lora_ocsoftmax.yaml    # Exact hyperparameters from the paper
├── notebooks/
│   └── reproduce_aradf2026.ipynb    # Executed end-to-end Google Colab reproduction notebook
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

Generate Track 1 and Track 2 prediction CSVs and submission ZIPs (set `HF_TOKEN` to avoid Hugging Face HTTP 429 rate limits):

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

## Citation

```bibtex
@inproceedings{le-2026-pogranichnyzashchitnik,
    title = "{P}ogranichny{Z}ashchitnik at {A}r{A}-{DF} 2026: {W}av{LM} {L}arge with {L}o{RA} and {O}ne-{C}lass {S}oftmax for {A}rabic {S}peech {D}eepfake {D}etection",
    author = "Le, Minh-Hoang",
    booktitle = "Proceedings of the ArabicNLP Workshop at EMNLP 2026",
    year = "2026"
}
```
