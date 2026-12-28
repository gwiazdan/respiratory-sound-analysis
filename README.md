# Respiratory Sound Analysis & Classification

> **B.Sc. Engineering Thesis** | Applied Computer Science @ Warsaw University of Technology  
> *Acoustic detection and multi-label classification of adventitious respiratory sounds (crackles, wheezes, and rhonchi) at whole-recording level using Signal Processing and Deep Learning.*

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/)
[![Managed by uv](https://img.shields.io/badge/managed_by-uv-purple.svg)](https://github.com/astral-sh/uv)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Type checked: mypy](https://img.shields.io/badge/type%20checked-mypy-2a6db2.svg)](https://mypy-lang.org/)

---

## Project Overview

This repository contains the end-to-end engineering pipeline for exploratory analysis, standardisation, neural denoising, feature extraction, and multi-label classification of pulmonary auscultation recordings.

Rather than relying on manual breathing-cycle segmentation (which would require a separate, error-prone phase detector during inference and systematically drops severe continuous-sound recordings), **the entire pipeline operates directly at the whole-recording level** across three open datasets (**17 022 recordings / 66.35 h of mono audio**):

| Dataset | Population | Annotated Recordings | Audio Hours | Native SR | Equipment | Labels |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| **HF\_Lung\_V1** | Adult inpatient | 9 765 | 40.69 h | 4 kHz | `HF-Type-1`, `3M Littmann 3200` | `crackles`, `wheezes` (+ `stridor`), `rhonchi` |
| **SPRSound (2022–2025)** | Paediatric | 6 337 | 20.17 h | 8 kHz | `Yunting Model II` | `crackles`, `wheezes` (+ `stridor`), `rhonchi` |
| **ICBHI 2017** | Adult (mostly COPD) | 920 | 5.49 h | 4 / 10 / 44.1 kHz | `AKG C417L`, `Meditron`, `LittC2SE`, `Litt3200` | `crackles`, `wheezes` (`rhonchi = <NA>`) |
| **Merged Corpus** | **Mixed** | **17 022** | **66.35 h** | **Unified 4 kHz** | **6 stethoscopes / mics** | **3 nullable-boolean targets (+ DAS / CAS)** |

### Key Design Decisions
- **Whole-recording classification & nullable `rhonchi`:** All labels are stored as pandas nullable `boolean` (`True` / `False` / `<NA>`). Structural missingness of `rhonchi` in ICBHI (`920` recordings) is never imputed as `0` and is masked in `BCEWithLogitsLoss` and evaluation metrics.
- **Leak-free group splitting (`11 610 train / 1 311 val / 4 101 test`):** Patient-disjoint (`ICBHI`, `SPRSound` with synthetic `anon:{subdir}:{age}:{gender}` groups for anonymous recordings) and calendar-day-disjoint (`HF_Lung_V1`) splits are shared across denoisers and all classifiers (`src/denoising/training_data.py`, `src/classification/data.py`).
- **Dual-mode audio preprocessing (`src/audio.py`):**
  - `default_preprocessor()` (`pre_hp80_b100-400_rms0p025_f50_nolim`) — zero-phase 4th-order Butterworth HP `80 Hz`, silence-gated trimmed-frame `[P30, P85]` band-RMS (`100–400 Hz`) scaling to `target_rms = 0.025`, **no peak limiter** (zero harmonic distortion for float32/float16 classifiers and EDA).
  - `denoising_preprocessor()` (`pre_hp80_b100-400_rms0p025_f50_env20`) — identical front-end plus a zero-phase $C^1$ 20 ms lookahead Hann-envelope limiter guaranteeing $|x| \le 0.99$ for bounded neural denoiser inputs.
- **Domain-balanced & group-capped loss weighting:** Optional per-domain prior balancing and mega-session capping (`src/classification/training.py`) counteract the strong `source × equipment` confounding ($V = 0.982$) and `HF-Type-1` session clustering (`76` sessions / `5 261` clips).

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["Raw WAV + Annotations\nICBHI · HF_Lung_V1 · SPRSound"] --> B["Dataset Loaders & Split\nsrc/dataset.py · src/data_pipeline.py\n11 610 train / 1 311 val / 4 101 test"]
    B --> C1["default_preprocessor() (_nolim)\n4 kHz · HP 80 Hz · 100–400 Hz RMS → 0.025"]
    B --> C2["denoising_preprocessor() (_env20)\n+ 20 ms zero-phase envelope limiter ≤ 0.99"]
    C2 --> D["Neural Denoisers (05–06)\nWave-U-Net · MANNER · CMGAN\n(clean subset via PANNs CNN14 + MUSAN)"]
    C1 --> E["Classifiers (07–14)\nClassical+Wavelets · mel-CNN · CRNN\nBEATs · ATST-Frame · OPERA-CT · Audio-JEPA"]
    D --> E
    E --> F["Unified Evaluation & Fusion (14)\nAUROC · ICBHI Score · F1 · Paired Bootstrap"]
```

---

## Repository Structure

```text
respiratory-sound-analysis/
├── notebooks/                          # Numbered Polish analysis & experiment notebooks (01–14)
│   ├── 01_eda_icbhi.ipynb              # EDA: ICBHI 2017 (whole-recording audit + 53 PDF figures)
│   ├── 02_eda_hf_lung.ipynb            # EDA: HF_Lung_V1 (incl. 266 I/E-less recovery + 63 PDFs)
│   ├── 03_eda_sprsound.ipynb           # EDA: SPRSound 2022–2025 (drift & leakage + 43 PDFs)
│   ├── 04_merge_datasets.ipynb         # Unified corpus EDA, CAS/DAS & preprocessor evaluation (21 PDFs)
│   ├── 05_denoising_training.ipynb     # Training Wave-U-Net, MANNER, and CMGAN denoisers
│   ├── 06_denoising_evaluation.ipynb   # SI-SDR evaluation (synthetic + MUSAN) & real-audio audit
│   ├── 07_classical_classification.ipynb              # LR, SVM, RF, HistGB on 126 acoustic+wavelet features
│   ├── 07b_normalization_wavelets_experiment.ipynb    # Archived ablation (older preprocessor): 6 loudness normalizers & DWT/WPD wavelets
│   ├── 08_mel_cnn_classification.ipynb # 2D log-Mel CNN with per-class attention pooling
│   ├── 09_crnn_classification.ipynb    # mel-CNN + BiLSTM sequence model
│   ├── 10_beats_classification.ipynb   # BEATs (AudioSet-2M SSL) frozen & fine-tuned
│   ├── 11_atst_frame_classification.ipynb  # ATST-Frame (40 ms frame-level AudioSet SSL)
│   ├── 12_opera_ct_classification.ipynb    # OPERA-CT (respiratory contrastive HTS-AT)
│   ├── 13_audio_jepa_classification.ipynb  # Audio-JEPA (masked latent prediction ViT)
│   └── 14_classification_summary.ipynb     # Cross-model leaderboard, paired bootstrap, logit fusion
├── reports/
│   ├── eda/                            # Factual Polish EDA summaries (00–04)
│   ├── preprocessing/                  # Preprocessor technical report & preprocessing/denoising summary
│   ├── models/                         # Classification models summary
│   └── figures/                        # Generated vector PDF figures (gitignored; reproduced by 01–04)
├── src/
│   ├── audio.py                        # AudioPreprocessor, envelope limiter, & 5 alternative normalizers
│   ├── data_pipeline.py                # MultiDatasetPipelineBuilder, feature extraction, Parquet cache
│   ├── dataset.py                      # ICBHIDataset, HFLungSoundDataset, SPRSoundDataset
│   ├── eda_utils.py                    # Statistical tests, ICC/DEFF, PSD, publication plot style
│   ├── runtime.py                      # CUDA/TF32 setup, torch.compile wrapper, variant keys
│   ├── wavelets.py                     # 55 multi-resolution DWT + WPD wavelet features
│   ├── denoising/                      # Wave-U-Net, MANNER, CMGAN, PANNs CNN14 filter, MUSAN/synthetic noise
│   └── classification/                 # Unified training, loss weighting, VRAM loaders, models, evaluation
├── tests/                              # Unit & integration test suite (pytest)
├── pyproject.toml                      # Dependencies, ruff, mypy, and pytest configuration
├── THIRD_PARTY_LICENSES.md             # Attribution & MIT licence texts for vendored/ported models
└── README.md
```

---

## Quickstart & Environment Setup

### Prerequisites
- **Python 3.12+** (pinned in `.python-version`)
- **[uv](https://docs.astral.sh/uv/)** package manager
- *(Optional, recommended for notebooks `05–14`)* NVIDIA GPU with CUDA 12.8 drivers (`pyproject.toml` configures the `pytorch-cu128` index for `torch` / `torchaudio`).

### Installation
```bash
git clone <repository-url>
cd respiratory-sound-analysis
uv sync
```

### Verification & Code Quality
```bash
uv run ruff check src tests   # Linting (pycodestyle, pyflakes, isort, bugbear, bandit, perf, etc.)
uv run mypy src               # Strict static type checking across src/
uv run pytest -q              # Full unit & smoke test suite
```

---

## Data & Pretrained Weights Layout

Raw audio datasets, derived caches, and model checkpoints are excluded from Git (`.gitignore`). Place external assets under `data/` and `models/` before running the notebooks:

```text
data/
├── ICBHI_final_database/               # *.wav, *.txt, ICBHI_Challenge_diagnosis.txt
├── HF_Lung_V1-master/                  # train/ and test/ (*.wav + *.txt annotations)
├── HF_Lung_V1_IP-main/                 # (optional) unannotated WAV files audited in nb 02
├── SPRSound/                           # train2022_*, test2022_*, test2023_*, test2024_*, test2025_*
├── musan/                              # MUSAN noise/speech/music corpus (used in nb 05–06)
└── cache/                              # Auto-created: 4 kHz .npy audio, CNN14 tags, Parquet features

models/
├── panns/                              # Cnn14_mAP=0.431.pth & class_labels_indices.csv (nb 05)
├── beats/                              # BEATs_iter3_plus_AS2M.pt (nb 10)
├── audio_jepa/                         # audio_jepa_base.safetensors (nb 14)
├── atst/                               # ATST-Frame pretrained checkpoint (nb 11)
└── opera/                              # OPERA-CT pretrained checkpoint (nb 12)
```

---

## Analytical Reports

All analytical summaries and technical reports are written in Polish to align directly with the engineering thesis:

- **EDA — Raw Datasets & Synthesis:**
  - [`reports/eda/00_cross_dataset_comparison.md`](reports/eda/00_cross_dataset_comparison.md) — cross-dataset comparison & whole-recording methodology
  - [`reports/eda/01_icbhi_summary.md`](reports/eda/01_icbhi_summary.md) — ICBHI 2017 audit & statistical summary
  - [`reports/eda/02_hf_lung_summary.md`](reports/eda/02_hf_lung_summary.md) — HF\_Lung\_V1 audit, 266 I/E-less recovery & temporal drift
  - [`reports/eda/03_sprsound_summary.md`](reports/eda/03_sprsound_summary.md) — SPRSound paediatric audit, edition drift & anonymous-ID handling
  - [`reports/eda/04_merged_summary.md`](reports/eda/04_merged_summary.md) — merged corpus (`17 022` recordings), CAS/DAS taxonomy & preprocessor evaluation
- **Preprocessing & Denoising:**
  - [`reports/preprocessing/audio_preprocessor_report.md`](reports/preprocessing/audio_preprocessor_report.md) — detailed technical report on `AudioPreprocessor` (`_nolim` vs `_env20`), mathematical formulation, envelope-limiter proof & full-corpus benchmarks
  - [`reports/preprocessing/audio_preprocessing_summary.md`](reports/preprocessing/audio_preprocessing_summary.md) — combined preprocessing & neural denoising (`Wave-U-Net`, `MANNER`, `CMGAN`) report
- **Classification Models:**
  - [`reports/models/classification_models_summary.md`](reports/models/classification_models_summary.md) — cross-architecture evaluation, denoising ablation & logit fusion

To regenerate all **180 publication-grade vector PDF figures** (Type 42 embedded fonts, LaTeX-ready without figure suptitles) in `reports/figures/`:
```bash
uv run jupyter nbconvert --to notebook --execute --inplace \
  notebooks/01_eda_icbhi.ipynb \
  notebooks/02_eda_hf_lung.ipynb \
  notebooks/03_eda_sprsound.ipynb \
  notebooks/04_merge_datasets.ipynb
```

---

## Language Conventions & Third-Party Licences

- **Language:** Jupyter notebooks (`notebooks/*.ipynb`) and analytical reports (`reports/**/*.md`) are written in **Polish** to match the B.Sc. thesis requirements. Core Python modules (`src/`), tests (`tests/`), docstrings, and code comments are written in **English**.
- **Third-Party Code:** Ported and vendored MIT-licensed model components (`CMGAN`, `MANNER`, `PANNs`, `BEATs`, `ATST-Frame`, `OPERA-CT`, `Audio-JEPA`) are documented in [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md). Pretrained weights and external datasets are subject to their respective licences.
