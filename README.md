# VibNet — Cross-Dataset & Cross-Condition Machinery Fault Diagnosis

**VibNet** is a modular research framework for rotating machinery fault diagnosis from vibration signals across heterogeneous experimental rigs and operating conditions, built around **Multi-Source Transfer Learning**, **Supervised Contrastive Learning**, and leak-free **Leave-One-Condition-Out (LOCO)** evaluation.

---

## Overview

The **VibNet** ecosystem is organized into two complementary scientific tracks sharing common data registries, physical preprocessing, and LOCO evaluation protocols (`src/vibnet/`):

1. **TabVibNet (Multi-Domain Feature Pipeline & Transfer Learning):**
   - Extracts **141 statistical, spectral (FFT/Welch PSD), Wavelet Packet (`db4`), and Empirical Mode Decomposition (EMD) features** from non-overlapping **1-second** physical windows (`L = fs` samples).
   - Preserves native domain fault vocabularies via **domain-specific classification heads** paired with shared encoders across **Multi-Head MLPs**, **Supervised Contrastive MLPs (`SupConLoss`)**, and **TabNet** (`TabNetPretrainer` + `TabNetClassifier`), benchmarked against library-default and tuned classical baselines under strict LOCO isolation.
2. **VibNet-1D (Time-Domain Modular Architecture):**
   - Provides standardized 1D window contracts (`TimeDomainWindowBatch`), paired LOCO partition adapters (`TimeDomainLOCOAdapter`), 1D time-domain transforms (`detrend`, polyphase resampling, RMS/Z-score normalization), and configuration templates (`configs/time_domain/`) for end-to-end 1D neural architectures operating directly on raw/normalized time-domain windows.

---

## Repository Structure

```text
VibNet/
├── pyproject.toml                          # Editable package configuration (`vibnet`, `pip install -e .`)
├── requirements.txt                        # Core scientific, classical ML, and deep learning dependencies
├── configs/                                # Declarative YAML experiment and dataset configurations
│   ├── datasets.yaml                       # Canonical metadata & sampling rates (`fs_hz`) for all datasets
│   ├── paper_v2_all6_smote.yaml            # Definitive paper protocol (All6_SMOTE pretraining, DG, DA, TL, baselines)
│   ├── da_dg_tl_matrix.yaml                # Multi-round DA / DG / TL experimental matrix configuration
│   ├── scratch_vs_tl.yaml                  # Paired Scratch vs. Transfer Learning benchmark configuration
│   ├── scratch_vs_tl_classical_baselines.yaml
│   ├── tabvibnet/                          # TabVibNet modular YAML configurations
│   │   ├── tl_cross_dataset_mlp_tabnet.yaml
│   │   ├── tl_contrastive_mlp.yaml
│   │   └── tl_variants_and_balance.yaml
│   └── time_domain/                        # Configuration templates for 1D time-domain experiments
│       └── template_1d_loco.yaml
├── docs/                                   # Scientific protocol specs, summaries & ADRs
│   ├── project_overview.md
│   ├── datasets_and_protocols.md
│   ├── dataset_mapping.md
│   ├── reproducibility.md
│   ├── experiments/
│   │   ├── baseline_loco_v2.md
│   │   └── scratch_vs_tl.md
│   ├── results/
│   │   └── tabvibnet_summary.md
│   └── decisions/                          # Architecture Decision Records (ADR-001 .. ADR-004)
├── experiments/                            # Clean modular experiment entrypoints
│   ├── tabvibnet/
│   │   ├── README.md
│   │   ├── run_cross_dataset_tl.py         # Multi-source cross-dataset TL runner (MLP vs. TabNet)
│   │   ├── run_contrastive_tl.py           # Supervised Contrastive Multi-Head MLP runner
│   │   └── run_variants_and_balance.py     # Target balancing strategy runner (`--stage balance`)
│   └── time_domain/
│       └── README.md                       # Contracts for fair TabVibNet vs. VibNet-1D comparisons
├── notebooks/                              # Google Colab workflows for data prep & 1D time-domain ablations
│   ├── colab_prepare_processed_data.ipynb
│   ├── colab_smoke_test_1d.ipynb
│   └── colab_time_scratch_ablation.ipynb
├── scripts/                                # Report exporters, validation CLIs, and automated Linux setup
│   ├── setup/                              # Idempotent installer, dataset downloader, and data preparer
│   │   ├── download_datasets.py
│   │   ├── prepare_datasets.py
│   │   ├── validate_installation.py
│   │   ├── install_linux.sh
│   │   └── setup_config.yaml
│   ├── exp_tl_cross_dataset_mlp_tabnet.py
│   ├── exp_tl_contrastive_mlp.py
│   ├── exp_tl_balance_strategies.py
│   ├── export_paper_v2_report.py
│   ├── export_paper_v2_baselines_comparison.py
│   ├── export_da_dg_tl_report.py
│   ├── run_statistical_tests.py
│   ├── audit_experimental_results.py
│   └── validate_dataset_tl.py
├── src/
│   ├── config.py                           # Path & environment variable resolution (`VIBNET_*_DIR`)
│   ├── vibnet/                             # Consolidated modular Python package (`src.vibnet`)
│   │   ├── data/                           # Canonical dataset registry, transactional I/O & validation
│   │   ├── preprocessing/                  # Healthy-reference RMS normalization & leak-free scaling
│   │   ├── evaluation/                     # LOCO splits, paper_v2/matrix protocols, balancing, metrics & provenance
│   │   ├── tabular/                        # TabVibNet 141-feature spec & model facades
│   │   └── signal/                         # VibNet-1D time-domain window contracts & LOCO alignment
│   ├── data/                               # 1s windowing (`make_dataset.py`, `make_dataset_tl.py`), 1D transforms & resampling
│   ├── preprocessing/                      # Dataset-level `detrended_rms` normalization CLI
│   ├── features/                           # 141-feature extractors (`extractors_v2.py`, `signalai_wrapper.py`)
│   ├── models/                             # SupCon MLP, Multi-Head MLP/TabNet, and 1D ResNet models
│   └── experiments/                        # Paper protocol runners (`run_paper_v2_*`, `run_baseline_loco_v2.py`, etc.)
└── tests/                                  # Unit & synthetic integration test suites
```

---

## Installation

### 1. Clone and Create a Virtual Environment

```bash
git clone https://github.com/vfrocha/VibNet.git
cd VibNet
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 2. Install Dependencies, `vibdata` Fork, and Editable Package

```bash
python -m pip install -r requirements.txt
python -m pip install git+https://github.com/vfrocha/vibdata.git
python -m pip install -e .
```

*(Optional: for an automated Linux installation with CUDA detection and dataset provisioning, see [`scripts/setup/README.md`](scripts/setup/README.md) and `bash scripts/setup/install_linux.sh`.)*

### 3. External Storage Configuration (Optional)

By default, data and outputs resolve under `<repo_root>/data/` and `<repo_root>/results/`. Both `data/*` and `results/*` are git-ignored by default, except for the lightweight official paper result tables (`.csv`, `.xlsx`, `.json`, `.md`) versioned under `results/da_dg_tl_matrix/run_paper_v2_*/` for reproducibility and data availability. You can override any directory via environment variables defined in [`src/config.py`](src/config.py):

```bash
export VIBNET_RAW_DIR="/path/to/vibnet/raw"
export VIBNET_PROCESSED_DIR="/path/to/vibnet/processed"
export VIBNET_PROCESSED_TL_DIR="/path/to/vibnet/processed_tl"
export VIBNET_RESULTS_DIR="/path/to/vibnet/results"
```

---

## Reproducing Paper Experiments (TabVibNet & Default Baselines)

### 1. Dataset Preparation (1-Second Physical Windowing & `detrended_rms` Normalization)

First, inspect and download the canonical raw vibration datasets:

```bash
python scripts/setup/download_datasets.py --list
python scripts/setup/download_datasets.py
```

Next, generate the **1-second** linearly detrended physical windows (`data/processed/` and `data/processed_tl/detrended/`) and compute the healthy-reference RMS normalized variant (`data/processed_tl/detrended_rms/`, [ADR-001](docs/decisions/001-rms-reference-normalization-and-detrending.md)):

```bash
# Recommended transactional pipeline (prepares 1s windows + detrended_rms + manifest validation)
python scripts/setup/prepare_datasets.py --variants processed_1d detrended detrended_rms

# Or run the standalone dataset & normalization stages directly
python -m src.data.make_dataset
python -m src.preprocessing.normalize_dataset_tl --datasets all --variants detrended --use-processed-fallback
python scripts/validate_dataset_tl.py --variants detrended
```

### 2. Default-Hyperparameter Baselines under LOCO (`Leave-One-Condition-Out`)

Evaluates `RandomForest_Default`, `SVM_Default`, `LightGBM_Default`, and `TabNet_Scratch_Default` using library default hyperparameters across all 5 native target datasets (`CWRU_12k`, `CWRU_48k`, `PU`, `HUST_Gearbox`, `UOEMD`) with leak-free fold-local `StandardScaler` on `data/processed/`:

```bash
# Validate execution plan and job manifest without training
python -m src.experiments.run_paper_v2_baselines_default \
  --config configs/paper_v2_all6_smote.yaml \
  --dry-run

# Run all 5 target datasets under strict LOCO isolation
python -m src.experiments.run_paper_v2_baselines_default \
  --config configs/paper_v2_all6_smote.yaml

# Optional: export comparison tables against TabVibNet TL
python scripts/export_paper_v2_baselines_comparison.py
```

### 3. TabVibNet Pretraining & Transfer Learning (Domain-Specific Heads)

#### A. Main Paper Protocol (`paper_v2_all6_smote`: Pretrain, DG, SSDA, and LOCO TL)

Runs unsupervised `All6_SMOTE` TabNet pretraining (6,000 windows from 6 source rigs) followed by 8-class Zero-Shot Domain Generalization (`dg`), 5-class SSDA 10/90 (`da`), and native-vocabulary LOCO Fine-Tuning (`tl`) with domain-specific heads:

```bash
# Inspect deterministic execution plan and SHA-256 provenance
python -m src.experiments.run_paper_v2_all6_smote \
  --config configs/paper_v2_all6_smote.yaml \
  --stages pretrain dg da tl \
  --dry-run

# Execute full TabVibNet pretraining + transfer learning stages
python -m src.experiments.run_paper_v2_all6_smote \
  --config configs/paper_v2_all6_smote.yaml \
  --stages pretrain dg da tl

# Export consolidated Excel and Markdown summary reports
python scripts/export_paper_v2_report.py
```

#### B. Modular TabVibNet Entrypoints (`experiments/tabvibnet/`)

For the multi-source cross-dataset factorial benchmark (`MLP` vs. `TabNet`), supervised contrastive pretraining (`SupConLoss`), and target-only class balancing studies:

```bash
# 1. Cross-dataset multi-source TL benchmark (15 source subsets x 5 targets x 3 seeds)
python experiments/tabvibnet/run_cross_dataset_tl.py --dry-run
python experiments/tabvibnet/run_cross_dataset_tl.py

# 2. Supervised Contrastive Multi-Head MLP ablation (CWRU_12k|MFPT -> CWRU_48k)
python experiments/tabvibnet/run_contrastive_tl.py --dry-run
python experiments/tabvibnet/run_contrastive_tl.py

# 3. Target-only balancing strategies (`none`, `smote`, `hybrid`, `class_weights`)
python experiments/tabvibnet/run_variants_and_balance.py --stage balance --dry-run
python experiments/tabvibnet/run_variants_and_balance.py --stage balance
```

---

## Paper Result Tables

For transparency and *Data Availability*, the lightweight official paper result tables, job manifests, and summary reports (`.csv`, `.xlsx`, `.json`, `.md`) are versioned in the repository (while heavy model checkpoints `.pt`/`.zip`/`.npz` and raw `.log` files remain git-ignored):

- **TabVibNet Main Paper Protocol (`All6_SMOTE` — Pretraining, DG, SSDA, LOCO TL):**
  - Summary tables: [`paper_v2_summary.csv`](results/da_dg_tl_matrix/run_paper_v2_all6_smote_ssda10/paper_v2_summary.csv) | [`paper_v2_summary.json`](results/da_dg_tl_matrix/run_paper_v2_all6_smote_ssda10/paper_v2_summary.json)
  - Formatted workbook & Markdown summary: [`relatorio_paper_v2_all6_smote.xlsx`](results/da_dg_tl_matrix/run_paper_v2_all6_smote_ssda10/relatorio_paper_v2_all6_smote.xlsx) | [`resumo_paper_v2.md`](results/da_dg_tl_matrix/run_paper_v2_all6_smote_ssda10/resumo_paper_v2.md)
  - Run provenance: [`run_metadata_paper_v2.json`](results/da_dg_tl_matrix/run_paper_v2_all6_smote_ssda10/run_metadata_paper_v2.json)
- **Default-Hyperparameter LOCO Baselines (`RandomForest`, `SVM`, `LightGBM`, `TabNet Scratch`):**
  - Summary tables: [`baselines_default_summary.csv`](results/da_dg_tl_matrix/run_paper_v2_baselines_default/baselines_default_summary.csv) | [`baselines_default_summary.json`](results/da_dg_tl_matrix/run_paper_v2_baselines_default/baselines_default_summary.json)
  - Baseline vs. TL comparison: [`comparativo_baselines_fixos_vs_default_vs_tl.csv`](results/da_dg_tl_matrix/run_paper_v2_baselines_default/comparativo_baselines_fixos_vs_default_vs_tl.csv) | [`comparativo_baselines_fixos_vs_default_vs_tl.xlsx`](results/da_dg_tl_matrix/run_paper_v2_baselines_default/comparativo_baselines_fixos_vs_default_vs_tl.xlsx)
  - Run provenance: [`run_metadata_baselines_default.json`](results/da_dg_tl_matrix/run_paper_v2_baselines_default/run_metadata_baselines_default.json)
- **Consolidated TabVibNet Summary:**
  - [`docs/results/tabvibnet_summary.md`](docs/results/tabvibnet_summary.md)

---

## Time-Domain Extension (VibNet-1D)

To support reproducible future comparisons between end-to-end 1D time-domain models (`1D-CNN`, `ResNet1D`, `WDCNN`) and **TabVibNet** under identical LOCO splits, the repository preserves dedicated time-domain contracts and templates:

- **Contracts & LOCO Alignment:** [`src/vibnet/signal/contracts.py`](src/vibnet/signal/contracts.py) (`TimeDomainDatasetSpec`, `TimeDomainWindowBatch`, `TimeDomainLOCOAdapter`, `verify_tabular_signal_loco_alignment`).
- **Configuration Template & Protocol Guide:** [`configs/time_domain/template_1d_loco.yaml`](configs/time_domain/template_1d_loco.yaml) and [`experiments/time_domain/README.md`](experiments/time_domain/README.md).
- **1D Resampling & Scratch Ablation:** [`src/data/transforms_1d.py`](src/data/transforms_1d.py), [`src/models/build_1d_time.py`](src/models/build_1d_time.py), [`src/models/resnet1d_time.py`](src/models/resnet1d_time.py), and [`src/experiments/run_time_scratch_ablation.py`](src/experiments/run_time_scratch_ablation.py).

---

## Testing & Verification

Run the full unit test suite from the repository root:

```bash
python -m unittest discover -s tests -v
```
