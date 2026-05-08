# 🛡️ Hybrid Data Validation System for Fraud Detection

> **Graduation Thesis** — Ngoc Thao · 5C22 · HANU  
> A three-layer architecture combining **Rule Engine + Machine Learning + Human-in-the-Loop** for financial transaction fraud detection.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-ML-orange?logo=xgboost)
![Streamlit](https://img.shields.io/badge/Streamlit-Demo-FF4B4B?logo=streamlit&logoColor=white)
![Tauri](https://img.shields.io/badge/Tauri-Desktop-24C8D8?logo=tauri&logoColor=white)
![SHAP](https://img.shields.io/badge/SHAP-Explainability-green)

---

## 📋 Table of Contents

- [Overview](#overview)
- [System Architecture](#system-architecture)
- [Key Results](#key-results)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Running Experiments](#running-experiments)
- [Streamlit Demo](#streamlit-demo)
- [Desktop App](#desktop-app)
- [Dataset](#dataset)
- [Figures](#figures)
- [License](#license)

---

## Overview

Traditional fraud detection systems rely on either static rules (high precision, low recall) or black-box ML models (lacks transparency and governance). This thesis proposes a **hybrid architecture** that combines the best of both approaches with a Human-in-the-Loop (HITL) review layer for uncertain cases.

### The Problem

| Approach | Strength | Weakness |
|----------|----------|----------|
| Rule-Only | Deterministic, auditable | Catches < 1% of fraud (F1 = 0.019) |
| ML-Only | High detection rate | Black-box, no governance, gray zone errors |
| **Hybrid + HITL** | **Best of both + human oversight** | **Requires human reviewers for ~6% of cases** |

### The Solution — Three-Layer Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                    INCOMING TRANSACTION                          │
└──────────────────┬───────────────────────────────────────────────┘
                   ▼
┌──────────────────────────────────────────────────────────────────┐
│  LAYER 1: RULE ENGINE                                            │
│  ┌─────────────────────────┐  ┌────────────────────────────────┐ │
│  │ Hard Rules (Fail-Fast)  │  │ Soft Rules (Signal Forward)    │ │
│  │ HR1: amount ≤ 0 → REJECT│  │ SR1: amount > 10M → warn     │ │
│  │ HR2: isFlagged  → REJECT│  │ SR2: safe type    → accept   │ │
│  └────────────┬────────────┘  └──────────────┬─────────────────┘ │
│               │ IMMEDIATE                    │ Signal (-1/0/+1)  │
│               ▼ REJECT                       ▼                   │
└──────────────────────────────────────────────────────────────────┘
                                               │
                   ┌───────────────────────────▼──────────────────┐
                   │  LAYER 2: ML MODEL (XGBoost)                 │
                   │  Fraud probability score ∈ [0, 1]            │
                   │  + SHAP explanations for each prediction     │
                   └───────────────────────────┬──────────────────┘
                                               │
                   ┌───────────────────────────▼──────────────────┐
                   │  LAYER 3: DECISION ROUTER                    │
                   │                                              │
                   │  Combines Rule signal + ML score             │
                   │  using dual thresholds (θ_low, θ_high)       │
                   │                                              │
                   │  ┌──────────┐ ┌──────────┐ ┌──────────────┐ │
                   │  │Case 1    │ │Case 4    │ │Case 2,3,5    │ │
                   │  │AUTO      │ │AUTO      │ │HITL QUEUE    │ │
                   │  │ACCEPT    │ │REJECT    │ │Human Review  │ │
                   │  │(~94%)    │ │(<1%)     │ │(~6%)         │ │
                   │  └──────────┘ └──────────┘ └──────────────┘ │
                   └──────────────────────────────────────────────┘
```

---

## Key Results

Evaluation on **80,831 test transactions** (1,022 fraud, 79,809 legitimate):

| System | Precision | Recall | F1-Score | AUC-ROC |
|--------|-----------|--------|----------|---------|
| S1: Rule-Only | 0.8333 | 0.0098 | 0.0193 | N/A |
| S2: ML-Only (XGBoost) | 0.6738 | 0.5558 | 0.6091 | 0.9672 |
| S3: Hybrid (no HITL) | 0.6749 | 0.5626 | 0.6137 | 0.9672 |
| **S4: Hybrid + HITL** | **1.0000** | **0.8366** | **0.9110** | **0.9672** |

> **S4 achieves F1 = 0.911** — a **+49.5%** improvement over ML-only — while auto-deciding **94.17%** of transactions and routing only **5.83%** to human reviewers.

### HITL Queue Efficiency

- Auto-decided: **94.17%** of all transactions (accuracy: 99.78%)
- HITL queue: **5.83%** (fraud concentration: 17.92% vs baseline 1.26%)
- Cost: ~583 human reviews per 10,000 transactions (~48.6 hours @ 5 min/case)

---

## Project Structure

```
data-validation-thesis/
│
├── 📄 README.md                     ← You are here
├── 📄 .gitignore
├── 📄 tune_threshold.py             ← Threshold optimization (θ_low, θ_high)
│
├── 📂 data/                         ← Dataset (see Dataset section)
│   ├── meta.json                    ← Feature list & label name
│   ├── test.parquet                 ← Test split (80K transactions)
│   └── val.parquet                  ← Validation split (for threshold tuning)
│
├── 📂 models/                       ← Trained ML models
│   ├── xgboost_model.pkl            ← Main XGBoost classifier
│   ├── logistic_model.pkl           ← Baseline logistic regression
│   └── training_metrics.json        ← Training performance metrics
│
├── 📂 notebooks/                    ← Model training (Google Colab)
│   └── README.md                    ← Instructions for Colab notebook
│
├── 📂 run_experiments/              ← Core experiments (S1–S4)
│   ├── shared.py                    ← Shared utils (rules, metrics, data loading)
│   ├── rule_only.py                 ← S1: Rule-based only
│   ├── ml_only.py                   ← S2: ML-only (XGBoost)
│   ├── hybrid_no_hitl.py            ← S3: Hybrid without HITL
│   ├── hybrid_hitl.py               ← S4: Hybrid + HITL (proposed)
│   ├── shap_analysis.py             ← SHAP explainability analysis
│   └── results/                     ← Experiment outputs (CSV, JSON)
│
├── 📂 fraud_experiment/             ← Extended analysis
│   ├── noise_test.py                ← Noise robustness testing
│   ├── threshold_sweep.py           ← Threshold sensitivity sweep
│   ├── generate_figures.py          ← Thesis figure generation
│   ├── analyze_hitl_volume.py       ← HITL queue analysis
│   └── results/                     ← Analysis outputs
│
├── 📂 figures/                      ← Thesis figures (PNG)
│   ├── fig1_system_comparison.png
│   ├── fig2_threshold_tradeoff.png
│   ├── ...
│   └── fig10_shap_waterfall_example.png
│
├── 📂 results/                      ← Global results
│   └── optimal_thresholds.json      ← Best θ_low=0.1, θ_high=0.9
│
├── 📂 demo/                         ← Streamlit interactive demo
│   ├── app.py                       ← Main Streamlit application
│   ├── shared.py                    ← Demo-specific utilities
│   ├── prepare_demo.py              ← Sample preparation script
│   ├── models/                      ← Model copies for demo
│   └── results/                     ← Demo thresholds
│
└── 📂 thao-datn-desktop-0.1.3/      ← Tauri desktop application
    ├── src/                         ← React frontend
    ├── src-tauri/                   ← Rust backend
    └── README.md                    ← Desktop app documentation
```

---

## Getting Started

### Prerequisites

- **Python 3.10+** with pip
- **Node.js 20+** (for desktop app)
- **Rust** (for Tauri desktop app, optional)

### 1. Clone the Repository

```bash
git clone https://github.com/ngs-thouie/data-validation-thesis.git
cd data-validation-thesis
```

### 2. Install Python Dependencies

```bash
pip install pandas numpy scikit-learn xgboost matplotlib shap streamlit
```

### 3. Download Dataset

See [Dataset](#dataset) section below to download the PaySim data and prepare train/test splits.

---

## Running Experiments

The experiments compare 4 systems. Run them in order:

```bash
# Step 1: Tune thresholds on validation set
python tune_threshold.py

# Step 2: Run experiments (from run_experiments/ folder)
cd run_experiments
python rule_only.py          # S1: Rule-Only
python ml_only.py            # S2: ML-Only (also caches scores for S3/S4)
python hybrid_no_hitl.py     # S3: Hybrid without HITL
python hybrid_hitl.py        # S4: Hybrid + HITL (proposed architecture)

# Step 3: SHAP explainability analysis
python shap_analysis.py

# Step 4: Extended analysis (optional)
cd ../fraud_experiment
python noise_test.py         # Noise robustness
python threshold_sweep.py    # Threshold sensitivity
python generate_figures.py   # Generate thesis figures
```

Results are saved to `run_experiments/results/` and `figures/`.

---

## Streamlit Demo

An interactive web portal for exploring the hybrid system:

```bash
cd demo
streamlit run app.py
```

**Features:**
- 📊 **Dashboard** — Live evaluation of all 4 systems with comparison charts
- 🔍 **Transaction Inspector** — Drill down into any transaction to see how each layer processes it
- 👤 **HITL Review Center** — Simulate human review of uncertain transactions with SHAP explanations
- ⚙️ **System Settings** — Adjust thresholds and parameters

> **Note:** First run `python prepare_demo.py` to generate `demo_samples.csv` from the test set.

---

## Desktop App

A Tauri-based desktop application (**Fraud Sentinel AI**) for CSV data validation:

```bash
cd thao-datn-desktop-0.1.3
npm install
npm run dev            # Frontend only (browser)
npm run tauri:dev      # Full desktop app (requires Rust)
```

---

## Model Training (Google Colab)

The ML models (XGBoost, Logistic Regression) were trained on Google Colab due to the large dataset size (~6.3M transactions).

See [`notebooks/README.md`](notebooks/README.md) for:
- Link to the Colab notebook
- Training configuration and hyperparameters
- Instructions to reproduce the training process

Pre-trained models are already included in `models/` — you can skip training and go directly to experiments.

---

## Dataset

This project uses the **PaySim** synthetic financial dataset:

> **PaySim: A Financial Mobile Money Simulator**  
> Lopez-Rojas, E. A., Elmir, A., & Axelsson, S. (2016)  
> [Kaggle: Synthetic Financial Datasets For Fraud Detection](https://www.kaggle.com/datasets/ealaxi/paysim1)

### Download & Prepare

1. Download `PS_20174392719_1491204439457_log.csv` from Kaggle (~470 MB)
2. Place it in the `data/` folder
3. The train/val/test splits are already provided as `.parquet` files

### Dataset Statistics

| Split | Transactions | Fraud | Fraud Rate |
|-------|-------------|-------|------------|
| Train | ~5.1M | ~6,300 | 0.13% |
| Val | ~640K | ~800 | 0.13% |
| Test | 80,831 | 1,022 | 1.26% |

### Features (14)

| Feature | Description |
|---------|-------------|
| `amount` | Transaction amount |
| `step` | Time step (1 step = 1 hour) |
| `isFlaggedFraud` | Legacy system fraud flag |
| `type_TRANSFER` | One-hot: transfer transaction |
| `type_CASH_OUT` | One-hot: cash-out transaction |
| `type_PAYMENT` | One-hot: payment transaction |
| `type_CASH_IN` | One-hot: cash-in transaction |
| `type_DEBIT` | One-hot: debit transaction |
| `is_merchant_dest` | Destination is merchant account |
| `orig_zero_before` | Origin had zero balance before |
| `dest_zero_before` | Destination had zero balance before |
| `amount_log` | Log-transformed amount |
| `hour` | Hour of day (derived from step) |
| `day` | Day (derived from step) |

---

## Figures

All thesis figures are in the `figures/` directory:

| Figure | Description |
|--------|-------------|
| `fig1` | System comparison (S1–S4) Precision/Recall/F1 |
| `fig2` | Threshold trade-off analysis |
| `fig3` | Noise degradation test |
| `fig4` | HITL queue composition |
| `fig5` | Feature importance (XGBoost native) |
| `fig6` | HITL sensitivity (human accuracy impact) |
| `fig7` | SHAP global feature importance |
| `fig8` | SHAP beeswarm plot |
| `fig9` | SHAP: HITL queue vs auto-decided cases |
| `fig10` | SHAP waterfall (single case explanation) |

---

## Routing Cases Explained

The Decision Router classifies each transaction into 5 cases:

| Case | Condition | Action | Volume |
|------|-----------|--------|--------|
| **Hard Reject** | `amount ≤ 0` or `isFlagged = 1` | Immediate REJECT (skip ML) | < 0.1% |
| **Case 1** | Rule ≠ REJECT and ML score < θ_low | Auto ACCEPT | ~94% |
| **Case 2** | Rule = REJECT but ML score < θ_low | HITL (conflict) | Rare |
| **Case 3** | θ_low ≤ ML score ≤ θ_high | HITL (uncertain) | ~5% |
| **Case 4** | Rule = REJECT and ML score > θ_high | Auto REJECT | < 1% |
| **Case 5** | Rule ≠ REJECT but ML score > θ_high | HITL (conflict) | ~1% |

Optimal thresholds: **θ_low = 0.10** · **θ_high = 0.90** (tuned on validation set, maximizing E2E F1).

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| ML Model | XGBoost, Logistic Regression (baseline) |
| Explainability | SHAP (TreeExplainer) |
| Rule Engine | Custom Python (deterministic rules) |
| Experiments | scikit-learn, NumPy, Pandas |
| Visualization | Matplotlib |
| Demo Portal | Streamlit |
| Desktop App | Tauri 2 + React + TypeScript + Rust |
| Training | Google Colab (GPU) |

---

## License

This project is part of an undergraduate thesis at HANU. For academic use only.

---

<p align="center">
  <b>Ngoc Thao · 5C22 · HANU</b><br>
  Hybrid Data Validation for Financial Fraud Detection
</p>
