# 🧠 Model Training (`notebooks/`)

The ML models were trained on **Google Colab** due to the large dataset size (~6.3M transactions).

## Training Details

| Model | Algorithm | Val AUC | Best Threshold | Val F1 |
|-------|-----------|---------|----------------|--------|
| **XGBoost** (primary) | XGBClassifier | 0.9788 | 0.55 | 0.6172 |
| Logistic Regression (baseline) | LogisticRegression | 0.9635 | 0.89 | 0.2484 |

### XGBoost Feature Importance (Training)

| Rank | Feature | Importance |
|------|---------|------------|
| 1 | `dest_zero_before` | 0.2203 |
| 2 | `type_TRANSFER` | 0.1707 |
| 3 | `type_PAYMENT` | 0.0932 |
| 4 | `type_CASH_OUT` | 0.0818 |
| 5 | `amount_log` | 0.0741 |

## How to Reproduce

1. Open the training notebook in Google Colab
2. Upload `data/PS_20174392719_1491204439457_log.csv` to Colab (or mount Google Drive)
3. Run all cells — the notebook will:
   - Load and preprocess the PaySim dataset
   - Engineer features (one-hot encoding, log transform, time features)
   - Split into train/val/test
   - Train XGBoost and Logistic Regression models
   - Save models to `models/` and splits to `data/`

## Pre-trained Models

If you don't want to retrain, the pre-trained models are already included:
- `models/xgboost_model.pkl` — Primary XGBoost model
- `models/logistic_model.pkl` — Baseline logistic regression
- `models/training_metrics.json` — Training performance metrics

## Colab Notebook

> **TODO:** Place your exported `.ipynb` file in this folder.  
> In Colab: `File → Download → Download .ipynb`
