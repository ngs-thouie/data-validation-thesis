"""
shared.py — Dùng chung cho tất cả s1/s2/s3/s4
Load data, model, thresholds, và helper functions.
"""

import pandas as pd
import numpy as np
import pickle, json, os
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix,
    classification_report
)

# ── Paths ──────────────────────────────────────────────────────
BASE    = ".."          # run_experiments/ nằm trong fraud_experiment/
RESULTS = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS, exist_ok=True)

# ── Load data ──────────────────────────────────────────────────
def load_test():
    test = pd.read_parquet(f"{BASE}/data/test.parquet")
    with open(f"{BASE}/data/meta.json") as f:
        meta = json.load(f)
    FEATURES = meta["features"]
    LABEL    = meta["label"]
    X_test   = test[FEATURES]
    y_test   = test[LABEL].values
    print(f"  Test set: {len(test):,} rows | fraud={y_test.sum():,} ({y_test.mean()*100:.3f}%)")
    return test, X_test, y_test, FEATURES

def load_val():
    val = pd.read_parquet(f"{BASE}/data/val.parquet")
    with open(f"{BASE}/data/meta.json") as f:
        meta = json.load(f)
    FEATURES = meta["features"]
    LABEL    = meta["label"]
    X_val    = val[FEATURES]
    y_val    = val[LABEL].values
    return val, X_val, y_val, FEATURES

# ── Load XGBoost model ─────────────────────────────────────────
def load_xgb_model():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with open(f"{BASE}/models/xgboost_model.pkl", "rb") as f:
            model = pickle.load(f)
    return model

# ── Load optimal thresholds (từ step3a) ───────────────────────
def load_thresholds():
    path = os.path.join(RESULTS, "optimal_thresholds.json")
    if not os.path.exists(path):
        raise FileNotFoundError(
            "Chưa có optimal_thresholds.json — chạy step3a_tune_threshold.py trước!"
        )
    with open(path) as f:
        optimal = json.load(f)
    ml_threshold = optimal["ml_only"]["threshold"]
    theta_low    = optimal["hybrid"]["theta_low"]
    theta_high   = optimal["hybrid"]["theta_high"]
    return ml_threshold, theta_low, theta_high

# ── Hard Rules (Fail-Fast) ─────────────────────────────────────
def apply_hard_rules(df):
    """
    Hard Rules check schema, format, and integrity constraints.
    Violations lead to IMMEDIATE REJECT (Fail-Fast principle).
    These records skip Layer 2 (ML) and Layer 3 (Router) entirely.

    HR1: amount <= 0           → HARD REJECT (invalid value)
    HR2: isFlaggedFraud == 1   → HARD REJECT (system alert)

    Returns boolean array: True = hard reject (Fail-Fast)
    """
    hard_reject = np.zeros(len(df), dtype=bool)
    hard_reject |= (df["amount"].values <= 0)          # HR1: invalid amount
    hard_reject |= (df["isFlaggedFraud"].values == 1)  # HR2: system flag
    return hard_reject

# ── Soft Rules (Forward to Router) ─────────────────────────────
def apply_soft_rules(df):
    """
    Soft Rules check business logic and policy-level conditions.
    Violations produce warning signals that are forwarded to the
    Decision Router for cross-referencing with ML scores,
    NOT rejected outright.

    SR1: amount > 10,000,000               → SOFT REJECT signal (+1)
    SR2: type not TRANSFER/CASH_OUT         → SOFT ACCEPT signal (-1)

    Returns array:
      -1 = Soft ACCEPT (low-risk category)
       0 = Neutral (no rule opinion)
      +1 = Soft REJECT (policy warning)
    """
    decisions = np.zeros(len(df), dtype=int)
    decisions[df["amount"].values > 10_000_000] = 1     # SR1: high-amount warning
    not_risky = (df["type_TRANSFER"].values == 0) & (df["type_CASH_OUT"].values == 0)
    decisions[not_risky] = -1                            # SR2: safe category
    return decisions

# ── Combined rules (backward-compatible wrapper) ───────────────
def apply_rules(df):
    """
    Legacy wrapper combining hard + soft rules into single array.
    Used by S1 (Rule-Only) for backward compatibility.

    Returns array: -1 = ACCEPT, 0 = neutral, 1 = REJECT
    """
    hard = apply_hard_rules(df)
    soft = apply_soft_rules(df)
    decisions = soft.copy()
    decisions[hard] = 1  # hard rules override soft decisions
    return decisions

# ── Metrics helper ─────────────────────────────────────────────
def get_metrics(y_true, y_pred, y_proba=None, name=""):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "system"    : name,
        "precision" : round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall"    : round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1"        : round(f1_score(y_true, y_pred, zero_division=0), 4),
        "auc"       : round(roc_auc_score(y_true, y_proba), 4) if y_proba is not None else "N/A",
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }

def print_metrics(metrics):
    print(f"  Precision : {metrics['precision']:.4f}")
    print(f"  Recall    : {metrics['recall']:.4f}")
    print(f"  F1        : {metrics['f1']:.4f}")
    if metrics['auc'] != "N/A":
        print(f"  AUC-ROC   : {metrics['auc']:.4f}")
    print(f"  TP={metrics['tp']:,}  FP={metrics['fp']:,}  TN={metrics['tn']:,}  FN={metrics['fn']:,}")