"""
s2_ml_only.py — System 2: ML-Only (XGBoost)
Chỉ dùng XGBoost với threshold đã tune từ step3a.

Chạy: python s2_ml_only.py
Output: results/s2_ml_only.csv
"""

import pandas as pd
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from shared import (load_test, load_xgb_model, load_thresholds,
                    get_metrics, print_metrics, RESULTS)
from sklearn.metrics import classification_report

print("=" * 50)
print("S2: ML-ONLY (XGBoost)")
print("=" * 50)

# ── Load ───────────────────────────────────────────────────────
print("\nLoading test set and model...")
test, X_test, y_test, FEATURES = load_test()
xgb_model    = load_xgb_model()
ml_threshold, _, _ = load_thresholds()
print(f"  ML threshold : {ml_threshold}")

# ── Predict ────────────────────────────────────────────────────
print("\nPredicting...")
ml_scores = xgb_model.predict_proba(X_test)[:, 1]
s2_preds  = (ml_scores >= ml_threshold).astype(int)

# Score distribution
print(f"\nScore distribution:")
for t in [0.1, 0.3, 0.5, 0.7, 0.9]:
    print(f"  score > {t}: {(ml_scores > t).sum():>8,} ({(ml_scores > t).mean()*100:.2f}%)")

# ── Metrics ────────────────────────────────────────────────────
print(f"\nResults (threshold={ml_threshold}):")
metrics = get_metrics(y_test, s2_preds, ml_scores, name="S2_ML_Only")
print_metrics(metrics)

print("\nClassification Report:")
print(classification_report(y_test, s2_preds,
                             target_names=["Legit", "Fraud"],
                             zero_division=0))

# ── Threshold sensitivity (xung quanh điểm tối ưu) ────────────
from sklearn.metrics import f1_score, precision_score, recall_score
print("Threshold sensitivity (±0.10 quanh optimal):")
print(f"  {'Threshold':>10} {'F1':>8} {'Precision':>10} {'Recall':>8} {'Predicted':>10}")
print(f"  {'-'*50}")
for t in np.arange(max(0.05, ml_threshold - 0.10),
                   min(0.99, ml_threshold + 0.11), 0.05):
    preds = (ml_scores >= t).astype(int)
    f1 = f1_score(y_test, preds, zero_division=0)
    p  = precision_score(y_test, preds, zero_division=0)
    r  = recall_score(y_test, preds, zero_division=0)
    marker = " <-" if abs(t - ml_threshold) < 0.01 else ""
    print(f"  {t:>10.2f} {f1:>8.4f} {p:>10.4f} {r:>8.4f} {preds.sum():>10,}{marker}")

# ── Save ───────────────────────────────────────────────────────
pd.DataFrame([metrics]).to_csv(f"{RESULTS}/s2_ml_only.csv", index=False)

# Lưu thêm ml_scores để dùng lại ở s3/s4 (tiết kiệm thời gian predict)
np.save(f"{RESULTS}/ml_scores_test.npy", ml_scores)

print(f"\nSaved: results/s2_ml_only.csv")
print(f"Saved: results/ml_scores_test.npy  (reuse in s3/s4)")
print("Done.")