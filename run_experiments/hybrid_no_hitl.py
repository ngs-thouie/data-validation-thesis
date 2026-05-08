"""
s3_hybrid_no_hitl.py — System 3: Hybrid (Rule + ML), không có HITL
Rule quyết định trước, neutral cases dùng ML. Tự quyết tất cả.

Chạy: python s3_hybrid_no_hitl.py
      (chạy s2_ml_only.py trước để có ml_scores_test.npy)
Output: results/s3_hybrid_no_hitl.csv
"""

import pandas as pd
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from shared import (load_test, load_xgb_model, load_thresholds,
                    apply_rules, get_metrics, print_metrics, RESULTS)
from sklearn.metrics import classification_report

print("=" * 50)
print("S3: HYBRID — NO HITL")
print("=" * 50)

# ── Load ───────────────────────────────────────────────────────
print("\nLoading test set...")
test, X_test, y_test, FEATURES = load_test()
ml_threshold, _, _ = load_thresholds()

# Load ml_scores từ s2 nếu đã có, không thì predict lại
scores_path = f"{RESULTS}/ml_scores_test.npy"
if os.path.exists(scores_path):
    ml_scores = np.load(scores_path)
    print(f"  ML scores loaded from cache.")
else:
    print(f"  Predicting ML scores (chạy s2 trước để cache)...")
    xgb_model = load_xgb_model()
    ml_scores = xgb_model.predict_proba(X_test)[:, 1]

print(f"  ML threshold : {ml_threshold}")

# ── Apply rules ────────────────────────────────────────────────
print("\nApplying rules...")
rule_decisions = apply_rules(test)

n_reject  = (rule_decisions == 1).sum()
n_accept  = (rule_decisions == -1).sum()
n_neutral = (rule_decisions == 0).sum()
print(f"  Rule REJECT  : {n_reject:,} ({n_reject/len(test)*100:.1f}%)")
print(f"  Rule ACCEPT  : {n_accept:,} ({n_accept/len(test)*100:.1f}%)")
print(f"  Rule NEUTRAL : {n_neutral:,} — passed to ML")

# ── S3 logic ───────────────────────────────────────────────────
# Rule=REJECT  → fraud
# Rule=ACCEPT  → legit
# Rule=NEUTRAL → dùng ML score
s3_preds = np.zeros(len(y_test), dtype=int)
s3_preds[rule_decisions == 1]  = 1
s3_preds[rule_decisions == -1] = 0

neutral = (rule_decisions == 0)
s3_preds[neutral] = (ml_scores[neutral] >= ml_threshold).astype(int)

ml_decided = neutral.sum()
ml_fraud   = s3_preds[neutral].sum()
print(f"\n  ML decided on {ml_decided:,} neutral cases → flagged {ml_fraud:,} as fraud")

# ── Metrics ────────────────────────────────────────────────────
print("\nResults:")
metrics = get_metrics(y_test, s3_preds, ml_scores, name="S3_Hybrid_NoHITL")
print_metrics(metrics)

print("\nClassification Report:")
print(classification_report(y_test, s3_preds,
                             target_names=["Legit", "Fraud"],
                             zero_division=0))

# ── So sánh nhanh với S2 ──────────────────────────────────────
s2_path = f"{RESULTS}/s2_ml_only.csv"
if os.path.exists(s2_path):
    s2 = pd.read_csv(s2_path).iloc[0]
    print(f"Quick comparison vs S2 ML-Only:")
    print(f"  {'Metric':<12} {'S2 ML-Only':>12} {'S3 Hybrid':>12} {'Δ':>8}")
    print(f"  {'-'*48}")
    for col in ["precision", "recall", "f1"]:
        delta = metrics[col] - s2[col]
        sign  = "+" if delta >= 0 else ""
        print(f"  {col:<12} {s2[col]:>12.4f} {metrics[col]:>12.4f} {sign}{delta:>7.4f}")
    print(f"\n  → Nếu S3 ≈ S2: hybrid logic không làm hại accuracy")
    print(f"  → Nếu S3 > S2: rules đóng góp thêm signal")

# ── Save ───────────────────────────────────────────────────────
pd.DataFrame([metrics]).to_csv(f"{RESULTS}/s3_hybrid_no_hitl.csv", index=False)
print(f"\nSaved: results/s3_hybrid_no_hitl.csv")
print("Done.")