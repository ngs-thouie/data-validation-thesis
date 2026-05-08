"""
s1_rule_only.py — System 1: Rule-Based Only
Chỉ dùng 4 deterministic rules, không có ML.

Chạy: python s1_rule_only.py
Output: results/s1_rule_only.csv
"""

import pandas as pd
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from shared import load_test, apply_rules, get_metrics, print_metrics, RESULTS
from sklearn.metrics import classification_report

print("=" * 50)
print("S1: RULE-ONLY")
print("=" * 50)

# ── Load data ──────────────────────────────────────────────────
print("\nLoading test set...")
test, X_test, y_test, FEATURES = load_test()

# ── Apply rules ────────────────────────────────────────────────
print("\nApplying rules...")
rule_decisions = apply_rules(test)

# Rule counts
n_reject  = (rule_decisions == 1).sum()
n_accept  = (rule_decisions == -1).sum()
n_neutral = (rule_decisions == 0).sum()
print(f"  Rule REJECT  : {n_reject:,} ({n_reject/len(test)*100:.1f}%)")
print(f"  Rule ACCEPT  : {n_accept:,} ({n_accept/len(test)*100:.1f}%)")
print(f"  Rule NEUTRAL : {n_neutral:,} ({n_neutral/len(test)*100:.1f}%)")

# ── S1 prediction: REJECT = fraud ─────────────────────────────
s1_preds = (rule_decisions == 1).astype(int)

# ── Metrics ────────────────────────────────────────────────────
print("\nResults:")
metrics = get_metrics(y_test, s1_preds, name="S1_Rule_Only")
print_metrics(metrics)

print("\nClassification Report:")
print(classification_report(y_test, s1_preds,
                             target_names=["Legit", "Fraud"],
                             zero_division=0))

# ── Analysis: fraud bị bỏ sót do rule ────────────────────────
fraud_mask   = y_test == 1
missed_fraud = fraud_mask & (s1_preds == 0)
caught_fraud = fraud_mask & (s1_preds == 1)

print(f"Fraud Analysis:")
print(f"  Total fraud in test : {fraud_mask.sum():,}")
print(f"  Caught by rules     : {caught_fraud.sum():,} ({caught_fraud.sum()/fraud_mask.sum()*100:.1f}%)")
print(f"  Missed (FN)         : {missed_fraud.sum():,} ({missed_fraud.sum()/fraud_mask.sum()*100:.1f}%)")
print(f"\n  → Rules chỉ bắt được fraud qua isFlaggedFraud=1 và amount>10M")
print(f"  → Phần lớn fraud bị bỏ sót vì không trigger rule nào")

# ── Save ───────────────────────────────────────────────────────
pd.DataFrame([metrics]).to_csv(f"{RESULTS}/s1_rule_only.csv", index=False)
print(f"\nSaved: results/s1_rule_only.csv")
print("Done.")