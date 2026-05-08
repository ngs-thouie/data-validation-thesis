"""
s4_hybrid_hitl.py — System 4: Hybrid + HITL (proposed architecture)
Rule (Hard + Soft) + ML + Human-in-the-Loop queue.

Architecture:
  Phase 1 (Hard Rules - Fail-Fast):
    HR1: amount <= 0         → IMMEDIATE REJECT (skip ML/Router)
    HR2: isFlaggedFraud == 1 → IMMEDIATE REJECT (skip ML/Router)

  Phase 2 (Soft Rules + ML + Router):
    Soft rules produce signals (-1/0/+1) forwarded to Decision Router.
    Router combines soft rule decision with ML score using dual thresholds.

  Routing Cases (for non-hard-rejected records):
    Case 1: SoftRule!=REJECT AND score < theta_low   → Auto ACCEPT
    Case 2: SoftRule=REJECT  AND score < theta_low   → HITL (conflict)
    Case 3: theta_low <= score <= theta_high          → HITL (uncertain)
    Case 4: SoftRule=REJECT  AND score > theta_high   → Auto REJECT
    Case 5: SoftRule!=REJECT AND score > theta_high   → HITL (conflict)

Run:  python s4_hybrid_hitl.py
      (run s2_ml_only.py first to generate ml_scores_test.npy)
Output: results/s4_hybrid_hitl.csv
        results/s4_hitl_queue_detail.csv
        results/s4_hitl_sensitivity.csv
"""

import pandas as pd
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from shared import (load_test, load_xgb_model, load_thresholds,
                    apply_hard_rules, apply_soft_rules,
                    get_metrics, print_metrics, RESULTS)
from sklearn.metrics import classification_report, f1_score

print("=" * 60)
print("S4: HYBRID + HITL (Hard/Soft Rule Architecture)")
print("=" * 60)

# ── Load ───────────────────────────────────────────────────────
print("\nLoading test set...")
test, X_test, y_test, FEATURES = load_test()
_, theta_low, theta_high = load_thresholds()

scores_path = f"{RESULTS}/ml_scores_test.npy"
if os.path.exists(scores_path):
    ml_scores = np.load(scores_path)
    print(f"  ML scores loaded from cache.")
else:
    print(f"  Predicting ML scores...")
    xgb_model = load_xgb_model()
    ml_scores = xgb_model.predict_proba(X_test)[:, 1]

print(f"  theta_low={theta_low}  theta_high={theta_high}")

# ══════════════════════════════════════════════════════════════
# PHASE 1: Hard Rules (Fail-Fast)
# ══════════════════════════════════════════════════════════════
print("\n--- Phase 1: Hard Rules (Fail-Fast) ---")
hard_reject = apply_hard_rules(test)
n_hard = hard_reject.sum()
hard_fraud = y_test[hard_reject].sum()
print(f"  Hard-rejected: {n_hard:,} records ({n_hard/len(test)*100:.3f}%)")
print(f"    of which fraud: {hard_fraud:,}")
print(f"    of which legit: {n_hard - hard_fraud:,}")
print(f"  -> These records SKIP ML and Router entirely.")

# ══════════════════════════════════════════════════════════════
# PHASE 2: Soft Rules + ML + Router (remaining records)
# ══════════════════════════════════════════════════════════════
print("\n--- Phase 2: Soft Rules + ML + Router ---")
remaining = ~hard_reject
n_remaining = remaining.sum()
print(f"  Remaining records: {n_remaining:,} ({n_remaining/len(test)*100:.3f}%)")

soft_decisions = apply_soft_rules(test)
# Only soft decisions for remaining records matter
soft_remaining = soft_decisions[remaining]
ml_remaining   = ml_scores[remaining]
y_remaining    = y_test[remaining]

n_soft_reject  = (soft_remaining == 1).sum()
n_soft_accept  = (soft_remaining == -1).sum()
n_neutral      = (soft_remaining == 0).sum()
print(f"  Soft REJECT signal : {n_soft_reject:,}")
print(f"  Soft ACCEPT signal : {n_soft_accept:,}")
print(f"  Neutral            : {n_neutral:,}")

# ── Routing (on remaining records) ─────────────────────────────
print("\nRouting remaining transactions...")

case1_r = (soft_remaining != 1) & (ml_remaining < theta_low)     # Auto ACCEPT
case4_r = (soft_remaining == 1) & (ml_remaining > theta_high)    # Auto REJECT
case2_r = (soft_remaining == 1) & (ml_remaining <= theta_low)    # HITL: conflict
case5_r = (soft_remaining != 1) & (ml_remaining > theta_high)    # HITL: conflict
case3_r = (ml_remaining >= theta_low) & (ml_remaining <= theta_high) & ~case4_r  # HITL: uncertain

auto_decided_r = case1_r | case4_r
hitl_queue_r   = ~auto_decided_r

# ── Build full-length arrays ───────────────────────────────────
# Map back to original indices
final_preds = np.zeros(len(y_test), dtype=int)

# Phase 1: Hard rejects
final_preds[hard_reject] = 1

# Phase 2: Auto decisions
remaining_idx = np.where(remaining)[0]
final_preds[remaining_idx[case4_r]] = 1   # Auto REJECT
final_preds[remaining_idx[case1_r]] = 0   # Auto ACCEPT

# Full-length boolean masks for reporting
case1_full = np.zeros(len(y_test), dtype=bool)
case2_full = np.zeros(len(y_test), dtype=bool)
case3_full = np.zeros(len(y_test), dtype=bool)
case4_full = np.zeros(len(y_test), dtype=bool)
case5_full = np.zeros(len(y_test), dtype=bool)
hitl_full  = np.zeros(len(y_test), dtype=bool)

case1_full[remaining_idx[case1_r]] = True
case2_full[remaining_idx[case2_r]] = True
case3_full[remaining_idx[case3_r]] = True
case4_full[remaining_idx[case4_r]] = True
case5_full[remaining_idx[case5_r]] = True
hitl_full[remaining_idx[hitl_queue_r]] = True

auto_decided_full = hard_reject | case1_full | case4_full

# ── Print routing breakdown ────────────────────────────────────
print(f"\n  Routing breakdown (full dataset):")
print(f"  Hard REJECT (Fail-Fast)    : {hard_reject.sum():>8,} ({hard_reject.mean()*100:.3f}%)")
print(f"  Case 1 - Auto ACCEPT       : {case1_full.sum():>8,} ({case1_full.mean()*100:.2f}%)")
print(f"  Case 4 - Auto REJECT       : {case4_full.sum():>8,} ({case4_full.mean()*100:.2f}%)")
print(f"  -----------------------------------------")
print(f"  Auto-decided total         : {auto_decided_full.sum():>8,} ({auto_decided_full.mean()*100:.2f}%)")
print(f"  -----------------------------------------")
print(f"  Case 2 - HITL conflict(SR) : {case2_full.sum():>8,} ({case2_full.mean()*100:.2f}%)")
print(f"  Case 3 - HITL uncertain    : {case3_full.sum():>8,} ({case3_full.mean()*100:.2f}%)")
print(f"  Case 5 - HITL conflict(ML) : {case5_full.sum():>8,} ({case5_full.mean()*100:.2f}%)")
print(f"  HITL queue total           : {hitl_full.sum():>8,} ({hitl_full.mean()*100:.2f}%)")

# ── HITL queue composition ─────────────────────────────────────
hitl_fraud = y_test[hitl_full].sum()
hitl_legit = (y_test[hitl_full] == 0).sum()
print(f"\n  HITL Queue Composition:")
print(f"    Fraud in queue : {hitl_fraud:,} ({hitl_fraud/max(hitl_full.sum(),1)*100:.2f}%)")
print(f"    Legit in queue : {hitl_legit:,} ({hitl_legit/max(hitl_full.sum(),1)*100:.2f}%)")
print(f"    -> Fraud concentration: {hitl_fraud/max(hitl_full.sum(),1)*100:.1f}% vs baseline {y_test.mean()*100:.2f}%")

# ── Auto-decision accuracy ─────────────────────────────────────
auto_preds_check = final_preds[auto_decided_full]
auto_true_check  = y_test[auto_decided_full]
auto_acc = (auto_preds_check == auto_true_check).mean()
print(f"\n  Auto-decision accuracy : {auto_acc*100:.2f}%")

# ── Final predictions (HITL = perfect human = ground truth) ───
s4_final = final_preds.copy()
s4_final[hitl_full] = y_test[hitl_full]

# ── Metrics ────────────────────────────────────────────────────
print("\nResults (E2E, HITL simulated as perfect):")
metrics = get_metrics(y_test, s4_final, ml_scores, name="S4_Hybrid_HITL")
print_metrics(metrics)

print("\nClassification Report:")
print(classification_report(y_test, s4_final,
                             target_names=["Legit", "Fraud"],
                             zero_division=0))

# ── HITL sensitivity analysis ──────────────────────────────────
rng = np.random.default_rng(42)
print("\nHITL sensitivity (human accuracy):")
print(f"  {'Human acc':>12} {'F1 S4':>8} {'vs S2 delta':>12}")
print(f"  {'-'*36}")

s2_f1 = 0.0
if os.path.exists(f"{RESULTS}/s2_ml_only.csv"):
    s2_f1 = pd.read_csv(f"{RESULTS}/s2_ml_only.csv").iloc[0]["f1"]

sensitivity_rows = []
for human_acc in [0.75, 0.80, 0.85, 0.90, 0.95, 1.00]:
    s4_sim = final_preds.copy()
    gt = y_test[hitl_full].copy()
    noise_mask = rng.random(hitl_full.sum()) > human_acc
    gt[noise_mask] = 1 - gt[noise_mask]
    s4_sim[hitl_full] = gt
    f1 = f1_score(y_test, s4_sim, zero_division=0)
    delta = f1 - s2_f1
    sign = "+" if delta >= 0 else ""
    marker = " <-" if human_acc == 1.00 else ""
    print(f"  {human_acc:>12.0%} {f1:>8.4f} {sign}{delta:>11.4f}{marker}")
    sensitivity_rows.append({
        "human_accuracy": human_acc,
        "s4_f1": round(f1, 4),
        "s2_f1": round(s2_f1, 4),
        "delta": round(delta, 4),
    })

pd.DataFrame(sensitivity_rows).to_csv(
    f"{RESULTS}/s4_hitl_sensitivity.csv", index=False)
print(f"  Saved: results/s4_hitl_sensitivity.csv")

# ── Cost model ────────────────────────────────────────────────
MINS_PER_CASE = 5
scale = 10_000 / len(y_test)
hitl_per_10k  = hitl_full.sum() * scale
human_hrs_10k = hitl_per_10k * MINS_PER_CASE / 60

print(f"\nCost Model (per 10,000 transactions):")
print(f"  Hard-rejected  : {hard_reject.sum() * scale:.0f} (no human cost)")
print(f"  HITL cases     : {hitl_per_10k:.0f}")
print(f"  Human hours    : {human_hrs_10k:.1f} hrs")
print(f"  (@ {MINS_PER_CASE} min/case)")

# ── Save results ───────────────────────────────────────────────
metrics_row = {**metrics,
               "hard_reject_count": int(hard_reject.sum()),
               "hard_reject_pct": round(hard_reject.mean()*100, 3),
               "hitl_rate_pct"  : round(hitl_full.mean()*100, 2),
               "coverage_pct"   : round(auto_decided_full.mean()*100, 2),
               "auto_accuracy"  : round(auto_acc, 4),
               "hitl_per_10k"   : round(hitl_per_10k),
               "human_hrs_10k"  : round(human_hrs_10k, 1),
               "fraud_in_queue_pct": round(hitl_fraud/max(hitl_full.sum(),1)*100, 2)}
pd.DataFrame([metrics_row]).to_csv(f"{RESULTS}/s4_hybrid_hitl.csv", index=False)

# HITL queue detail
hitl_idx = np.where(hitl_full)[0]
routing_cases = []
for i in hitl_idx:
    if case2_full[i]:
        routing_cases.append("Case2_conflict_soft_reject")
    elif case5_full[i]:
        routing_cases.append("Case5_conflict_ml_reject")
    else:
        routing_cases.append("Case3_uncertain")

hitl_detail = pd.DataFrame({
    "ml_score"       : ml_scores[hitl_full],
    "soft_decision"  : soft_decisions[hitl_full],
    "is_fraud"       : y_test[hitl_full],
    "routing_case"   : routing_cases,
})
hitl_detail.to_csv(f"{RESULTS}/s4_hitl_queue_detail.csv", index=False)

print(f"\nSaved: results/s4_hybrid_hitl.csv")
print(f"Saved: results/s4_hitl_queue_detail.csv")
print("Done.")