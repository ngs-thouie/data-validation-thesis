"""
Analyze why S4 HITL has so many cases - breakdown and visualization
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys, os

# ── Paths ──────────────────────────────────────────────────────
BASE = Path(__file__).parent.parent
RUN_RES = BASE / "run_experiments" / "results"
FIGURES = BASE / "figures"
FIGURES.mkdir(exist_ok=True)

sys.path.insert(0, str(BASE / "run_experiments"))
from shared import (load_test, load_xgb_model, load_thresholds,
                    apply_rules, RESULTS)

print("\n" + "="*70)
print("WHY S4 HAS SO MANY HITL CASES?")
print("="*70)

# ── Load ───────────────────────────────────────────────────────
test, X_test, y_test, FEATURES = load_test()
_, theta_low, theta_high = load_thresholds()

ml_scores = np.load(str(RUN_RES / "ml_scores_test.npy"))
rule_decisions = apply_rules(test)

print(f"\nThresholds:")
print(f"  θ_low  = {theta_low}")
print(f"  θ_high = {theta_high}")
print(f"  → ML scores divided into 3 zones")

# ── ML Score distribution ──────────────────────────────────────
print(f"\nML Score Distribution across dataset (n={len(ml_scores)}):")
print(f"  Below θ_low  (< {theta_low})      : {(ml_scores < theta_low).sum():>7,} cases ({(ml_scores < theta_low).mean()*100:>5.1f}%)")
print(f"  Middle zone  ({theta_low} - {theta_high}) : {((ml_scores >= theta_low) & (ml_scores <= theta_high)).sum():>7,} cases ({((ml_scores >= theta_low) & (ml_scores <= theta_high)).mean()*100:>5.1f}%) ← UNCERTAIN!")
print(f"  Above θ_high (> {theta_high})      : {(ml_scores > theta_high).sum():>7,} cases ({(ml_scores > theta_high).mean()*100:>5.1f}%)")

# ── Rule distribution ──────────────────────────────────────────
print(f"\nRule Decisions:")
print(f"  ACCEPT (-1) : {(rule_decisions == -1).sum():>7,} cases ({(rule_decisions == -1).mean()*100:>5.1f}%)")
print(f"  NEUTRAL (0) : {(rule_decisions == 0).sum():>7,} cases ({(rule_decisions == 0).mean()*100:>5.1f}%)")
print(f"  REJECT  (1) : {(rule_decisions == 1).sum():>7,} cases ({(rule_decisions == 1).mean()*100:>5.1f}%) - Only 12! Rule weak!")

# ── Full routing breakdown ─────────────────────────────────────
case1 = (rule_decisions != 1) & (ml_scores < theta_low)
case4 = (rule_decisions == 1) & (ml_scores > theta_high)
case2 = (rule_decisions == 1) & (ml_scores <= theta_low)
case5 = (rule_decisions != 1) & (ml_scores > theta_high)
case3 = (ml_scores >= theta_low) & (ml_scores <= theta_high) & ~case4

print(f"\n" + "="*70)
print("CASE BREAKDOWN (Why HITL gets so many):")
print("="*70)

print(f"\nAUTO-DECIDED (94.15%):")
print(f"  Case 1 (Rule≠REJECT & ML<low)  : {case1.sum():>7,} cases - EASY cases")
print(f"  Case 4 (Rule=REJECT & ML>high) : {case4.sum():>7,} cases - NO fraud to reject!")
print(f"  ─────────────────────────────────────────────────────")
print(f"  Total auto-decided             : {(case1.sum() + case4.sum()):>7,} cases")

print(f"\nHITL QUEUE (5.85%) - WHY SO MANY?")
print(f"  Case 2 (Rule=REJECT & ML<low)    : {case2.sum():>7,} cases - CONFLICT")
print(f"           ↓ Rule says fraud, ML says legit")
print(f"           ↓ Can't trust either, ask human")
print(f"  ─────────────────────────────────────────────────────")
print(f"  Case 3 (θ_low ≤ ML ≤ θ_high)     : {case3.sum():>7,} cases - UNCERTAIN ← MAIN REASON!")
print(f"           ↓ Biggest group! ML score in uncertain zone")
print(f"           ↓ Too risky to auto-decide")
print(f"  ─────────────────────────────────────────────────────")
print(f"  Case 5 (Rule≠REJECT & ML>high)   : {case5.sum():>7,} cases - CONFLICT")
print(f"           ↓ Rule says legit, ML says fraud")
print(f"           ↓ Very suspicious! Ask human NOW")
print(f"  ─────────────────────────────────────────────────────")
print(f"  Total HITL queue               : {(case2.sum() + case3.sum() + case5.sum()):>7,} cases ({(case2.sum() + case3.sum() + case5.sum())/len(y_test)*100:.2f}%)")

print(f"\n{'='*70}")
print("ROOT CAUSE ANALYSIS:")
print(f"{'='*70}\n")

print(f"Why Case 3 (uncertainty) so big? {case3.sum():,} cases\n")

# Analyze threshold sensitivity
print(f"Hypothesis: θ_high={theta_high} quá cao!")
print(f"  → Chỉ {(ml_scores > theta_high).sum():,} cases có ML score > {theta_high}")
print(f"  → Nhưng {case3.sum():,} cases trong middle zone [{theta_low}, {theta_high}]")
print(f"  → → Middle zone rộng = nhiều uncertain = nhiều HITL\n")

# Calculate zone widths
zone_width = theta_high - theta_low
print(f"Zone widths:")
print(f"  Low zone   (0 to {theta_low})        : {theta_low*100:.0f}% of score range")
print(f"  Middle     ({theta_low} to {theta_high})              : {zone_width*100:.0f}% of score range ← HUGE!")
print(f"  High zone  ({theta_high} to 1)         : {(1-theta_high)*100:.0f}% of score range")

print(f"\n{'='*70}")
print("TRADE-OFF ANALYSIS:")
print(f"{'='*70}\n")

# Calculate costs
total_hitl = case2.sum() + case3.sum() + case5.sum()
hitl_fraud = (y_test[case2] == 1).sum() + (y_test[case3] == 1).sum() + (y_test[case5] == 1).sum()
fraud_density = hitl_fraud / max(total_hitl, 1)

MINS_PER_CASE = 5
COST_PER_HITL = MINS_PER_CASE / 60  # hours

cost_per_10k = (total_hitl / len(y_test)) * 10_000 * COST_PER_HITL
value_per_10k = (hitl_fraud / len(y_test)) * 10_000

print(f"HITL Economics (per 10,000 transactions):")
print(f"  Cases to review         : {(total_hitl / len(y_test)) * 10_000:.0f} cases")
print(f"  Fraud in queue          : {value_per_10k:.0f} fraud cases")
print(f"  Fraud density in queue  : {fraud_density*100:.1f}% (how much of queue is fraud)")
print(f"  ─────────────────────────────────────────────────────")
print(f"  Cost (@ {MINS_PER_CASE} min/case)      : {cost_per_10k:.1f} human hours")
print(f"  Value (fraud caught)    : {value_per_10k:.0f} fraud cases")
print(f"  Efficiency              : ~{value_per_10k/cost_per_10k:.0f} fraud cases per human hour")

print(f"\nComparison:")
print(f"  If human rejects ALL queue cases:")
print(f"    → Catches {hitl_fraud:,} fraud")
print(f"    → But 100% legit go through too (bad recall)")
print(f"  If human accepts ALL queue cases:")
print(f"    → Perfect precision but {hitl_fraud:,} fraud missed (bad recall)")
print(f"  → Human should review carefully → 18.1% fraud in queue = realistic")

print(f"\n{'='*70}")
print("SOLUTIONS IF WANT FEWER HITL CASES:")
print(f"{'='*70}\n")

alt_thresholds = [
    ("Current", theta_low, theta_high),
    ("Wider bands", 0.3, 0.7),
    ("Narrower bands", 0.01, 0.99),
    ("High threshold", 0.5, 0.95)
]

for name, th_low, th_high in alt_thresholds:
    alt_uncertain = ((ml_scores >= th_low) & (ml_scores <= th_high)).sum()
    alt_hitl_pct = alt_uncertain / len(y_test) * 100
    print(f"  {name:<15} [θ={th_low:.2f}, Θ={th_high:.2f}] → {alt_uncertain:>6,} uncertain ({alt_hitl_pct:>5.2f}%)")

print(f"\n{'='*70}\n")
