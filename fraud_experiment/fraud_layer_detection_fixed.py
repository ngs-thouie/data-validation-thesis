"""
Recalculate fraud detection layer-by-layer correctly
Need to reconstruct the full routing logic with all cases (auto + HITL)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys, os

# ── Paths ──────────────────────────────────────────────────────
BASE = Path(__file__).parent.parent
RUN_RES = BASE / "run_experiments" / "results"
DATA = BASE / "data"
FIGURES = BASE / "figures"
FIGURES.mkdir(exist_ok=True)

sys.path.insert(0, str(BASE / "run_experiments"))

from shared import (load_test, load_xgb_model, load_thresholds,
                    apply_rules, RESULTS)

print("\n" + "="*70)
print("RECONSTRUCTING FULL LAYER-BY-LAYER ANALYSIS")
print("="*70)

# ── Load full test set ─────────────────────────────────────────
print("\nLoading data...")
test, X_test, y_test, FEATURES = load_test()
_, theta_low, theta_high = load_thresholds()

print(f"  Thresholds: θ_low={theta_low:.4f}  θ_high={theta_high:.4f}")

# ── Get ML scores ──────────────────────────────────────────────
scores_path = str(RUN_RES / "ml_scores_test.npy")
if os.path.exists(scores_path):
    ml_scores = np.load(scores_path)
    print(f"  ML scores loaded from cache")
else:
    print(f"  ERROR: ml_scores_test.npy not found!")
    sys.exit(1)

# ── Get rule decisions ────────────────────────────────────────
rule_decisions = apply_rules(test)  # 0=accept, 1=reject
print(f"  Rule decisions: {(rule_decisions==1).sum():,} rejections")

# ── FULL ROUTING LOGIC ──────────────────────────────────────────
print("\nApplying routing logic...")

case1 = (rule_decisions != 1) & (ml_scores < theta_low)         # Auto ACCEPT
case4 = (rule_decisions == 1) & (ml_scores > theta_high)        # Auto REJECT  
case2 = (rule_decisions == 1) & (ml_scores <= theta_low)        # HITL conflict
case5 = (rule_decisions != 1) & (ml_scores > theta_high)        # HITL conflict
case3 = (ml_scores >= theta_low) & (ml_scores <= theta_high)    # HITL uncertain

# Verify coverage
total_covered = case1.sum() + case2.sum() + case3.sum() + case4.sum() + case5.sum()
print(f"  Total transactions: {len(y_test):,}")
print(f"  Covered by cases: {total_covered:,}")

# ── Calculate fraud per case ────────────────────────────────────
print("\nFraud distribution by case (FULL DATA):")
print("-" * 70)

fraud_c1 = (y_test[case1] == 1).sum() if case1.sum() > 0 else 0
fraud_c2 = (y_test[case2] == 1).sum() if case2.sum() > 0 else 0
fraud_c3 = (y_test[case3] == 1).sum() if case3.sum() > 0 else 0
fraud_c4 = (y_test[case4] == 1).sum() if case4.sum() > 0 else 0
fraud_c5 = (y_test[case5] == 1).sum() if case5.sum() > 0 else 0

print(f"  Case 1 (Auto ACCEPT)    : {case1.sum():>8,} cases | Fraud: {fraud_c1:>4} ({fraud_c1/max(case1.sum(),1)*100:>5.1f}%)")
print(f"  Case 4 (Auto REJECT)    : {case4.sum():>8,} cases | Fraud: {fraud_c4:>4} ({fraud_c4/max(case4.sum(),1)*100:>5.1f}%)")
print(f"  ───────────────────────────────────────────")
print(f"  AUTO-DECIDED            : {(case1.sum()+case4.sum()):>8,} cases | Fraud: {fraud_c1+fraud_c4:>4}")
print(f"  ───────────────────────────────────────────")
print(f"  Case 2 (HITL conflict)  : {case2.sum():>8,} cases | Fraud: {fraud_c2:>4} ({fraud_c2/max(case2.sum(),1)*100:>5.1f}%)")
print(f"  Case 3 (HITL uncertain) : {case3.sum():>8,} cases | Fraud: {fraud_c3:>4} ({fraud_c3/max(case3.sum(),1)*100:>5.1f}%)")
print(f"  Case 5 (HITL conflict)  : {case5.sum():>8,} cases | Fraud: {fraud_c5:>4} ({fraud_c5/max(case5.sum(),1)*100:>5.1f}%)")
print(f"  HITL QUEUE              : {(case2.sum()+case3.sum()+case5.sum()):>8,} cases | Fraud: {fraud_c2+fraud_c3+fraud_c5:>4}")

total_fraud = fraud_c1 + fraud_c2 + fraud_c3 + fraud_c4 + fraud_c5
print(f"\n  TOTAL FRAUD IN DATASET  : {total_fraud:,}")

print("\n" + "="*70)
print("LAYER-BY-LAYER CUMULATIVE FRAUD DETECTION")
print("="*70 + "\n")

# Layer 1: Rule-based rejection
layer1_fraud_caught = fraud_c4  # Only Case 4 is auto-rejected
layer1_fraud_missed = fraud_c1 + fraud_c2 + fraud_c3 + fraud_c5

print(f"Layer 1 - RULE-BASED:")
print(f"  Auto REJECT (Case 4)    : {fraud_c4:>4} fraud caught")
print(f"  Auto ACCEPT (Case 1)    : {fraud_c1:>4} fraud slipped through")
print(f"  ─────────────────────────────")
print(f"  After Rule Layer        : +{fraud_c4:>4} caught → {layer1_fraud_caught} cumulative\n")

# Layer 2: ML auto-decision (already in Case 4)
print(f"Layer 2 - ML AUTO-REJECT:")
print(f"  (Already counted in Rule, no additional...)")
print(f"  After ML Layer          : +0 caught → {layer1_fraud_caught} cumulative\n")

# Layer 3: HITL queue
hitl_queue_fraud = fraud_c2 + fraud_c3 + fraud_c5
print(f"Layer 3 - HUMAN REVIEW (HITL Queue):")
print(f"  Case 2 (Rule reject conflict) : {fraud_c2:>4} fraud")
print(f"  Case 3 (Uncertain score)      : {fraud_c3:>4} fraud")
print(f"  Case 5 (ML reject conflict)   : {fraud_c5:>4} fraud")
print(f"  ─────────────────────────────")
print(f"  After HITL (assuming perfect) : +{hitl_queue_fraud:>4} caught → {layer1_fraud_caught + hitl_queue_fraud} cumulative\n")

# Missed fraud
missed_fraud = fraud_c1  # Only Case 1 frauds are missed

print(f"MISSED (Auto-accepted fraud)    : {missed_fraud:>4} fraud\n")

# Summary
final_caught = layer1_fraud_caught + hitl_queue_fraud
percent_caught = (final_caught / total_fraud * 100) if total_fraud > 0 else 0
percent_missed = (missed_fraud / total_fraud * 100) if total_fraud > 0 else 0

print(f"{'='*70}")
print(f"SUMMARY:")
print(f"  Total fraud in dataset      : {total_fraud:>4}")
print(f"  Caught by system            : {final_caught:>4} ({percent_caught:>5.1f}%)")
print(f"  Missed by system            : {missed_fraud:>4} ({percent_missed:>5.1f}%)")
print(f"{'='*70}\n")

# ── Create correct visualization ───────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# ── Chart 1: Layer-by-layer breakdown (waterfall-style) ────────
ax = axes[0]

stages = ['Starting\nFraud', 'After\nRule Layer', 'After\nML Auto', 'After\nHITL Review']
caught_increment = [0, fraud_c4, 0, hitl_queue_fraud]
cumulative = np.cumsum(caught_increment)

# Colors
colors = ['#d3d3d3', '#2ca02c', '#2ca02c', '#2ca02c']

bars_list = []
labels_list = []

for i in range(len(stages)):
    if i == 0:
        # Starting point
        bar = ax.bar(i, total_fraud, color='#d3d3d3', alpha=0.6, edgecolor='black', linewidth=2)
        bars_list.append(bar)
        ax.text(i, total_fraud/2, f'{total_fraud}\nTotal', ha='center', va='center', 
               fontsize=11, fontweight='bold')
    else:
        # Caught
        bar = ax.bar(i, cumulative[i], color=colors[i], alpha=0.7, edgecolor='black', linewidth=1.5)
        bars_list.append(bar)
        
        # Remaining
        remaining = total_fraud - cumulative[i]
        ax.bar(i, remaining, bottom=cumulative[i], color='#ff7f7f', alpha=0.4, 
              edgecolor='black', linewidth=1.5, hatch='//')
        
        # Labels
        if caught_increment[i] > 0:
            ax.text(i, cumulative[i]/2, f'+{caught_increment[i]}', ha='center', 
                   fontsize=11, fontweight='bold', color='white')
        
        if remaining > 0:
            ax.text(i, cumulative[i] + remaining/2, f'Missed:\n{remaining}', ha='center', 
                   fontsize=10, style='italic', color='#555')

ax.set_ylabel('Fraud Cases', fontsize=12, fontweight='bold')
ax.set_title('Cumulative Fraud Detection Through System Layers', fontsize=13, fontweight='bold')
ax.set_xticks(range(len(stages)))
ax.set_xticklabels(stages, fontsize=11)
ax.set_ylim(0, total_fraud * 1.15)
ax.grid(axis='y', alpha=0.3, linestyle='--')

# ── Chart 2: Case distribution with fraud breakdown ────────────
ax = axes[1]

case_names = ['Case 1\nAuto Accept', 'Case 2\nConflict RJ', 'Case 3\nUncertain', 
              'Case 4\nAuto Reject', 'Case 5\nConflict ML']
case_totals = [case1.sum(), case2.sum(), case3.sum(), case4.sum(), case5.sum()]
case_frauds = [fraud_c1, fraud_c2, fraud_c3, fraud_c4, fraud_c5]
case_colors = ['#ff6961', '#ffaa00', '#ffaa00', '#2ca02c', '#ffaa00']

x_pos = np.arange(len(case_names))
bars = ax.bar(x_pos, case_frauds, color=case_colors, alpha=0.7, edgecolor='black', linewidth=1.5)

ax.set_ylabel('Fraud Count', fontsize=12, fontweight='bold')
ax.set_title('Fraud Distribution by Routing Case', fontsize=13, fontweight='bold')
ax.set_xticks(x_pos)
ax.set_xticklabels(case_names, fontsize=10)
ax.grid(axis='y', alpha=0.3, linestyle='--')

# Add value labels with percentages
for i, (bar, fraud_cnt, total) in enumerate(zip(bars, case_frauds, case_totals)):
    fraud_pct = (fraud_cnt / total * 100) if total > 0 else 0
    ax.text(bar.get_x() + bar.get_width()/2, fraud_cnt + 5, 
           f'{fraud_cnt}\n({fraud_pct:.1f}%)', ha='center', fontsize=9, fontweight='bold')

# Add legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#2ca02c', alpha=0.7, edgecolor='black', label='AUTO REJECT (caught)'),
    Patch(facecolor='#ffaa00', alpha=0.7, edgecolor='black', label='HITL Queue'),
    Patch(facecolor='#ff6961', alpha=0.7, edgecolor='black', label='AUTO ACCEPT (missed)')
]
ax.legend(handles=legend_elements, loc='upper left', fontsize=10)

plt.tight_layout()
plt.savefig(FIGURES / "fraud_layer_detection.png", dpi=150, bbox_inches="tight")
print(f"✓ Saved: figures/fraud_layer_detection.png\n")
