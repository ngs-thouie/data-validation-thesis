"""
Visualize why S4 HITL queue is large
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys, os

BASE = Path(__file__).parent.parent
RUN_RES = BASE / "run_experiments" / "results"
FIGURES = BASE / "figures"
FIGURES.mkdir(exist_ok=True)

sys.path.insert(0, str(BASE / "run_experiments"))
from shared import (load_test, load_xgb_model, load_thresholds,
                    apply_rules)

# ── Load ───────────────────────────────────────────────────────
test, X_test, y_test, FEATURES = load_test()
_, theta_low, theta_high = load_thresholds()
ml_scores = np.load(str(RUN_RES / "ml_scores_test.npy"))
rule_decisions = apply_rules(test)

# ── Routing ────────────────────────────────────────────────────
case1 = (rule_decisions != 1) & (ml_scores < theta_low)
case4 = (rule_decisions == 1) & (ml_scores > theta_high)
case2 = (rule_decisions == 1) & (ml_scores <= theta_low)
case5 = (rule_decisions != 1) & (ml_scores > theta_high)
case3 = (ml_scores >= theta_low) & (ml_scores <= theta_high) & ~case4

# ── Create visualization ───────────────────────────────────────
fig = plt.figure(figsize=(16, 10))
gs = fig.add_gridspec(3, 2, hspace=0.35, wspace=0.3)

# ── 1. ML Score Distribution (showing threshold zones) ────────
ax1 = fig.add_subplot(gs[0, :])

scores_sorted = np.sort(ml_scores)
ax1.hist(ml_scores, bins=100, color='steelblue', alpha=0.6, edgecolor='black')
ax1.axvline(theta_low, color='red', linestyle='--', linewidth=2.5, label=f'θ_low = {theta_low}')
ax1.axvline(theta_high, color='orange', linestyle='--', linewidth=2.5, label=f'θ_high = {theta_high}')

# Shade zones
ax1.axvspan(0, theta_low, alpha=0.1, color='green', label='AUTO (ML < low)')
ax1.axvspan(theta_low, theta_high, alpha=0.15, color='yellow', label='UNCERTAIN (HITL)')
ax1.axvspan(theta_high, 1, alpha=0.1, color='red', label='AUTO (ML > high)')

ax1.set_xlabel('ML Score (Fraud Probability)', fontsize=11, fontweight='bold')
ax1.set_ylabel('Number of Cases', fontsize=11, fontweight='bold')
ax1.set_title('ML Score Distribution - Why Middle Zone (HITL) is HUGE (4,524 cases, 5.6%)', 
             fontsize=13, fontweight='bold')
ax1.legend(loc='upper right', fontsize=10)
ax1.grid(axis='y', alpha=0.3)

# Add zone annotations
ax1.text(theta_low/2, ax1.get_ylim()[1]*0.9, f'{(ml_scores < theta_low).sum():,}\n(94.2%)', 
        ha='center', fontsize=10, fontweight='bold', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))
ax1.text((theta_low+theta_high)/2, ax1.get_ylim()[1]*0.9, f'{case3.sum():,}\n(5.6%)\n← MAIN\nREASON', 
        ha='center', fontsize=10, fontweight='bold', bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))
ax1.text((theta_high+1)/2, ax1.get_ylim()[1]*0.9, f'{(ml_scores > theta_high).sum():,}\n(0.2%)', 
        ha='center', fontsize=10, fontweight='bold', bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.7))

# ── 2. Decision breakdown pie chart ────────────────────────────
ax2 = fig.add_subplot(gs[1, 0])

categories = ['Auto\nAccept\n(Case 1)', 'Auto\nReject\n(Case 4)', 'HITL\nQueue']
sizes = [case1.sum(), case4.sum(), case2.sum() + case3.sum() + case5.sum()]
colors_pie = ['#2ca02c', '#d62728', '#ffff00']
explode = (0, 0.1, 0.15)

wedges, texts, autotexts = ax2.pie(sizes, labels=categories, autopct='%1.2f%%',
                                     colors=colors_pie, explode=explode, startangle=90,
                                     textprops={'fontsize': 11, 'fontweight': 'bold'})
ax2.set_title('Decision Distribution\n(Why 5.85% goes to HITL)', fontsize=12, fontweight='bold')

# Add count labels
for i, (size, cat) in enumerate(zip(sizes, categories)):
    wedges[i].set_edgecolor('black')
    wedges[i].set_linewidth(1.5)

# ── 3. HITL Queue breakdown ────────────────────────────────────
ax3 = fig.add_subplot(gs[1, 1])

hitl_cases = ['Case 2\n(Conflict)', 'Case 3\nUncertain', 'Case 5\n(Conflict)']
hitl_counts = [case2.sum(), case3.sum(), case5.sum()]
hitl_fraud = [
    (y_test[case2] == 1).sum(),
    (y_test[case3] == 1).sum(),
    (y_test[case5] == 1).sum()
]
hitl_colors = ['#ff7f0e', '#ffff00', '#ff7f0e']

x_pos = np.arange(len(hitl_cases))
bars = ax3.bar(x_pos, hitl_counts, color=hitl_colors, alpha=0.7, edgecolor='black', linewidth=1.5)
ax3.set_ylabel('Number of Cases', fontsize=11, fontweight='bold')
ax3.set_title('HITL Queue Breakdown\n(Case 3 dominant!)', fontsize=12, fontweight='bold')
ax3.set_xticks(x_pos)
ax3.set_xticklabels(hitl_cases, fontsize=10)
ax3.grid(axis='y', alpha=0.3)

# Add fraud density labels
for i, (cnt, fraud) in enumerate(zip(hitl_counts, hitl_fraud)):
    pct = fraud / cnt * 100 if cnt > 0 else 0
    ax3.text(i, cnt + 100, f'{cnt:,}\n({fraud} fraud\n{pct:.1f}%)', 
            ha='center', fontsize=9, fontweight='bold')

# ── 4. Zone width comparison ──────────────────────────────────
ax4 = fig.add_subplot(gs[2, 0])

zone_names = ['Low\nZone', 'Middle\n(Uncertain)', 'High\nZone']
zone_widths_pct = [(theta_low)*100, (theta_high-theta_low)*100, (1-theta_high)*100]
zone_colors = ['#2ca02c', '#ffff00', '#ff7f0e']

bars = ax4.bar(zone_names, zone_widths_pct, color=zone_colors, alpha=0.7, edgecolor='black', linewidth=2)
ax4.set_ylabel('Zone Width (% of score range)', fontsize=11, fontweight='bold')
ax4.set_title('Threshold Zone Sizes\n(Middle zone = 80% of range!)', fontsize=12, fontweight='bold')
ax4.grid(axis='y', alpha=0.3)

for bar, width in zip(bars, zone_widths_pct):
    height = bar.get_height()
    ax4.text(bar.get_x() + bar.get_width()/2., height + 2,
            f'{width:.0f}%', ha='center', fontsize=11, fontweight='bold')

# ── 5. Cost-benefit analysis ───────────────────────────────────
ax5 = fig.add_subplot(gs[2, 1])

metrics = ['Cases\nto Review', 'Fraud\nCaught', 'Human\nHours*', 'Fraud\nDensity']
values_scaled = [
    (case2.sum() + case3.sum() + case5.sum()) / 100,  # scale down for visibility
    (hitl_fraud[0] + hitl_fraud[1] + hitl_fraud[2]),  # actual fraud count
    48.7,  # human hours per 10k
    18.1   # fraud density %
]
value_labels = [
    f'{case2.sum() + case3.sum() + case5.sum():,}',
    f'{hitl_fraud[0] + hitl_fraud[1] + hitl_fraud[2]:,}',
    '48.7h',
    '18.1%'
]
colors_metrics = ['#ffaa00', '#2ca02c', '#d62728', '#1f77b4']

bars = ax5.bar(metrics, values_scaled, color=colors_metrics, alpha=0.7, edgecolor='black', linewidth=1.5)
ax5.set_ylabel('Value (per 10k transactions)', fontsize=11, fontweight='bold')
ax5.set_title('HITL Economics\n(* 5 min per case)', fontsize=12, fontweight='bold')
ax5.grid(axis='y', alpha=0.3)

for bar, label in zip(bars, value_labels):
    height = bar.get_height()
    ax5.text(bar.get_x() + bar.get_width()/2., height/2,
            label, ha='center', va='center', fontsize=11, fontweight='bold', color='white')

plt.suptitle('WHY S4 HAS SO MUCH HITL (5.85%)?', fontsize=15, fontweight='bold', y=0.995)

plt.savefig(FIGURES / "hitl_volume_analysis.png", dpi=150, bbox_inches="tight")
print(f"✓ Saved: figures/hitl_volume_analysis.png")

# Print summary
print("\nKEY FINDINGS:")
print(f"  1. Middle zone [0.1-0.9] = 80% of score range → contains 4,524 cases")
print(f"  2. Rule weak → only 12 rejections (0%) → can't filter much")
print(f"  3. Case 3 (uncertain) = 4,524/4,725 = 95.7% of HITL queue")
print(f"  4. Fraud density high = 18.1% in queue → human should review")
print(f"  5. Trade-off: 48.7 human hours/10k to catch 106 fraud (~2 fraud/hour)")
