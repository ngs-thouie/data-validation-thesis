"""
Layer-by-Layer Fraud Detection in Hybrid HITL System
Shows how much fraud is caught at each stage
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────
BASE = Path(__file__).parent.parent
RUN_RES = BASE / "run_experiments" / "results"
FIGURES = BASE / "figures"
FIGURES.mkdir(exist_ok=True)

# ── Load data ──────────────────────────────────────────────────
queue_detail = pd.read_csv(RUN_RES / "s4_hitl_queue_detail.csv")
s4_result = pd.read_csv(RUN_RES / "s4_hybrid_hitl.csv").iloc[0]

print("\n" + "="*70)
print("LAYER-BY-LAYER FRAUD DETECTION ANALYSIS")
print("="*70)

# ── Analyze HITL queue detail ──────────────────────────────────
# Routing cases from the queue
case_groups = queue_detail.groupby('routing_case')

print("\nDetailed breakdown by routing case:")
print("-" * 70)

case_fraud_counts = {}
case_descriptions = {
    'Case1_auto_accept': 'Auto ACCEPT (Rule accept, ML low)',
    'Case2_conflict_rule_reject': 'HITL: Rule reject but ML uncertain',
    'Case3_uncertain': 'HITL: Score uncertain (middle range)',
    'Case4_auto_reject': 'Auto REJECT (Rule reject, ML high)',
    'Case5_conflict_ml_reject': 'HITL: Rule accept but ML suspicious'
}

for case_name, group in case_groups:
    total = len(group)
    fraud_count = group['is_fraud'].sum()
    fraud_pct = (fraud_count / total * 100) if total > 0 else 0
    case_fraud_counts[case_name] = fraud_count
    desc = case_descriptions.get(case_name, case_name)
    print(f"  {case_name:<25} | Total: {total:>6} | Fraud: {fraud_count:>4} ({fraud_pct:>5.1f}%)")

print("-" * 70)

# ── Build layer-by-layer breakdown ──────────────────────────────
# Key numbers
total_fraud = int(s4_result['tp']) + int(s4_result['fn'])
total_caught = int(s4_result['tp'])
total_missed = int(s4_result['fn'])

# Rule layer (Cases that go to auto decisions based on rule)
# Rule-based rejection (Case 4): Auto REJECT fraud
rule_caught = case_fraud_counts.get('Case4_auto_reject', 0)

# ML layer (Cases auto-decided after rule, based on ML score)
# Case 1 (Auto ACCEPT): these go through - fraud in case 1 are MISSED
# For calc: frauds in Case1 go undetected here
case1_fraud = case_fraud_counts.get('Case1_auto_accept', 0)

# HITL layer success (how many fraud in queue assuming human catches all fraud in queue)
hitl_queue_fraud = (
    case_fraud_counts.get('Case2_conflict_rule_reject', 0) +
    case_fraud_counts.get('Case3_uncertain', 0) +
    case_fraud_counts.get('Case5_conflict_ml_reject', 0)
)

print(f"\n{'='*70}")
print("LAYER-BY-LAYER CUMULATIVE FRAUD DETECTION")
print(f"{'='*70}\n")

# Calculate layers more precisely
print("Approach: Tracing fraud through the system flow:")
print()

# Find frauds in each stage
frauds_case1 = queue_detail[queue_detail['routing_case'] == 'Case1_auto_accept']['is_fraud'].sum()
frauds_case2 = queue_detail[queue_detail['routing_case'] == 'Case2_conflict_rule_reject']['is_fraud'].sum()
frauds_case3 = queue_detail[queue_detail['routing_case'] == 'Case3_uncertain']['is_fraud'].sum()
frauds_case4 = queue_detail[queue_detail['routing_case'] == 'Case4_auto_reject']['is_fraud'].sum()
frauds_case5 = queue_detail[queue_detail['routing_case'] == 'Case5_conflict_ml_reject']['is_fraud'].sum()

print(f"  Stage 1 - Rule Layer:")
print(f"    Rule catches fraud → Case4 auto reject    : {frauds_case4:>4} fraud caught")
print(f"                         Case5 conflict (HITL): {frauds_case5:>4} fraud to queue")
print()

print(f"  Stage 2 - ML Auto-decision:")
print(f"    Case 1 auto accept (fraud slipped)        : {frauds_case1:>4} fraud NOT caught")
print(f"    Case 4 auto reject (from rule)            : {frauds_case4:>4} fraud caught")
print()

print(f"  Stage 3 - HITL Queue (Human Review):")
print(f"    Case 2 (conflict rule reject)             : {frauds_case2:>4} fraud")
print(f"    Case 3 (uncertain cases)                  : {frauds_case3:>4} fraud")
print(f"    Case 5 (conflict ML suspicious)           : {frauds_case5:>4} fraud")
print(f"    → Total in HITL queue                     : {frauds_case2 + frauds_case3 + frauds_case5:>4} fraud")
print()

# Assuming human catches all fraud in queue (optimistic scenario)
layer1_caught = frauds_case4  # Rule catches
layer2_caught = 0  # No additional from ML auto
layer3_caught = frauds_case2 + frauds_case3 + frauds_case5  # Human catches all in queue
layer_missed = frauds_case1  # Frauds in Case 1 (auto accepted)

cumulative = [
    0,  # Start
    layer1_caught,
    layer1_caught + layer2_caught,
    layer1_caught + layer2_caught + layer3_caught
]

print(f"{'='*70}")
print("CUMULATIVE FRAUD CAUGHT BY EACH LAYER:")
print(f"{'='*70}\n")
print(f"  Start (incoming fraud)                      : {total_fraud:>4}")
print(f"  After Rule Layer                            : +{layer1_caught:>4} → {cumulative[1]:>4} cumulative")
print(f"  After ML Auto-Reject                        : +{layer2_caught:>4} → {cumulative[2]:>4} cumulative")
print(f"  After HITL (human review queue)             : +{layer3_caught:>4} → {cumulative[3]:>4} cumulative")
print(f"  ─────────────────────────────────────────────────────────────")
print(f"  Missed (Case 1 auto-accepted fraud)         : {layer_missed:>4}")
print()

print(f"{'='*70}\n")

# ── Create visualization ───────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# ── Chart 1: Stacked bar showing cumulative caught ──────────────
ax = axes[0]

stages = ['Start\n(Total Fraud)', 'After\nRule Layer', 'After\nML Auto', 'After\nHITL Review']
caught_values = [0, layer1_caught, layer2_caught, layer3_caught]
caught_cumulative = np.cumsum([0] + caught_values)

colors_layers = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

# Create bars for incremental catch
for i, (stage, caught) in enumerate(zip(stages, caught_values)):
    if i == 0:
        # Starting point
        ax.bar(i, total_fraud, color='lightgray', alpha=0.5, edgecolor='black', linewidth=2, label='Total Fraud')
        ax.text(i, total_fraud/2, f'{total_fraud}', ha='center', va='center', fontsize=12, fontweight='bold')
    else:
        # Show cumulative
        ax.bar(i, caught_cumulative[i], color=colors_layers[i], alpha=0.7, edgecolor='black', linewidth=1.5)
        ax.bar(i, total_fraud - caught_cumulative[i], bottom=caught_cumulative[i], 
               color='lightcoral', alpha=0.3, edgecolor='black', linewidth=1.5, hatch='//')
        ax.text(i, caught_cumulative[i]/2, f'+{caught}', ha='center', fontsize=11, fontweight='bold', color='white')
        ax.text(i, caught_cumulative[i] + (total_fraud - caught_cumulative[i])/2, 
               f'Missed: {total_fraud - caught_cumulative[i]}', ha='center', fontsize=10, style='italic')

ax.set_ylabel('Fraud Cases', fontsize=12, fontweight='bold')
ax.set_title('Cumulative Fraud Detection Through Each Layer', fontsize=13, fontweight='bold')
ax.set_xticks(range(len(stages)))
ax.set_xticklabels(stages, fontsize=11)
ax.set_ylim(0, total_fraud * 1.1)
ax.grid(axis='y', alpha=0.3, linestyle='--')

# ── Chart 2: Routing case breakdown (pie or bar) ────────────────
ax = axes[1]

case_names_short = ['Case 1\nAuto Accept', 'Case 2\nConflict RJ', 'Case 3\nUncertain', 'Case 4\nAuto Reject', 'Case 5\nConflict ML']
case_names_full = ['Case1_auto_accept', 'Case2_conflict_rule_reject', 'Case3_uncertain', 'Case4_auto_reject', 'Case5_conflict_ml_reject']
case_fraud_vals = [frauds_case1, frauds_case2, frauds_case3, frauds_case4, frauds_case5]
case_colors = ['#d62728', '#ff7f0e', '#ff7f0e', '#2ca02c', '#ff7f0e']

bars = ax.barh(case_names_short, case_fraud_vals, color=case_colors, alpha=0.7, edgecolor='black', linewidth=1.5)
ax.set_xlabel('Fraud in Each Case', fontsize=12, fontweight='bold')
ax.set_title('Fraud Distribution by Routing Case', fontsize=13, fontweight='bold')
ax.grid(axis='x', alpha=0.3, linestyle='--')

# Add value labels
for i, (bar, val) in enumerate(zip(bars, case_fraud_vals)):
    ax.text(val + 5, i, f'{val} ({val/total_fraud*100:.1f}%)', va='center', fontsize=10, fontweight='bold')

# Add legend for case colors
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#2ca02c', alpha=0.7, edgecolor='black', label='Auto REJECT (caught)'),
    Patch(facecolor='#ff7f0e', alpha=0.7, edgecolor='black', label='HITL Queue'),
    Patch(facecolor='#d62728', alpha=0.7, edgecolor='black', label='Auto ACCEPT (missed)')
]
ax.legend(handles=legend_elements, loc='lower right', fontsize=9)

plt.tight_layout()
plt.savefig(FIGURES / "fraud_layer_detection.png", dpi=150, bbox_inches="tight")
print(f"✓ Saved: figures/fraud_layer_detection.png\n")
