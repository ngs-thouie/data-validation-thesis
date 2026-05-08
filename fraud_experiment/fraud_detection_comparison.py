"""
Fraud Detection Comparison - Show how much fraud each system catches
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
s1 = pd.read_csv(RUN_RES / "s1_rule_only.csv").iloc[0]
s2 = pd.read_csv(RUN_RES / "s2_ml_only.csv").iloc[0]
s3 = pd.read_csv(RUN_RES / "s3_hybrid_no_hitl.csv").iloc[0]
s4 = pd.read_csv(RUN_RES / "s4_hybrid_hitl.csv").iloc[0]

# ── Calculate fraud metrics ────────────────────────────────────
systems_data = {
    "S1\nRule-only": {
        "tp": int(s1["tp"]),
        "fn": int(s1["fn"]),
        "color": "#888780"
    },
    "S2\nML-only": {
        "tp": int(s2["tp"]),
        "fn": int(s2["fn"]),
        "color": "#378ADD"
    },
    "S3\nHybrid\n(no HITL)": {
        "tp": int(s3["tp"]),
        "fn": int(s3["fn"]),
        "color": "#BA7517"
    },
    "S4\nHybrid\n+HITL": {
        "tp": int(s4["tp"]),
        "fn": int(s4["fn"]),
        "color": "#1D9E75"
    }
}

# ── Calculate percentages ──────────────────────────────────────
total_fraud_samples = max([s["tp"] + s["fn"] for s in systems_data.values()])

print("\n" + "="*60)
print("FRAUD DETECTION COMPARISON")
print("="*60)
print(f"\nTotal fraud cases in dataset: {total_fraud_samples}\n")

names = []
caught_pcts = []
caught_nums = []
missed_nums = []

for name, data in systems_data.items():
    tp = data["tp"]
    fn = data["fn"]
    total = tp + fn
    caught_pct = (tp / total_fraud_samples) * 100
    
    caught_pcts.append(caught_pct)
    caught_nums.append(tp)
    missed_nums.append(fn)
    names.append(name)
    
    print(f"{name.replace(chr(10), ' '):<20} | Caught: {tp:4d} ({caught_pct:5.1f}%) | Missed: {fn:4d}")

print("\n" + "="*60 + "\n")

# ── Create visualization ───────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# ── Chart 1: Percentage of fraud caught (stacked bar) ──────────
colors_list = [systems_data[n]["color"] for n in names]

ax1.bar(names, caught_pcts, color=colors_list, alpha=0.8, edgecolor="black", linewidth=1.5)
ax1.set_ylabel("Fraud Caught (%)", fontsize=12, fontweight="bold")
ax1.set_title("% of Fraud Detected by Each System", fontsize=13, fontweight="bold")
ax1.set_ylim(0, 100)
ax1.grid(axis="y", alpha=0.3, linestyle="--")

# Add percentage labels on bars
for i, (pct, num) in enumerate(zip(caught_pcts, caught_nums)):
    ax1.text(i, pct + 2, f"{pct:.1f}%\n(n={num})", ha="center", fontsize=10, fontweight="bold")

# ── Chart 2: Caught vs Missed (stacked bar) ────────────────────
x = np.arange(len(names))
width = 0.6

bars1 = ax2.bar(x, caught_nums, width, label="Fraud Caught (TP)", 
                color=colors_list, alpha=0.8, edgecolor="black", linewidth=1.5)
bars2 = ax2.bar(x, missed_nums, width, bottom=caught_nums, label="Fraud Missed (FN)",
                color="gray", alpha=0.4, edgecolor="black", linewidth=1.5, hatch="//")

ax2.set_ylabel("Number of Cases", fontsize=12, fontweight="bold")
ax2.set_title("Fraud Cases: Caught vs Missed", fontsize=13, fontweight="bold")
ax2.set_xticks(x)
ax2.set_xticklabels(names)
ax2.legend(loc="upper left", fontsize=10)
ax2.grid(axis="y", alpha=0.3, linestyle="--")

# Add total labels
for i, (caught, missed) in enumerate(zip(caught_nums, missed_nums)):
    total = caught + missed
    ax2.text(i, total + 20, f"n={total}", ha="center", fontsize=9, fontweight="bold")

plt.tight_layout()
plt.savefig(FIGURES / "fraud_detection_comparison.png", dpi=150, bbox_inches="tight")
print(f"✓ Saved: figures/fraud_detection_comparison.png")

# ── Print summary ──────────────────────────────────────────────
print("\nSUMMARY:")
print(f"  Best system: S4 Hybrid+HITL catches {caught_pcts[3]:.1f}% of fraud")
print(f"  vs S1 Rule-only: only {caught_pcts[0]:.1f}%")
print(f"  Improvement: {caught_pcts[3] - caught_pcts[0]:.1f} percentage points")
