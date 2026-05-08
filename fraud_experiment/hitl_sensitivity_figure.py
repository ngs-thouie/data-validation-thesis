"""
Generate HITL Sensitivity figure for thesis.
Shows S4 F1 at different human accuracy levels vs S2 baseline.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────
BASE    = Path(__file__).parent.parent
RUN_RES = BASE / "run_experiments" / "results"
FIGURES = BASE / "figures"
FIGURES.mkdir(exist_ok=True)

# ── Load data ──────────────────────────────────────────────────
df = pd.read_csv(RUN_RES / "s4_hitl_sensitivity.csv")
s2_f1 = df["s2_f1"].iloc[0]

print(f"S2 baseline F1: {s2_f1:.4f}")
print(f"Sensitivity data:\n{df.to_string(index=False)}")

# ── Figure ─────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))

# Bar chart for S4 F1 at each human accuracy
x = np.arange(len(df))
labels = [f"{int(acc*100)}%" for acc in df["human_accuracy"]]

# Color: green if S4 > S2, red if S4 < S2
colors = ["#27ae60" if d > 0 else "#e74c3c" for d in df["delta"]]

bars = ax.bar(x, df["s4_f1"], width=0.6, color=colors, 
              edgecolor="white", linewidth=1.5, alpha=0.85, zorder=3)

# S2 baseline line
ax.axhline(y=s2_f1, color="#3498db", linewidth=2.5, linestyle="--", 
           label=f"S2 ML-Only (F1={s2_f1:.4f})", zorder=2)

# Fill area above/below baseline
ax.fill_between([-0.5, len(df)-0.5], s2_f1, 1.0, 
                alpha=0.05, color="#27ae60", zorder=1)
ax.fill_between([-0.5, len(df)-0.5], 0, s2_f1, 
                alpha=0.05, color="#e74c3c", zorder=1)

# Value labels on bars
for i, (bar, f1_val, delta) in enumerate(zip(bars, df["s4_f1"], df["delta"])):
    # F1 value
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.012,
            f"{f1_val:.4f}", ha="center", va="bottom", fontsize=10, 
            fontweight="bold", color=colors[i])
    # Delta
    sign = "+" if delta >= 0 else ""
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.045,
            f"({sign}{delta:.3f})", ha="center", va="bottom", fontsize=8,
            color="#555")

# Break-even annotation
# Find approximate break-even point
for i in range(len(df)-1):
    if df["delta"].iloc[i] < 0 and df["delta"].iloc[i+1] >= 0:
        # Interpolate
        x_be = i + (-df["delta"].iloc[i]) / (df["delta"].iloc[i+1] - df["delta"].iloc[i])
        acc_be = df["human_accuracy"].iloc[i] + (df["human_accuracy"].iloc[i+1] - df["human_accuracy"].iloc[i]) * (x_be - i)
        ax.annotate(f"Break-even\n~{acc_be*100:.0f}%", 
                    xy=(x_be, s2_f1), xytext=(x_be + 0.8, s2_f1 - 0.08),
                    fontsize=9, fontweight="bold", color="#e67e22",
                    arrowprops=dict(arrowstyle="->", color="#e67e22", lw=1.5),
                    ha="center")
        break

# Labels
ax.set_xlabel("Human Reviewer Accuracy", fontsize=12, fontweight="bold")
ax.set_ylabel("F1-Score", fontsize=12, fontweight="bold")
ax.set_title("S4 Hybrid+HITL Performance vs Human Accuracy\n"
             "How good must humans be for Hybrid to beat ML-only?",
             fontsize=13, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=11)
ax.set_ylim(0.35, 1.02)
ax.legend(loc="upper left", fontsize=10, framealpha=0.9)
ax.grid(axis="y", alpha=0.3, linestyle="--", zorder=0)

# Zone labels
ax.text(0.5, s2_f1 + 0.02, "S4 WINS", fontsize=9, color="#27ae60",
        alpha=0.6, fontweight="bold", transform=ax.get_yaxis_transform())
ax.text(0.5, s2_f1 - 0.04, "S2 WINS", fontsize=9, color="#e74c3c",
        alpha=0.6, fontweight="bold", transform=ax.get_yaxis_transform())

plt.tight_layout()

output_path = FIGURES / "fig6_hitl_sensitivity.png"
plt.savefig(output_path, dpi=150, bbox_inches="tight")
print(f"\nSaved: {output_path}")
plt.close()
