"""
step6_generate_figures.py — Generate all thesis figures
Đặt file này trong fraud_experiment/ (cùng cấp với threshold_sweep.py)

Chạy: python step6_generate_figures.py
Output (trong figures/):
  fig1_system_comparison.png     — Bar chart: 4 systems vs metrics
  fig2_threshold_tradeoff.png    — F1 vs HITL% curve
  fig3_noise_degradation.png     — F1 drop under noise (S2 vs S4)
  fig4_hitl_queue_composition.png — Queue breakdown at 10% noise
  fig5_feature_importance.png    — Top 10 features XGBoost
"""

import pandas as pd
import numpy as np
import json, os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Paths ──────────────────────────────────────────────────────
BASE    = Path(__file__).parent.parent
RESULTS = BASE / "fraud_experiment" / "results"
RUN_RES = BASE / "run_experiments" / "results"
FIGURES = BASE / "figures"
os.makedirs(FIGURES, exist_ok=True)

# ── Style ──────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family"     : "DejaVu Sans",
    "font.size"       : 11,
    "axes.spines.top" : False,
    "axes.spines.right": False,
    "axes.grid"       : True,
    "grid.alpha"      : 0.3,
    "grid.linestyle"  : "--",
    "figure.dpi"      : 150,
    "savefig.dpi"     : 150,
})

COLORS = {
    "S1": "#888780",
    "S2": "#378ADD",
    "S3": "#BA7517",
    "S4": "#1D9E75",
    "noise_s2": "#378ADD",
    "noise_s4": "#1D9E75",
}

def save(fig, name):
    path = FIGURES / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: figures/{name}")

print("=" * 55)
print("STEP 6: GENERATE FIGURES")
print("=" * 55)

# ══════════════════════════════════════════════════════════════
# FIG 1 — System comparison (4 systems × 3 metrics)
# ══════════════════════════════════════════════════════════════
print("\n[1/5] System comparison bar chart...")

# Load results từ run_experiments/results
def load_system(name, results_dir):
    path = results_dir / f"{name}.csv"
    if path.exists():
        return pd.read_csv(path).iloc[0]
    return None

# Try both result dirs
for rdir in [RUN_RES, RESULTS]:
    s1 = load_system("s1_rule_only", rdir)
    s2 = load_system("s2_ml_only", rdir)
    s3 = load_system("s3_hybrid_no_hitl", rdir)
    s4 = load_system("s4_hybrid_hitl", rdir)
    if all(x is not None for x in [s1, s2, s3, s4]):
        break

if any(x is None for x in [s1, s2, s3, s4]):
    print("  WARNING: Some system CSVs missing — skipping fig1.")
else:
    systems  = ["S1\nRule-only", "S2\nML-only", "S3\nHybrid\n(no HITL)", "S4\nHybrid\n+HITL"]
    colors   = [COLORS["S1"], COLORS["S2"], COLORS["S3"], COLORS["S4"]]
    metrics  = ["precision", "recall", "f1"]
    labels   = ["Precision", "Recall", "F1"]
    data     = [[row[m] for row in [s1, s2, s3, s4]] for m in metrics]

    x   = np.arange(len(systems))
    w   = 0.25
    fig, ax = plt.subplots(figsize=(10, 5))

    for i, (vals, label) in enumerate(zip(data, labels)):
        bars = ax.bar(x + (i - 1) * w, vals, w, label=label,
                      color=[c for c in colors], alpha=0.85, edgecolor="white", linewidth=0.5)
        # Dùng hatch để phân biệt metric (không chỉ dựa vào màu)
        hatches = ["", "//", "xx"]
        for bar in bars:
            bar.set_hatch(hatches[i])

    # Vẽ lại legend với hatch
    legend_patches = [
        mpatches.Patch(facecolor="#aaa", hatch=h, label=l)
        for h, l in zip(["", "//", "xx"], labels)
    ]
    ax.legend(handles=legend_patches, loc="upper left", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(systems, fontsize=10)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.set_title("System comparison — Precision, Recall, F1", fontweight="500", pad=12)

    # Annotate F1 bars (i=2)
    for j, val in enumerate(data[2]):
        ax.text(x[j] + w, val + 0.02, f"{val:.3f}", ha="center", fontsize=9, fontweight="500")

    save(fig, "fig1_system_comparison.png")

# ══════════════════════════════════════════════════════════════
# FIG 2 — Threshold trade-off curve (F1 vs HITL%)
# ══════════════════════════════════════════════════════════════
print("\n[2/5] Threshold trade-off curve...")

sweep_path = RESULTS / "threshold_sweep_full.csv"
if not sweep_path.exists():
    sweep_path = BASE / "fraud_experiment" / "results" / "threshold_sweep_full.csv"

if sweep_path.exists():
    sweep = pd.read_csv(sweep_path)

    fig, ax = plt.subplots(figsize=(8, 5))

    sc = ax.scatter(sweep["hitl_rate_pct"], sweep["f1"],
                    c=sweep["theta_low"], cmap="viridis",
                    alpha=0.6, s=40, edgecolors="none")
    plt.colorbar(sc, ax=ax, label="θ_low")

    # 3 named configs
    configs = [
        ("Conservative", 0.2, 0.8),
        ("Balanced",     0.3, 0.7),
        ("Aggressive",   0.4, 0.6),
    ]
    config_colors = ["#1D9E75", "#378ADD", "#BA7517"]
    for (name, tl, th), col in zip(configs, config_colors):
        row = sweep[(sweep.theta_low == tl) & (sweep.theta_high == th)]
        if not row.empty:
            ax.scatter(row.hitl_rate_pct, row.f1, s=120, color=col,
                       zorder=5, edgecolors="white", linewidth=1.5, label=name)
            ax.annotate(name, (row.hitl_rate_pct.values[0], row.f1.values[0]),
                        textcoords="offset points", xytext=(8, 4), fontsize=9, color=col)

    # S2 baseline
    if s2 is not None:
        ax.axhline(s2["f1"], color=COLORS["S2"], linestyle="--", linewidth=1.2,
                   label=f"S2 ML-only (F1={s2['f1']:.3f})")

    ax.set_xlabel("HITL rate (% transactions routed to human)")
    ax.set_ylabel("F1 score (E2E)")
    ax.set_title("Trade-off: automation vs accuracy\n(each point = one threshold config)", fontweight="500", pad=12)
    ax.legend(fontsize=9)
    save(fig, "fig2_threshold_tradeoff.png")
else:
    print("  WARNING: threshold_sweep_full.csv not found — skipping fig2.")

# ══════════════════════════════════════════════════════════════
# FIG 3 — Noise degradation (S2 vs S4)
# ══════════════════════════════════════════════════════════════
print("\n[3/5] Noise degradation chart...")

noise_path = RESULTS / "noise_test_summary.csv"
if noise_path.exists():
    noise_df = pd.read_csv(noise_path)
    s2n = noise_df[noise_df.system == "S2"].sort_values("noise_rate")
    s4n = noise_df[noise_df.system == "S4"].sort_values("noise_rate")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # Left: F1 absolute
    ax = axes[0]
    ax.plot(s2n.noise_rate * 100, s2n.f1, "o-", color=COLORS["noise_s2"],
            linewidth=2, markersize=7, label="S2 ML-only")
    ax.plot(s4n.noise_rate * 100, s4n.f1, "s-", color=COLORS["noise_s4"],
            linewidth=2, markersize=7, label="S4 Hybrid+HITL", linestyle="--")
    ax.set_xlabel("Noise level (%)")
    ax.set_ylabel("F1 score")
    ax.set_title("F1 score under noise", fontweight="500")
    ax.legend()
    ax.set_xticks([0, 5, 10, 20])

    # Right: F1 degradation (delta)
    ax = axes[1]
    ax.plot(s2n.noise_rate * 100, s2n.f1_degradation, "o-", color=COLORS["noise_s2"],
            linewidth=2, markersize=7, label="S2 ML-only")
    ax.plot(s4n.noise_rate * 100, s4n.f1_degradation, "s-", color=COLORS["noise_s4"],
            linewidth=2, markersize=7, label="S4 Hybrid+HITL", linestyle="--")
    ax.axhline(0, color="#aaa", linewidth=0.8)
    ax.set_xlabel("Noise level (%)")
    ax.set_ylabel("ΔF1 vs clean baseline")
    ax.set_title("F1 degradation vs clean", fontweight="500")
    ax.legend()
    ax.set_xticks([0, 5, 10, 20])

    fig.suptitle("Robustness under feature noise — S2 vs S4", fontweight="500", y=1.02)
    fig.tight_layout()
    save(fig, "fig3_noise_degradation.png")
else:
    print("  WARNING: noise_test_summary.csv not found — skipping fig3.")

# ══════════════════════════════════════════════════════════════
# FIG 4 — HITL queue composition (clean vs 10% noise)
# ══════════════════════════════════════════════════════════════
print("\n[4/5] HITL queue composition...")

noise_path = RESULTS / "noise_test_summary.csv"
if noise_path.exists():
    noise_df = pd.read_csv(noise_path)
    s4n = noise_df[noise_df.system == "S4"].sort_values("noise_rate")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    for ax, noise_level in zip(axes, [0.0, 0.10]):
        row = s4n[s4n.noise_rate == noise_level]
        if row.empty:
            continue
        row = row.iloc[0]

        # Dùng hitl_fraud_pct để tính composition
        fraud_pct = row["hitl_fraud_pct"]
        legit_pct = 100 - fraud_pct
        sizes     = [fraud_pct, legit_pct]
        clrs      = ["#E24B4A", "#1D9E75"]
        labels_p  = [f"Fraud\n{fraud_pct:.1f}%", f"Legitimate\n{legit_pct:.1f}%"]

        wedges, texts = ax.pie(sizes, colors=clrs, startangle=90,
                               wedgeprops=dict(width=0.5, edgecolor="white", linewidth=2))
        ax.legend(wedges, labels_p, loc="lower center", bbox_to_anchor=(0.5, -0.15),
                  fontsize=10, ncol=2)
        label = "Clean data" if noise_level == 0 else f"{noise_level*100:.0f}% noise"
        ax.set_title(f"HITL queue — {label}\n(HITL rate: {row['hitl_rate_pct']:.1f}%)",
                     fontweight="500", pad=8)

    fig.suptitle("HITL queue composition: fraud vs legitimate", fontweight="500")
    fig.tight_layout()
    save(fig, "fig4_hitl_queue_composition.png")
else:
    print("  WARNING: noise_test_summary.csv not found — skipping fig4.")

# ══════════════════════════════════════════════════════════════
# FIG 5 — Feature importance (XGBoost top 10)
# ══════════════════════════════════════════════════════════════
print("\n[5/5] Feature importance chart...")

metrics_path = BASE / "models" / "training_metrics.json"
if metrics_path.exists():
    with open(metrics_path) as f:
        train_metrics = json.load(f)

    fi = train_metrics["xgboost"]["feature_importance"]
    fi_df = (pd.DataFrame(list(fi.items()), columns=["feature", "importance"])
               .sort_values("importance", ascending=True)
               .tail(10))

    # Tên đẹp hơn cho thesis
    rename = {
        "dest_zero_before"  : "dest balance = 0 before",
        "type_TRANSFER"     : "type: TRANSFER",
        "type_PAYMENT"      : "type: PAYMENT",
        "type_CASH_OUT"     : "type: CASH_OUT",
        "amount_log"        : "log(amount)",
        "orig_zero_before"  : "orig balance = 0 before",
        "is_merchant_dest"  : "dest is merchant",
        "type_CASH_IN"      : "type: CASH_IN",
        "hour"              : "hour of day",
        "amount"            : "amount",
    }
    fi_df["feature"] = fi_df["feature"].map(lambda x: rename.get(x, x))

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(fi_df["feature"], fi_df["importance"],
                   color=COLORS["S4"], alpha=0.85, edgecolor="white")

    # Annotate values
    for bar, val in zip(bars, fi_df["importance"]):
        ax.text(val + 0.003, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=9)

    ax.set_xlabel("Feature importance (XGBoost gain)")
    ax.set_title("Top 10 features — XGBoost model", fontweight="500", pad=12)
    ax.set_xlim(0, fi_df["importance"].max() * 1.18)
    fig.tight_layout()
    save(fig, "fig5_feature_importance.png")
else:
    print("  WARNING: training_metrics.json not found — skipping fig5.")

# ── Final summary ──────────────────────────────────────────────
print(f"\n{'='*55}")
print("ALL FIGURES SAVED TO: figures/")
print(f"{'='*55}")
print("""
  fig1_system_comparison.png      ← Chapter 4.3: dùng trong Results
  fig2_threshold_tradeoff.png     ← Chapter 4.4: trade-off analysis
  fig3_noise_degradation.png      ← Chapter 4.5: robustness
  fig4_hitl_queue_composition.png ← Chapter 4.5: HITL queue
  fig5_feature_importance.png     ← Chapter 4.2: feature engineering
""")
print("Done. Tất cả experiment hoàn tất — bắt đầu viết Chapter 4.")