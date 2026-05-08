"""
shap_analysis.py — SHAP Explainability Analysis for Hybrid Architecture
Generates:
  1. Global feature importance (SHAP summary bar plot)
  2. SHAP beeswarm plot (feature impact distribution)
  3. HITL queue SHAP analysis (explanations for uncertain cases)
  4. Sample SHAP waterfall for a single HITL case
  5. CSV export of SHAP-based feature ranking

Chạy: python shap_analysis.py
      (chạy s2_ml_only.py trước để có ml_scores_test.npy)
Output: results/shap_feature_importance.csv
        figures/fig7_shap_global_importance.png
        figures/fig8_shap_beeswarm.png
        figures/fig9_shap_hitl_vs_auto.png
        figures/fig10_shap_waterfall_example.png
"""

import pandas as pd
import numpy as np
import sys, os
import matplotlib.pyplot as plt
import warnings

sys.path.insert(0, os.path.dirname(__file__))
from shared import load_test, load_xgb_model, load_thresholds, apply_rules, RESULTS

# Suppress warnings
warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────
FIGURES = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(FIGURES, exist_ok=True)

print("=" * 60)
print("SHAP EXPLAINABILITY ANALYSIS")
print("=" * 60)

# ── Install shap if needed ─────────────────────────────────────
try:
    import shap
    print(f"  SHAP version: {shap.__version__}")
except ImportError:
    print("  Installing shap...")
    os.system(f"{sys.executable} -m pip install shap -q")
    import shap

# ── Load ───────────────────────────────────────────────────────
print("\nLoading data and model...")
test, X_test, y_test, FEATURES = load_test()
xgb_model = load_xgb_model()
_, theta_low, theta_high = load_thresholds()

scores_path = f"{RESULTS}/ml_scores_test.npy"
if os.path.exists(scores_path):
    ml_scores = np.load(scores_path)
else:
    ml_scores = xgb_model.predict_proba(X_test)[:, 1]

rule_decisions = apply_rules(test)

# ── Routing (same as hybrid_hitl.py) ───────────────────────────
case1 = (rule_decisions != 1) & (ml_scores < theta_low)
case4 = (rule_decisions == 1) & (ml_scores > theta_high)
auto_decided = case1 | case4
hitl_queue = ~auto_decided

print(f"  theta_low={theta_low}  theta_high={theta_high}")
print(f"  Auto-decided: {auto_decided.sum():,} ({auto_decided.mean()*100:.1f}%)")
print(f"  HITL queue:   {hitl_queue.sum():,} ({hitl_queue.mean()*100:.1f}%)")

# ══════════════════════════════════════════════════════════════
# 1. COMPUTE SHAP VALUES (TreeSHAP — fast for XGBoost)
# ══════════════════════════════════════════════════════════════
print("\n[1/5] Computing SHAP values (TreeSHAP)...")
explainer = shap.TreeExplainer(xgb_model)

# Use a subsample for efficiency if dataset is very large
MAX_SAMPLES = 10_000
if len(X_test) > MAX_SAMPLES:
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(X_test), MAX_SAMPLES, replace=False)
    X_sample = X_test.iloc[sample_idx]
    y_sample = y_test[sample_idx]
    scores_sample = ml_scores[sample_idx]
    hitl_sample = hitl_queue[sample_idx]
    auto_sample = auto_decided[sample_idx]
    print(f"  Using subsample of {MAX_SAMPLES:,} for visualization")
else:
    X_sample = X_test
    y_sample = y_test
    scores_sample = ml_scores
    hitl_sample = hitl_queue
    auto_sample = auto_decided
    sample_idx = np.arange(len(X_test))

shap_values = explainer.shap_values(X_sample)
print(f"  SHAP values shape: {shap_values.shape}")
print(f"  Expected value (base rate log-odds): {explainer.expected_value:.4f}")

# ══════════════════════════════════════════════════════════════
# 2. GLOBAL FEATURE IMPORTANCE (Mean |SHAP|)
# ══════════════════════════════════════════════════════════════
print("\n[2/5] Generating global feature importance...")

mean_abs_shap = np.abs(shap_values).mean(axis=0)
importance_df = pd.DataFrame({
    "feature": FEATURES,
    "mean_abs_shap": mean_abs_shap
}).sort_values("mean_abs_shap", ascending=False)

importance_df["rank"] = range(1, len(importance_df) + 1)
importance_df = importance_df[["rank", "feature", "mean_abs_shap"]]

print("\n  Global Feature Importance (Mean |SHAP|):")
print(f"  {'Rank':>4} {'Feature':<22} {'Mean |SHAP|':>12}")
print(f"  {'-'*42}")
for _, row in importance_df.iterrows():
    print(f"  {row['rank']:>4} {row['feature']:<22} {row['mean_abs_shap']:>12.4f}")

importance_df.to_csv(f"{RESULTS}/shap_feature_importance.csv", index=False)
print(f"\n  Saved: results/shap_feature_importance.csv")

# ── Figure 7: Global importance bar chart ──────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
imp_sorted = importance_df.sort_values("mean_abs_shap", ascending=True)
colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(imp_sorted)))
bars = ax.barh(imp_sorted["feature"], imp_sorted["mean_abs_shap"], color=colors)
ax.set_xlabel("Mean |SHAP value|", fontsize=11)
ax.set_title("Global Feature Importance (Mean |SHAP|)", fontsize=13, fontweight="bold")
ax.grid(axis="x", alpha=0.3)

for bar, val in zip(bars, imp_sorted["mean_abs_shap"]):
    ax.text(val + 0.001, bar.get_y() + bar.get_height()/2,
            f"{val:.3f}", va="center", fontsize=8)

plt.tight_layout()
plt.savefig(f"{FIGURES}/fig7_shap_global_importance.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved: figures/fig7_shap_global_importance.png")

# ══════════════════════════════════════════════════════════════
# 3. SHAP BEESWARM PLOT (feature impact distribution)
# ══════════════════════════════════════════════════════════════
print("\n[3/5] Generating SHAP beeswarm plot...")

fig, ax = plt.subplots(figsize=(9, 6))
shap.summary_plot(shap_values, X_sample, feature_names=FEATURES,
                  show=False, max_display=14)
plt.title("SHAP Value Distribution by Feature", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{FIGURES}/fig8_shap_beeswarm.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved: figures/fig8_shap_beeswarm.png")

# ══════════════════════════════════════════════════════════════
# 4. HITL vs AUTO: SHAP comparison
# ══════════════════════════════════════════════════════════════
print("\n[4/5] Comparing SHAP distributions: HITL vs Auto-decided...")

hitl_shap = np.abs(shap_values[hitl_sample]).mean(axis=0)
auto_shap = np.abs(shap_values[auto_sample]).mean(axis=0)

comparison_df = pd.DataFrame({
    "feature": FEATURES,
    "hitl_mean_shap": hitl_shap,
    "auto_mean_shap": auto_shap,
    "hitl_minus_auto": hitl_shap - auto_shap,
}).sort_values("hitl_minus_auto", ascending=False)

print("\n  Features with highest SHAP divergence (HITL vs Auto):")
print(f"  {'Feature':<22} {'HITL |SHAP|':>12} {'Auto |SHAP|':>12} {'Diff':>8}")
print(f"  {'-'*58}")
for _, row in comparison_df.iterrows():
    print(f"  {row['feature']:<22} {row['hitl_mean_shap']:>12.4f} "
          f"{row['auto_mean_shap']:>12.4f} {row['hitl_minus_auto']:>+8.4f}")

# ── Figure 9: Side-by-side comparison ──────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))
x = np.arange(len(FEATURES))
width = 0.35

comp_sorted = comparison_df.sort_values("hitl_mean_shap", ascending=True)
ax.barh(x - width/2, comp_sorted["auto_mean_shap"], width,
        label="Auto-decided", color="#3498db", alpha=0.8)
ax.barh(x + width/2, comp_sorted["hitl_mean_shap"], width,
        label="HITL Queue", color="#e74c3c", alpha=0.8)

ax.set_yticks(x)
ax.set_yticklabels(comp_sorted["feature"], fontsize=9)
ax.set_xlabel("Mean |SHAP value|", fontsize=11)
ax.set_title("Feature Importance: HITL Queue vs Auto-Decided Cases",
             fontsize=13, fontweight="bold")
ax.legend(loc="lower right", fontsize=10)
ax.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig(f"{FIGURES}/fig9_shap_hitl_vs_auto.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"\n  Saved: figures/fig9_shap_hitl_vs_auto.png")

# ══════════════════════════════════════════════════════════════
# 5. WATERFALL EXAMPLE: A single HITL case explanation
# ══════════════════════════════════════════════════════════════
print("\n[5/5] Generating SHAP waterfall for a sample HITL case...")

# Find a fraud case in HITL queue
hitl_fraud_idx = np.where(hitl_sample & (y_sample == 1))[0]
if len(hitl_fraud_idx) > 0:
    case_idx = hitl_fraud_idx[0]
    case_score = scores_sample[case_idx]

    print(f"\n  Sample HITL case (index={case_idx}):")
    print(f"    ML Score: {case_score:.4f}")
    print(f"    Ground truth: {'FRAUD' if y_sample[case_idx] else 'LEGIT'}")
    print(f"    Zone: HITL (gray zone)")
    print(f"\n  Top contributing features:")

    case_shap = shap_values[case_idx]
    feature_contrib = sorted(zip(FEATURES, case_shap, X_sample.iloc[case_idx]),
                             key=lambda x: abs(x[1]), reverse=True)
    for fname, sval, fval in feature_contrib[:5]:
        direction = "increases" if sval > 0 else "decreases"
        print(f"    {fname} = {fval:.2f} -> SHAP = {sval:+.4f} ({direction} fraud risk)")

    # Waterfall plot
    try:
        explanation = shap.Explanation(
            values=shap_values[case_idx],
            base_values=explainer.expected_value,
            data=X_sample.iloc[case_idx].values,
            feature_names=FEATURES
        )
        fig, ax = plt.subplots(figsize=(9, 6))
        shap.plots.waterfall(explanation, show=False, max_display=10)
        plt.title(f"SHAP Explanation for HITL Case (ML Score = {case_score:.4f}, True = FRAUD)",
                  fontsize=11, fontweight="bold")
        plt.tight_layout()
        plt.savefig(f"{FIGURES}/fig10_shap_waterfall_example.png",
                    dpi=150, bbox_inches="tight")
        plt.close()
        print(f"\n  Saved: figures/fig10_shap_waterfall_example.png")
    except Exception as e:
        print(f"\n  Waterfall plot error (non-critical): {e}")
        # Fallback: force plot as image
        try:
            fig, ax = plt.subplots(figsize=(10, 3))
            sorted_features = sorted(zip(FEATURES, case_shap),
                                     key=lambda x: abs(x[1]), reverse=True)[:10]
            fnames = [f[0] for f in sorted_features]
            fvals = [f[1] for f in sorted_features]
            colors = ["#e74c3c" if v > 0 else "#3498db" for v in fvals]
            ax.barh(fnames[::-1], fvals[::-1], color=colors[::-1])
            ax.set_xlabel("SHAP value (impact on fraud prediction)")
            ax.set_title(f"Top Feature Contributions — HITL Case (Score={case_score:.4f})",
                         fontweight="bold")
            ax.axvline(0, color="black", linewidth=0.8)
            ax.grid(axis="x", alpha=0.3)
            plt.tight_layout()
            plt.savefig(f"{FIGURES}/fig10_shap_waterfall_example.png",
                        dpi=150, bbox_inches="tight")
            plt.close()
            print(f"\n  Saved: figures/fig10_shap_waterfall_example.png (fallback)")
        except Exception as e2:
            print(f"\n  Fallback plot also failed: {e2}")
else:
    print("  No fraud cases found in HITL subsample for waterfall.")

# ══════════════════════════════════════════════════════════════
# SUMMARY
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("SHAP ANALYSIS COMPLETE")
print("=" * 60)
print(f"\nOutputs:")
print(f"  results/shap_feature_importance.csv")
print(f"  figures/fig7_shap_global_importance.png")
print(f"  figures/fig8_shap_beeswarm.png")
print(f"  figures/fig9_shap_hitl_vs_auto.png")
print(f"  figures/fig10_shap_waterfall_example.png")
print(f"\nKey insight for thesis:")
print(f"  SHAP provides per-prediction explanations that transform")
print(f"  the ML 'black box' into an interpretable decision support")
print(f"  tool for HITL reviewers, directly addressing the")
print(f"  governance gap identified in the literature review.")
print("Done.")
