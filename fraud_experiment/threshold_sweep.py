"""
step4_threshold_sweep.py — Threshold Sensitivity Analysis
Đặt file này trong fraud_experiment/ (cùng cấp với run_experiments/)

Chạy: python step4_threshold_sweep.py
Output:
  results/threshold_sweep_3configs.csv
  results/threshold_sweep_full.csv
"""

from anyio import Path
import pandas as pd
import numpy as np
import pickle, json, os
from sklearn.metrics import f1_score, precision_score, recall_score

# ── Paths ──────────────────────────────────────────────────────
BASE = Path(__file__).parent.parent
RESULTS = f"{BASE}/results"
RUN_RES = f"{BASE}/run_experiments/results"   # ml_scores cache ở đây
os.makedirs(RESULTS, exist_ok=True)

print("=" * 55)
print("STEP 4: THRESHOLD SWEEP")
print("=" * 55)

# ── Load test set ──────────────────────────────────────────────
print("\nLoading data...")
test = pd.read_parquet(f"{BASE}/data/test.parquet")
with open(f"{BASE}/data/meta.json") as f:
    meta = json.load(f)
FEATURES = meta["features"]
LABEL    = meta["label"]
y_test   = test[LABEL].values
print(f"  Test set: {len(test):,} rows | fraud={y_test.sum():,}")

# ── Load ML scores (cache từ s2) ───────────────────────────────
cache = f"{RUN_RES}/ml_scores_test.npy"
if os.path.exists(cache):
    ml_scores = np.load(cache)
    print(f"  ML scores: loaded from cache")
else:
    print(f"  ML scores: cache not found, predicting...")
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with open(f"{BASE}/models/xgboost_model.pkl", "rb") as f:
            xgb_model = pickle.load(f)
    ml_scores = xgb_model.predict_proba(test[FEATURES])[:, 1]

# ── Apply rules ────────────────────────────────────────────────
decisions = np.zeros(len(test), dtype=int)
decisions[test["amount"].values <= 0]         = 1
decisions[test["amount"].values > 10_000_000] = 1
not_risky = (test["type_TRANSFER"].values == 0) & (test["type_CASH_OUT"].values == 0)
decisions[not_risky] = -1
decisions[test["isFlaggedFraud"].values == 1] = 1

MINS_PER_CASE = 5
scale = 10_000 / len(y_test)

# ── Helper ─────────────────────────────────────────────────────
def run_s4(theta_low, theta_high):
    auto_accept  = (decisions != 1) & (ml_scores < theta_low)
    auto_reject  = (decisions == 1) & (ml_scores > theta_high)
    auto_decided = auto_accept | auto_reject
    hitl_queue   = ~auto_decided

    preds = np.zeros(len(y_test), dtype=int)
    preds[auto_reject]  = 1
    preds[hitl_queue]   = y_test[hitl_queue]   # simulate perfect HITL

    hitl_n     = hitl_queue.sum()
    hitl_fraud = y_test[hitl_queue].sum()

    return {
        "theta_low"          : round(float(theta_low), 2),
        "theta_high"         : round(float(theta_high), 2),
        "f1"                 : round(f1_score(y_test, preds, zero_division=0), 4),
        "precision"          : round(precision_score(y_test, preds, zero_division=0), 4),
        "recall"             : round(recall_score(y_test, preds, zero_division=0), 4),
        "coverage_pct"       : round(auto_decided.mean() * 100, 2),
        "hitl_rate_pct"      : round(hitl_queue.mean() * 100, 2),
        "hitl_per_10k"       : round(hitl_n * scale),
        "human_hrs_10k"      : round(hitl_n * scale * MINS_PER_CASE / 60, 1),
        "fraud_in_queue_pct" : round(hitl_fraud / max(hitl_n, 1) * 100, 2),
        "fraud_caught"       : int(preds[y_test == 1].sum()),
    }

# ══════════════════════════════════════════════════════════════
# PART 1 — 3 configs chính cho thesis
# ══════════════════════════════════════════════════════════════
print("\n[1/2] 3 main configurations...")
print(f"\n  {'Config':<14} {'θ_low':>6} {'θ_high':>7} {'F1':>7} "
      f"{'Coverage':>10} {'HITL%':>7} {'Hrs/10k':>8} {'Fraud':>7}")
print(f"  {'-'*70}")

CONFIGS = [
    ("Conservative", 0.2, 0.8),
    ("Balanced",     0.3, 0.7),
    ("Aggressive",   0.4, 0.6),
]

config_rows = []
for name, low, high in CONFIGS:
    r = run_s4(low, high)
    r["config"] = name
    config_rows.append(r)
    print(f"  {name:<14} {low:>6.1f} {high:>7.1f} {r['f1']:>7.4f} "
          f"{r['coverage_pct']:>9.1f}% {r['hitl_rate_pct']:>6.1f}% "
          f"{r['human_hrs_10k']:>7.1f}h {r['fraud_caught']:>7,}")

# Load S2 baseline để so sánh
s2_f1, s2_recall, s2_tp = None, None, None
for p in [f"{RUN_RES}/s2_ml_only.csv", f"{RESULTS}/s2_ml_only.csv"]:
    if os.path.exists(p):
        s2 = pd.read_csv(p).iloc[0]
        s2_f1, s2_recall, s2_tp = s2["f1"], s2["recall"], int(s2["tp"])
        print(f"\n  {'[S2 baseline]':<14} {'N/A':>6} {'N/A':>7} {s2_f1:>7.4f} "
              f"{'100.0':>9}% {'0.0':>6}% {'0.0':>7}h {s2_tp:>7,}")
        break

# ══════════════════════════════════════════════════════════════
# PART 2 — Full grid sweep để vẽ curve
# ══════════════════════════════════════════════════════════════
print("\n[2/2] Full grid sweep...")
sweep_rows = []
for low in np.arange(0.10, 0.50, 0.05):
    for high in np.arange(0.55, 0.95, 0.05):
        if low >= high:
            continue
        sweep_rows.append(run_s4(low, high))

print(f"  Ran {len(sweep_rows)} configurations.")

# ── Save ───────────────────────────────────────────────────────
col_order = ["config", "theta_low", "theta_high", "f1", "precision", "recall",
             "coverage_pct", "hitl_rate_pct", "hitl_per_10k",
             "human_hrs_10k", "fraud_in_queue_pct", "fraud_caught"]

df_3 = pd.DataFrame(config_rows)[col_order]
df_3.to_csv(f"{RESULTS}/threshold_sweep_3configs.csv", index=False)

df_full = pd.DataFrame(sweep_rows).sort_values("f1", ascending=False)
df_full.to_csv(f"{RESULTS}/threshold_sweep_full.csv", index=False)

# ── Summary ────────────────────────────────────────────────────
print(f"\n{'='*55}")
print("SUMMARY")
print(f"{'='*55}")
print(f"{'System':<16} {'F1':>7} {'Recall':>8} {'HITL%':>7} {'Hrs/10k':>9} {'Fraud caught':>13}")
print(f"{'-'*55}")
if s2_f1:
    print(f"{'S2 ML-only':<16} {s2_f1:>7.4f} {s2_recall:>8.4f} "
          f"{'0.0%':>7} {'0.0h':>9} {s2_tp:>13,}")
for r in config_rows:
    delta_f1 = f"+{r['f1']-s2_f1:.4f}" if s2_f1 else ""
    print(f"{'S4 '+r['config']:<16} {r['f1']:>7.4f} {r['recall']:>8.4f} "
          f"{r['hitl_rate_pct']:>6.1f}% {r['human_hrs_10k']:>8.1f}h "
          f"{r['fraud_caught']:>13,}  ({delta_f1})")
print(f"{'='*55}")

print(f"\nSaved: results/threshold_sweep_3configs.csv")
print(f"Saved: results/threshold_sweep_full.csv")
print("\nDone. Run step5_noise_test.py next.")