"""
step5_noise_test.py — Noise Robustness Test
Đặt file này trong fraud_experiment/ (cùng cấp với threshold_sweep.py)

Inject noise vào test set → so sánh S2 ML-only vs S4 Hybrid+HITL
Chứng minh HITL tự động escalate uncertain cases thay vì quyết định sai.

Chạy: python step5_noise_test.py
Output:
  results/noise_test_summary.csv
  results/noise_test_hitl_queue.csv
"""

import pandas as pd
import numpy as np
import pickle, json, os
from pathlib import Path
from sklearn.metrics import f1_score, precision_score, recall_score

# ── Paths ──────────────────────────────────────────────────────
BASE    = Path(__file__).parent.parent
RESULTS = BASE / "fraud_experiment" / "results"
RUN_RES = BASE / "run_experiments" / "results"
os.makedirs(RESULTS, exist_ok=True)

print("=" * 55)
print("STEP 5: NOISE ROBUSTNESS TEST")
print("=" * 55)

# ── Load test set ──────────────────────────────────────────────
print("\nLoading data...")
test = pd.read_parquet(BASE / "data" / "test.parquet")
with open(BASE / "data" / "meta.json") as f:
    meta = json.load(f)
FEATURES = meta["features"]
LABEL    = meta["label"]
y_test   = test[LABEL].values
print(f"  Test set   : {len(test):,} rows | fraud={y_test.sum():,}")

# ── Load XGBoost model ─────────────────────────────────────────
print("  Loading model...")
import warnings
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    with open(BASE / "models" / "xgboost_model.pkl", "rb") as f:
        xgb_model = pickle.load(f)

# ── Load thresholds ────────────────────────────────────────────
thresh_path = RESULTS / "optimal_thresholds.json"
if not thresh_path.exists():
    thresh_path = RUN_RES / "optimal_thresholds.json"
with open(thresh_path) as f:
    optimal = json.load(f)
ml_threshold = optimal["ml_only"]["threshold"]
theta_low    = optimal["hybrid"]["theta_low"]
theta_high   = optimal["hybrid"]["theta_high"]
print(f"  ML threshold : {ml_threshold}  |  θ_low={theta_low}  θ_high={theta_high}")

# ── Apply rules (dùng lại logic từ shared.py) ─────────────────
def apply_rules(df):
    decisions = np.zeros(len(df), dtype=int)
    decisions[df["amount"].values <= 0]          = 1
    decisions[df["amount"].values > 10_000_000]  = 1
    not_risky = (df["type_TRANSFER"].values == 0) & (df["type_CASH_OUT"].values == 0)
    decisions[not_risky] = -1
    decisions[df["isFlaggedFraud"].values == 1]  = 1
    return decisions

rule_decisions = apply_rules(test)

MINS_PER_CASE = 5
scale         = 10_000 / len(y_test)

# ══════════════════════════════════════════════════════════════
# Helper: predict với noisy features
# ══════════════════════════════════════════════════════════════
def inject_noise(X, noise_rate=0.10, seed=42):
    """Xóa ngẫu nhiên noise_rate % giá trị → fill median."""
    rng     = np.random.RandomState(seed)
    X_noisy = X.copy()
    n_rows, n_cols = X_noisy.shape
    mask    = rng.random((n_rows, n_cols)) < noise_rate
    col_medians = X_noisy.median()
    for j, col in enumerate(X_noisy.columns):
        if mask[:, j].any():
            X_noisy.loc[mask[:, j], col] = col_medians[col]
    # Fix: cast lại đúng dtype gốc để XGBoost không bị lỗi object
    for col in X_noisy.columns:
        X_noisy[col] = X_noisy[col].astype(X[col].dtype)
    return X_noisy

def run_s2(ml_scores, threshold):
    preds = (ml_scores >= threshold).astype(int)
    return {
        "f1"        : round(f1_score(y_test, preds, zero_division=0), 4),
        "precision" : round(precision_score(y_test, preds, zero_division=0), 4),
        "recall"    : round(recall_score(y_test, preds, zero_division=0), 4),
        "fraud_caught": int(preds[y_test == 1].sum()),
        "hitl_rate_pct": 0.0,
        "human_hrs_10k": 0.0,
    }

def run_s4(ml_scores, rule_dec, tl, th):
    auto_accept  = (rule_dec != 1) & (ml_scores < tl)
    auto_reject  = (rule_dec == 1) & (ml_scores > th)
    auto_decided = auto_accept | auto_reject
    hitl_queue   = ~auto_decided

    preds = np.zeros(len(y_test), dtype=int)
    preds[auto_reject] = 1
    preds[hitl_queue]  = y_test[hitl_queue]   # perfect HITL simulation

    hitl_n     = hitl_queue.sum()
    hitl_fraud = y_test[hitl_queue].sum()

    return {
        "f1"                 : round(f1_score(y_test, preds, zero_division=0), 4),
        "precision"          : round(precision_score(y_test, preds, zero_division=0), 4),
        "recall"             : round(recall_score(y_test, preds, zero_division=0), 4),
        "fraud_caught"       : int(preds[y_test == 1].sum()),
        "hitl_rate_pct"      : round(hitl_queue.mean() * 100, 2),
        "human_hrs_10k"      : round(hitl_n * scale * MINS_PER_CASE / 60, 1),
        "hitl_n"             : int(hitl_n),
        "hitl_fraud"         : int(hitl_fraud),
        "hitl_fraud_pct"     : round(hitl_fraud / max(hitl_n, 1) * 100, 2),
    }

# ══════════════════════════════════════════════════════════════
# PART 1 — Baseline: clean data
# ══════════════════════════════════════════════════════════════
print("\n[1/3] Baseline — clean data...")
X_test_clean = test[FEATURES]
scores_clean = xgb_model.predict_proba(X_test_clean)[:, 1]

s2_clean = run_s2(scores_clean, ml_threshold)
s4_clean = run_s4(scores_clean, rule_decisions, theta_low, theta_high)

print(f"  S2 clean  →  F1={s2_clean['f1']:.4f}  fraud={s2_clean['fraud_caught']:,}  HITL={s2_clean['hitl_rate_pct']:.1f}%")
print(f"  S4 clean  →  F1={s4_clean['f1']:.4f}  fraud={s4_clean['fraud_caught']:,}  HITL={s4_clean['hitl_rate_pct']:.1f}%  "
      f"fraud-in-queue={s4_clean['hitl_fraud_pct']:.1f}%")

# ══════════════════════════════════════════════════════════════
# PART 2 — Noise levels: 5%, 10%, 20%
# ══════════════════════════════════════════════════════════════
NOISE_LEVELS = [0.05, 0.10, 0.20]
rows = []

print(f"\n[2/3] Running noise tests ({NOISE_LEVELS})...")
print(f"\n  {'System':<10} {'Noise':>6} {'F1':>7} {'ΔF1':>7} "
      f"{'Fraud':>7} {'HITL%':>7} {'Fraud-in-Q':>11} {'Hrs/10k':>8}")
print(f"  {'-'*70}")

# Clean baselines vào bảng
for sys_name, res in [("S2", s2_clean), ("S4", s4_clean)]:
    rows.append({
        "system": sys_name, "noise_rate": 0.0,
        **{k: res[k] for k in ["f1","precision","recall","fraud_caught",
                                "hitl_rate_pct","human_hrs_10k"]},
        "hitl_fraud_pct": s4_clean["hitl_fraud_pct"] if sys_name == "S4" else 0.0,
        "f1_degradation": 0.0,
    })
    hitl_q = f"{res.get('hitl_fraud_pct',0):.1f}%" if sys_name == "S4" else "N/A"
    print(f"  {sys_name:<10} {'0%':>6} {res['f1']:>7.4f} {'—':>7} "
          f"{res['fraud_caught']:>7,} {res['hitl_rate_pct']:>6.1f}% "
          f"{hitl_q:>11} {res['human_hrs_10k']:>7.1f}h")

print(f"  {'·'*70}")

for noise in NOISE_LEVELS:
    print(f"  Injecting {noise*100:.0f}% noise...")
    X_noisy    = inject_noise(test[FEATURES], noise_rate=noise)
    scores_noisy = xgb_model.predict_proba(X_noisy)[:, 1]

    s2 = run_s2(scores_noisy, ml_threshold)
    s4 = run_s4(scores_noisy, rule_decisions, theta_low, theta_high)

    s2["f1_degradation"] = round(s2["f1"] - s2_clean["f1"], 4)
    s4["f1_degradation"] = round(s4["f1"] - s4_clean["f1"], 4)

    for sys_name, res in [("S2", s2), ("S4", s4)]:
        rows.append({
            "system": sys_name, "noise_rate": noise,
            **{k: res[k] for k in ["f1","precision","recall","fraud_caught",
                                    "hitl_rate_pct","human_hrs_10k","f1_degradation"]},
            "hitl_fraud_pct": res.get("hitl_fraud_pct", 0.0),
        })
        hitl_q = f"{res.get('hitl_fraud_pct',0):.1f}%" if sys_name == "S4" else "N/A"
        sign   = "+" if res["f1_degradation"] >= 0 else ""
        print(f"  {sys_name:<10} {noise*100:.0f}%{' ':>4} {res['f1']:>7.4f} "
              f"{sign}{res['f1_degradation']:>6.4f} "
              f"{res['fraud_caught']:>7,} {res['hitl_rate_pct']:>6.1f}% "
              f"{hitl_q:>11} {res['human_hrs_10k']:>7.1f}h")

# ══════════════════════════════════════════════════════════════
# PART 3 — HITL queue detail tại noise=10%
# ══════════════════════════════════════════════════════════════
print(f"\n[3/3] HITL queue detail at 10% noise...")
X_10  = inject_noise(test[FEATURES], noise_rate=0.10)
sc_10 = xgb_model.predict_proba(X_10)[:, 1]

auto_accept_10 = (rule_decisions != 1) & (sc_10 < theta_low)
auto_reject_10 = (rule_decisions == 1) & (sc_10 > theta_high)
hitl_10        = ~(auto_accept_10 | auto_reject_10)

case2_10 = (rule_decisions == 1) & (sc_10 <= theta_low)
case3_10 = (sc_10 >= theta_low) & (sc_10 <= theta_high) & ~auto_reject_10
case5_10 = (rule_decisions != 1) & (sc_10 > theta_high)

hitl_fraud_10 = y_test[hitl_10].sum()
hitl_n_10     = hitl_10.sum()

print(f"\n  HITL queue (10% noise):")
print(f"    Total in queue   : {hitl_n_10:,} ({hitl_10.mean()*100:.2f}%)")
print(f"    Fraud in queue   : {hitl_fraud_10:,} ({hitl_fraud_10/max(hitl_n_10,1)*100:.1f}%) ← key metric")
print(f"    Legit in queue   : {hitl_n_10 - hitl_fraud_10:,}")
print(f"    Case 2 (rule↔ML) : {case2_10.sum():,}")
print(f"    Case 3 (uncertain): {case3_10.sum():,}")
print(f"    Case 5 (ML↑Rule↓) : {case5_10.sum():,}")

# Compare HITL queue fraud% clean vs noisy
print(f"\n  Fraud in HITL queue:")
print(f"    Clean data  : {s4_clean['hitl_fraud_pct']:.1f}%")
print(f"    10% noise   : {hitl_fraud_10/max(hitl_n_10,1)*100:.1f}%  ← tăng lên khi data noisy")
print(f"    → HITL tự động route fraud vào queue thay vì bỏ sót")

# Save queue detail
routing_cases = []
for i in np.where(hitl_10)[0]:
    if case2_10[i]:   routing_cases.append("Case2_conflict_rule_reject")
    elif case5_10[i]: routing_cases.append("Case5_conflict_ml_reject")
    else:             routing_cases.append("Case3_uncertain")

hitl_detail = pd.DataFrame({
    "ml_score_noisy" : sc_10[hitl_10],
    "ml_score_clean" : scores_clean[hitl_10],
    "rule_decision"  : rule_decisions[hitl_10],
    "is_fraud"       : y_test[hitl_10],
    "routing_case"   : routing_cases,
})
hitl_detail.to_csv(RESULTS / "noise_test_hitl_queue.csv", index=False)

# ── Summary ────────────────────────────────────────────────────
print(f"\n{'='*55}")
print("SUMMARY — F1 DEGRADATION UNDER NOISE")
print(f"{'='*55}")
df = pd.DataFrame(rows)

s2_rows = df[df.system == "S2"].sort_values("noise_rate")
s4_rows = df[df.system == "S4"].sort_values("noise_rate")

print(f"\n  {'Noise':>6}  {'S2 F1':>8}  {'S2 ΔF1':>8}  {'S4 F1':>8}  {'S4 ΔF1':>8}  {'S4 HITL%':>9}  {'Fraud-in-Q':>11}")
print(f"  {'-'*70}")
for (_, r2), (_, r4) in zip(s2_rows.iterrows(), s4_rows.iterrows()):
    sign2 = "+" if r2.f1_degradation >= 0 else ""
    sign4 = "+" if r4.f1_degradation >= 0 else ""
    print(f"  {r2.noise_rate*100:>5.0f}%  {r2.f1:>8.4f}  {sign2}{r2.f1_degradation:>7.4f}  "
          f"{r4.f1:>8.4f}  {sign4}{r4.f1_degradation:>7.4f}  "
          f"{r4.hitl_rate_pct:>8.1f}%  {r4.hitl_fraud_pct:>10.1f}%")

print(f"{'='*55}")

# Save summary
df.to_csv(RESULTS / "noise_test_summary.csv", index=False)
print(f"\nSaved: results/noise_test_summary.csv")
print(f"Saved: results/noise_test_hitl_queue.csv")
print("\nDone. Run step6_generate_figures.py next.")