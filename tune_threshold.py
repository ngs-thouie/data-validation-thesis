import pandas as pd
import numpy as np
import pickle, json, os
from sklearn.metrics import f1_score

# ── Paths ──────────────────────────────────────────────────────
BASE    = "."
RESULTS = f"{BASE}/results"
os.makedirs(RESULTS, exist_ok=True)

# ── Load data + model ──────────────────────────────────────────
print("Loading val set and models...")
val = pd.read_parquet(f"{BASE}/data/val.parquet")

with open(f"{BASE}/data/meta.json") as f:
    meta = json.load(f)
FEATURES = meta["features"]
LABEL    = meta["label"]

X_val = val[FEATURES]
y_val = val[LABEL]

with open(f"{BASE}/models/xgboost_model.pkl", "rb") as f:
    xgb_model = pickle.load(f)

print(f"  Val set: {len(val):,} rows | fraud={y_val.sum():,}")

# ── Predict probabilities ──────────────────────────────────────
print("\nPredicting probabilities on val set...")
xgb_proba = xgb_model.predict_proba(X_val)[:, 1]

# ── Tune threshold cho S2 ML-only ─────────────────────────────
print("\n[1/2] Tuning threshold for ML-only (S2)...")
thresholds = np.arange(0.05, 0.95, 0.01)
f1_scores  = []
for t in thresholds:
    preds = (xgb_proba >= t).astype(int)
    f1    = f1_score(y_val, preds, zero_division=0)
    f1_scores.append(f1)

best_idx       = np.argmax(f1_scores)
best_threshold = thresholds[best_idx]
best_f1        = f1_scores[best_idx]

print(f"  Best threshold : {best_threshold:.2f}")
print(f"  Best F1 (val)  : {best_f1:.4f}")

# In top 5 thresholds để tham khảo
top5_idx = np.argsort(f1_scores)[-5:][::-1]
print("\n  Top 5 thresholds:")
for i in top5_idx:
    print(f"    threshold={thresholds[i]:.2f}  F1={f1_scores[i]:.4f}")

# ── Tune θ_low và θ_high cho S4 Hybrid ────────────────────────
print("\n[2/2] Tuning θ_low / θ_high for Hybrid (S4)...")
# Logic: auto-accept nếu score < θ_low, auto-reject nếu score > θ_high
# Tối ưu: maximize F1 trên auto-decided cases
# (HITL cases giả định human quyết định đúng 100%)

best_e2e_f1 = 0
best_low    = 0.3
best_high   = 0.7

results_grid = []
for low in np.arange(0.1, 0.5, 0.05):
    for high in np.arange(0.6, 0.95, 0.05):
        if low >= high:
            continue

        # Auto-decisions
        auto_accept = xgb_proba < low
        auto_reject = xgb_proba > high
        hitl        = ~(auto_accept | auto_reject)

        # Predictions: auto-accept=0, auto-reject=1, hitl=ground truth
        preds           = np.zeros(len(y_val), dtype=int)
        preds[auto_reject] = 1
        preds[hitl]        = y_val.values[hitl]  # simulate perfect HITL

        e2e_f1   = f1_score(y_val, preds, zero_division=0)
        hitl_rate = hitl.mean()

        results_grid.append({
            "theta_low" : round(low, 2),
            "theta_high": round(high, 2),
            "e2e_f1"    : round(e2e_f1, 4),
            "hitl_rate" : round(hitl_rate, 4),
        })

        if e2e_f1 > best_e2e_f1:
            best_e2e_f1 = e2e_f1
            best_low    = low
            best_high   = high

print(f"  Best θ_low    : {best_low:.2f}")
print(f"  Best θ_high   : {best_high:.2f}")
print(f"  Best E2E F1   : {best_e2e_f1:.4f}")

# ── Save results ───────────────────────────────────────────────
optimal = {
    "ml_only": {
        "threshold": round(float(best_threshold), 2),
        "f1_val"   : round(float(best_f1), 4),
    },
    "hybrid": {
        "theta_low" : round(float(best_low), 2),
        "theta_high": round(float(best_high), 2),
        "e2e_f1_val": round(float(best_e2e_f1), 4),
    },
    "threshold_grid": results_grid,
}

with open(f"{RESULTS}/optimal_thresholds.json", "w") as f:
    json.dump(optimal, f, indent=2)

print(f"\nSaved: results/optimal_thresholds.json")