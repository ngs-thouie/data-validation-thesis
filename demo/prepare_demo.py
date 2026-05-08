"""
prepare_demo.py — Cắt sample từ test set cho Streamlit demo
Chạy 1 lần sau khi có test.parquet.

Output: demo_samples.csv (~500 rows)
  - 200 fraud rõ ràng (ml_score cao)
  - 200 legit rõ ràng (ml_score thấp)
  - 100 ambiguous (ml_score vùng xám → sẽ vào HITL)
"""

import pandas as pd
import numpy as np
import pickle, json, os, sys

sys.path.insert(0, os.path.dirname(__file__))
from shared import load_test, load_xgb_model, load_thresholds, apply_rules

# ── Load ───────────────────────────────────────────────────────
print("Loading test set + model...")
test, X_test, y_test, FEATURES = load_test()
xgb_model                      = load_xgb_model()
ml_threshold, theta_low, theta_high = load_thresholds()

# ── Predict scores cho toàn test set ──────────────────────────
print("Predicting scores...")
ml_scores      = xgb_model.predict_proba(X_test)[:, 1]
rule_decisions = apply_rules(test)

# ── Gắn thêm thông tin vào dataframe ──────────────────────────
demo = test.copy()
demo["ml_score"]      = ml_scores
demo["rule_decision"] = rule_decisions
demo["is_fraud"]      = y_test

# Routing case
def get_routing(row):
    s = row["ml_score"]
    r = row["rule_decision"]
    if r != 1 and s < theta_low:
        return "AUTO_ACCEPT",  "Case1"
    elif r == 1 and s > theta_high:
        return "AUTO_REJECT",  "Case4"
    elif r == 1 and s <= theta_low:
        return "HITL",         "Case2"
    elif theta_low <= s <= theta_high:
        return "HITL",         "Case3"
    elif r != 1 and s > theta_high:
        return "HITL",         "Case5"
    return "AUTO_ACCEPT", "Case1"

print("Assigning routing cases...")
routing = demo.apply(get_routing, axis=1)
demo["routing"]      = [r[0] for r in routing]
demo["routing_case"] = [r[1] for r in routing]

# ── Cắt sample đại diện ───────────────────────────────────────
np.random.seed(42)

# Lấy mẫu ngẫu nhiên 100.000 giao dịch (hoặc toàn bộ nếu tập test nhỏ hơn)
sample_size = min(100000, len(demo))
samples = demo.sample(n=sample_size, random_state=42).reset_index(drop=True)

print(f"\nDemo samples breakdown:")
print(f"  Total               : {len(samples):>4}")
print(f"\nRouting distribution:")
print(samples["routing"].value_counts().to_string())
print(f"\nFraud rate in sample: {samples['is_fraud'].mean()*100:.1f}%")

# ── Save ───────────────────────────────────────────────────────
out_path = os.path.join(os.path.dirname(__file__), "demo_samples.csv")
samples.to_csv(out_path, index=False)
print(f"\nSaved: {out_path}")
print("Done. Run: streamlit run app.py")