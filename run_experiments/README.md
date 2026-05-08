# 🧪 Core Experiments (`run_experiments/`)

This folder contains the **4 system experiments** that form the comparative evaluation of the thesis.

## Execution Order

Run scripts **in order** — each experiment builds on the previous one's outputs.

```bash
# ❶ S1: Rule-Based Only
python rule_only.py
#    → results/s1_rule_only.csv

# ❷ S2: ML-Only (XGBoost)
python ml_only.py
#    → results/s2_ml_only.csv
#    → results/ml_scores_test.npy  (cached for S3/S4)

# ❸ S3: Hybrid (Rule + ML, no HITL)
python hybrid_no_hitl.py
#    → results/s3_hybrid_no_hitl.csv

# ❹ S4: Hybrid + HITL (proposed architecture)
python hybrid_hitl.py
#    → results/s4_hybrid_hitl.csv
#    → results/s4_hitl_queue_detail.csv
#    → results/s4_hitl_sensitivity.csv

# ❺ SHAP Explainability Analysis
python shap_analysis.py
#    → results/shap_feature_importance.csv
#    → figures/fig7–fig10 (SHAP visualizations)
```

## Architecture

### `shared.py` — Common Utilities

- `load_test()` / `load_val()` — Load parquet data splits
- `load_xgb_model()` — Load trained XGBoost model
- `load_thresholds()` — Load optimal θ_low, θ_high from JSON
- `apply_hard_rules(df)` — Fail-Fast rules (immediate reject)
- `apply_soft_rules(df)` — Business logic signals (-1/0/+1)
- `apply_rules(df)` — Combined wrapper (backward-compatible)
- `get_metrics()` / `print_metrics()` — Evaluation helpers

### System Descriptions

| System | Script | Description |
|--------|--------|-------------|
| S1 | `rule_only.py` | 4 deterministic rules, no ML |
| S2 | `ml_only.py` | XGBoost with tuned threshold (0.55) |
| S3 | `hybrid_no_hitl.py` | Rules decide first, neutral → ML |
| S4 | `hybrid_hitl.py` | Hard/Soft rules + ML + Decision Router + HITL queue |

### S4 Routing Logic

```
Phase 1: Hard Rules (Fail-Fast)
  HR1: amount ≤ 0        → IMMEDIATE REJECT
  HR2: isFlaggedFraud = 1 → IMMEDIATE REJECT

Phase 2: Soft Rules + ML + Router
  Case 1: SoftRule ≠ REJECT AND score < θ_low   → Auto ACCEPT
  Case 2: SoftRule = REJECT AND score < θ_low    → HITL (conflict)
  Case 3: θ_low ≤ score ≤ θ_high                 → HITL (uncertain)
  Case 4: SoftRule = REJECT AND score > θ_high    → Auto REJECT
  Case 5: SoftRule ≠ REJECT AND score > θ_high    → HITL (conflict)
```

## Output Files

All results are saved in `results/`:

| File | Description |
|------|-------------|
| `s1_rule_only.csv` | S1 metrics (Precision, Recall, F1) |
| `s2_ml_only.csv` | S2 metrics + AUC |
| `s3_hybrid_no_hitl.csv` | S3 metrics |
| `s4_hybrid_hitl.csv` | S4 metrics + HITL rate + cost model |
| `s4_hitl_queue_detail.csv` | Individual HITL case details |
| `s4_hitl_sensitivity.csv` | F1 at varying human accuracy levels |
| `ml_scores_test.npy` | Cached ML scores (binary) |
| `optimal_thresholds.json` | θ_low, θ_high, ML threshold |
| `shap_feature_importance.csv` | SHAP-based feature ranking |
