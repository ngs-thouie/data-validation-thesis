# 🖥️ Streamlit Demo (`demo/`)

Interactive web portal to demonstrate the Hybrid Fraud Detection System.

## Quick Start

```bash
# 1. Prepare demo samples (run once)
python prepare_demo.py

# 2. Launch the portal
streamlit run app.py
```

The app opens at `http://localhost:8501`.

## Pages

### 📊 Dashboard
- Live evaluation of all 4 systems (S1–S4) on sampled test data
- Precision / Recall / F1 comparison bar chart
- Confusion matrices for each system
- HITL queue breakdown and routing case distribution

### 🔍 Transaction Inspector
- Select any transaction from the demo set
- See Layer 1 (Rules), Layer 2 (ML Score), Layer 3 (Routing) step by step
- Visual score bar with threshold zones (θ_low, θ_high)
- SHAP waterfall explaining ML decision

### 👤 HITL Review Center
- Simulate human review of uncertain/conflicting transactions
- Sort by risk score, amount, or routing case
- See SHAP explanations per case
- Track review accuracy vs ground truth

### ⚙️ System Settings
- View and adjust system parameters
- Threshold configuration

## Files

| File | Description |
|------|-------------|
| `app.py` | Main Streamlit app (1,090 lines) |
| `shared.py` | Data loading, rules, metrics utilities |
| `prepare_demo.py` | Script to sample 100K transactions for demo |
| `demo_samples.csv` | Pre-generated demo data (not in git, run `prepare_demo.py`) |
| `models/` | Model copies for self-contained demo |
| `results/` | Threshold config for demo |

## Note

`demo_samples.csv` is **not tracked in git** (11MB). Run `prepare_demo.py` to generate it from the test set.
