# 📈 Extended Analysis (`fraud_experiment/`)

Additional experiments and visualization scripts for thesis Chapter 4 (Experimental Results).

## Scripts

| Script | Description | Output |
|--------|-------------|--------|
| `noise_test.py` | Tests system robustness under label noise (5%–30%) | `results/noise_test_summary.csv` |
| `threshold_sweep.py` | Grid search over θ_low × θ_high parameter space | `results/threshold_sweep_full.csv` |
| `generate_figures.py` | Generates thesis figures (fig1–fig6) | `figures/fig1–fig6` |
| `analyze_hitl_volume.py` | HITL queue volume and composition analysis | Console output |
| `hitl_sensitivity_figure.py` | Visualization of HITL accuracy sensitivity | Console output |
| `hitl_volume_visualization.py` | HITL volume charts | Console output |
| `fraud_detection_comparison.py` | Quick comparison utility | Console output |
| `fraud_layer_detection.py` | Layer-by-layer detection analysis | Console output |
| `fraud_layer_detection_fixed.py` | Fixed version of above | Console output |

## Running

```bash
cd fraud_experiment

# Noise robustness test
python noise_test.py

# Threshold sensitivity analysis
python threshold_sweep.py

# Generate all thesis figures
python generate_figures.py
```

> **Prerequisite:** Run `run_experiments/ml_only.py` first to generate cached ML scores.
