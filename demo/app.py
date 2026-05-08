"""
app.py — Streamlit Demo: Hybrid Data Validation System
Chạy: streamlit run app.py
Cần:  demo_samples.csv, models/xgboost_model.pkl,
      results/optimal_thresholds.json
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle, json, os, sys
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)

sys.path.insert(0, os.path.dirname(__file__))
from shared import apply_rules, get_metrics, load_thresholds

# ══════════════════════════════════════════════════════════════
# Config
# ══════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Hybrid Data Validation System",
    page_icon="🛡️",
    layout="wide",
)


st.markdown('''
<style>
    /* ─── Google Font ─── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* ─── Base ─── */
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .main .block-container { padding-top: 1.5rem; }

    /* ─── Hide Streamlit chrome ─── */
    #MainMenu, footer, header { visibility: hidden; }

    /* ─── Sidebar ─── */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1e293b 0%, #0f172a 100%);
    }
    [data-testid="stSidebar"] * {
        color: #cbd5e1 !important;
    }
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #f1f5f9 !important;
    }
    [data-testid="stSidebar"] hr {
        border-color: rgba(255,255,255,0.1) !important;
    }
    [data-testid="stSidebar"] .stRadio label {
        color: #e2e8f0 !important;
        font-weight: 500;
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] code {
        color: #38bdf8 !important;
        background: rgba(56,189,248,0.1) !important;
    }

    /* ─── Page Headers ─── */
    h1 { color: #0f172a !important; font-weight: 700 !important; letter-spacing: -0.025em; }
    h2, h3 { color: #1e293b !important; font-weight: 600 !important; }

    /* ─── Metric Cards ─── */
    [data-testid="metric-container"] {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #3b82f6;
        border-radius: 8px;
        padding: 16px 20px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    }
    [data-testid="metric-container"] label {
        color: #64748b !important;
        font-size: 0.8rem !important;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    [data-testid="metric-container"] [data-testid="stMetricValue"] {
        color: #0f172a !important;
        font-weight: 700 !important;
    }
    [data-testid="metric-container"] [data-testid="stMetricDelta"] {
        font-size: 0.75rem !important;
    }

    /* ─── Buttons ─── */
    .stButton > button {
        border-radius: 6px;
        font-weight: 500;
        font-size: 0.875rem;
        padding: 0.5rem 1.25rem;
        border: 1px solid #cbd5e1;
        background: #ffffff;
        color: #334155;
        transition: all 0.15s ease;
    }
    .stButton > button:hover {
        background: #f8fafc;
        border-color: #94a3b8;
        box-shadow: 0 1px 2px rgba(0,0,0,0.05);
    }
    button[kind="primary"] {
        background: #dc2626 !important;
        border: none !important;
        color: #fff !important;
        font-weight: 600 !important;
    }
    button[kind="primary"]:hover {
        background: #b91c1c !important;
        box-shadow: 0 4px 6px rgba(220,38,38,0.25) !important;
    }

    /* ─── Tabs ─── */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0;
        border-bottom: 2px solid #e2e8f0;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 24px;
        font-weight: 500;
        color: #64748b;
        border-bottom: 2px solid transparent;
        margin-bottom: -2px;
    }
    .stTabs [aria-selected="true"] {
        color: #0f172a !important;
        font-weight: 600;
        border-bottom-color: #3b82f6 !important;
    }

    /* ─── Progress Bar ─── */
    .stProgress > div > div {
        background: linear-gradient(90deg, #3b82f6, #6366f1) !important;
        border-radius: 4px;
    }

    /* ─── DataFrames ─── */
    [data-testid="stDataFrame"] {
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        overflow: hidden;
    }

    /* ─── Tags ─── */
    .tag-high {
        display: inline-block;
        background: #fef2f2; color: #991b1b;
        padding: 6px 16px; border-radius: 6px;
        font-size: 13px; font-weight: 600;
        border: 1px solid #fecaca;
    }
    .tag-med {
        display: inline-block;
        background: #fffbeb; color: #92400e;
        padding: 6px 16px; border-radius: 6px;
        font-size: 13px; font-weight: 600;
        border: 1px solid #fde68a;
    }
    .tag-low {
        display: inline-block;
        background: #f0fdf4; color: #166534;
        padding: 6px 16px; border-radius: 6px;
        font-size: 13px; font-weight: 600;
        border: 1px solid #bbf7d0;
    }

    /* ─── Alerts fine-tune ─── */
    .stAlert { border-radius: 8px !important; }

    /* ─── Selectbox / Inputs ─── */
    [data-baseweb="select"] { border-radius: 6px !important; }
</style>
''', unsafe_allow_html=True)


# ── Session State Init ─────────────────────────────────────────
if "hitl_decisions" not in st.session_state:
    st.session_state.hitl_decisions = {}

FEATURES = [
    "amount", "step", "isFlaggedFraud",
    "type_TRANSFER", "type_CASH_OUT", "type_PAYMENT",
    "type_CASH_IN", "type_DEBIT",
    "is_merchant_dest", "orig_zero_before", "dest_zero_before",
    "amount_log", "hour", "day",
]

# ══════════════════════════════════════════════════════════════
# Load resources (cache để không reload mỗi lần click)
# ══════════════════════════════════════════════════════════════
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_model():
    with open(os.path.join(BASE_DIR, "models", "xgboost_model.pkl"), "rb") as f:
        return pickle.load(f)

@st.cache_data
def load_samples():
    return pd.read_csv(os.path.join(BASE_DIR, "demo_samples.csv"))

@st.cache_data
def get_thresholds():
    return load_thresholds()

@st.cache_resource
def get_shap_explainer():
    """Cache SHAP TreeExplainer (fast for XGBoost)."""
    try:
        import shap
        model = load_model()
        return shap.TreeExplainer(model)
    except ImportError:
        return None

# ══════════════════════════════════════════════════════════════
# 4-system evaluation (chạy live trên sample)
# ══════════════════════════════════════════════════════════════
def run_4_systems(df, xgb_model, ml_threshold, theta_low, theta_high):
    X        = df[FEATURES]
    y        = df["is_fraud"].values
    scores   = xgb_model.predict_proba(X)[:, 1]
    rules    = apply_rules(df)

    # S1: Rule-only
    s1 = (rules == 1).astype(int)

    # S2: ML-only
    s2 = (scores >= ml_threshold).astype(int)

    # S3: Hybrid no HITL
    s3 = np.zeros(len(y), dtype=int)
    s3[rules == 1]  = 1
    s3[rules == -1] = 0
    neutral = (rules == 0)
    s3[neutral] = (scores[neutral] >= ml_threshold).astype(int)

    # S4: Hybrid + HITL
    case1 = (rules != 1) & (scores < theta_low)
    case4 = (rules == 1) & (scores > theta_high)
    auto  = case1 | case4
    hitl  = ~auto

    s4_auto = np.zeros(len(y), dtype=int)
    s4_auto[case4] = 1
    s4_final = s4_auto.copy()
    s4_final[hitl] = y[hitl]   # simulate perfect HITL

    # Routing cases
    case2 = (rules == 1) & (scores <= theta_low)
    case5 = (rules != 1) & (scores > theta_high)
    case3 = (scores >= theta_low) & (scores <= theta_high) & ~case4

    return {
        "scores" : scores,
        "rules"  : rules,
        "y"      : y,
        "s1": s1, "s2": s2, "s3": s3, "s4": s4_final,
        "auto": auto, "hitl": hitl,
        "case1": case1, "case2": case2, "case3": case3,
        "case4": case4, "case5": case5,
    }

# ══════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════
st.sidebar.title("Fraud Detection System")
st.sidebar.caption("Admin Portal | Nguyen Thi Ngoc Thao")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Transaction Inspector", "HITL Review Center", "System Settings"]
)

# Load
xgb_model                       = load_model()
df_samples                      = load_samples()
ml_threshold, theta_low, theta_high = get_thresholds()

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Dataset:** {len(df_samples):,} transactions")
st.sidebar.markdown(f"**Fraud rate:** {df_samples['is_fraud'].mean()*100:.1f}%")
st.sidebar.markdown(f"**θ_low:** `{theta_low}` · **θ_high:** `{theta_high}`")

# ══════════════════════════════════════════════════════════════
# PAGE 1 — EXPERIMENT RESULTS (chạy live)
# ══════════════════════════════════════════════════════════════
if page == "Dashboard":
    st.title("Experiment Dashboard")
    st.markdown(
        f"Live evaluation on **{len(df_samples):,} transactions** "
        f"(sampled from test set — {df_samples['is_fraud'].sum()} fraud, "
        f"{(df_samples['is_fraud']==0).sum()} legitimate)."
    )

    with st.spinner("Evaluating 4 systems..."):
        res = run_4_systems(df_samples, xgb_model, ml_threshold, theta_low, theta_high)

    y      = res["y"]
    scores = res["scores"]

    # ── Metrics cho 4 systems ──────────────────────────────────
    sys_configs = [
        ("S1: Rule-Only",      res["s1"], None,   "#95a5a6"),
        ("S2: ML-Only",        res["s2"], scores, "#3498db"),
        ("S3: Hybrid no HITL", res["s3"], scores, "#9b59b6"),
        ("S4: Hybrid + HITL",  res["s4"], scores, "#27ae60"),
    ]

    metrics_list = []
    for name, preds, proba, _ in sys_configs:
        m = get_metrics(y, preds, proba, name)
        hitl_n = res["hitl"].sum() if name == "S4: Hybrid + HITL" else 0
        m["hitl_rate_pct"] = round(hitl_n / len(y) * 100, 1)
        m["coverage_pct"]  = round((1 - hitl_n / len(y)) * 100, 1)
        m["e2e_accuracy"]  = round((preds == y).mean(), 4)
        metrics_list.append(m)

    # ── Summary cards ──────────────────────────────────────────
    cols = st.columns(4)
    for col, m, (_, _, _, color) in zip(cols, metrics_list, sys_configs):
        col.metric(
            m["system"],
            f"F1: {m['f1']:.4f}",
            f"AUC: {m['auc']}" if m["auc"] != "N/A" else "AUC: N/A"
        )

    st.markdown("---")
    col_chart, col_table = st.columns([3, 2])

    # ── Bar chart ──────────────────────────────────────────────
    with col_chart:
        st.subheader("Precision / Recall / F1 Comparison")
        names  = [m["system"] for m in metrics_list]
        x      = np.arange(len(names))
        w      = 0.25
        colors = [c for _, _, _, c in sys_configs]

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(x - w, [m["precision"] for m in metrics_list], w,
               label="Precision", color="#5dade2")
        ax.bar(x,     [m["recall"]   for m in metrics_list], w,
               label="Recall",    color="#ec7063")
        ax.bar(x + w, [m["f1"]       for m in metrics_list], w,
               label="F1-Score",  color="#58d68d")
        ax.set_xticks(x)
        ax.set_xticklabels(["S1\nRule", "S2\nML", "S3\nHybrid\n(no HITL)", "S4\nHybrid\n+HITL"])
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("Score")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        for bar_group in [x - w, x, x + w]:
            vals = ([m["precision"] for m in metrics_list] if list(bar_group) == list(x - w)
                    else [m["recall"] for m in metrics_list] if list(bar_group) == list(x)
                    else [m["f1"] for m in metrics_list])
            for xi, v in zip(bar_group, vals):
                ax.text(xi, v + 0.02, f"{v:.3f}", ha="center", fontsize=7)
        st.pyplot(fig)
        plt.close()

    # ── Full table ─────────────────────────────────────────────
    with col_table:
        st.subheader("Full Metrics Table")
        table_df = pd.DataFrame([{
            "System"       : m["system"],
            "Precision"    : f"{m['precision']:.4f}",
            "Recall"       : f"{m['recall']:.4f}",
            "F1"           : f"{m['f1']:.4f}",
            "AUC"          : f"{m['auc']:.4f}" if isinstance(m["auc"], float) else str(m["auc"]),
            "Coverage %"   : f"{m['coverage_pct']:.1f}%",
            "HITL %"       : f"{m['hitl_rate_pct']:.1f}%",
            "E2E Acc"      : f"{m['e2e_accuracy']:.4f}",
        } for m in metrics_list])
        st.dataframe(table_df, use_container_width=True, hide_index=True)

    # ── Confusion matrices ─────────────────────────────────────
    st.subheader("Confusion Matrices")
    cm_cols = st.columns(4)
    for col, (name, preds, _, color), m in zip(cm_cols, sys_configs, metrics_list):
        with col:
            cm = confusion_matrix(y, preds)
            fig, ax = plt.subplots(figsize=(3, 2.5))
            im = ax.imshow(cm, cmap="Blues")
            ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
            ax.set_xticklabels(["Legit", "Fraud"], fontsize=8)
            ax.set_yticklabels(["Legit", "Fraud"], fontsize=8)
            ax.set_xlabel("Predicted", fontsize=8)
            ax.set_ylabel("Actual", fontsize=8)
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{cm[i,j]:,}", ha="center", va="center",
                            fontsize=9, color="white" if cm[i,j] > cm.max()/2 else "black")
            ax.set_title(name.split(":")[0], fontsize=9, fontweight="bold")
            st.pyplot(fig)
            plt.close()

    # ── HITL queue detail ──────────────────────────────────────
    st.subheader("S4: HITL Queue Breakdown")
    h1, h2, h3, h4 = st.columns(4)
    hitl_mask  = res["hitl"]
    hitl_fraud = y[hitl_mask].sum()
    h1.metric("HITL Queue Size",  f"{hitl_mask.sum():,}")
    h2.metric("Fraud in Queue",   f"{hitl_fraud:,}",
              f"{hitl_fraud/max(hitl_mask.sum(),1)*100:.1f}% of queue")
    h3.metric("HITL Rate",        f"{hitl_mask.mean()*100:.1f}%")
    h4.metric("Auto-decided",     f"{res['auto'].sum():,}",
              f"{res['auto'].mean()*100:.1f}%")

    # Routing case breakdown
    case_counts = {
        "Case 1\nAuto Accept" : res["case1"].sum(),
        "Case 2\nHITL Conflict\n(Rule↑ML↓)": res["case2"].sum(),
        "Case 3\nHITL Uncertain": res["case3"].sum(),
        "Case 4\nAuto Reject"  : res["case4"].sum(),
        "Case 5\nHITL Conflict\n(Rule↓ML↑)": res["case5"].sum(),
    }
    fig, ax = plt.subplots(figsize=(10, 3))
    bars = ax.bar(case_counts.keys(), case_counts.values(),
                  color=["#27ae60","#f39c12","#e67e22","#e74c3c","#c0392b"])
    for bar, v in zip(bars, case_counts.values()):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{v:,}", ha="center", fontsize=9)
    ax.set_ylabel("Count")
    ax.set_title("Routing Case Distribution")
    ax.grid(axis="y", alpha=0.3)
    st.pyplot(fig)
    plt.close()

# ══════════════════════════════════════════════════════════════
# PAGE 2 — TRANSACTION INSPECTOR
# ══════════════════════════════════════════════════════════════
elif page == "Transaction Inspector":
    st.title("Transaction Inspector")
    st.markdown("Select a transaction from the demo set to see how each layer processes it.")

    # Filter
    col_f1, col_f2 = st.columns(2)
    filter_type = col_f1.selectbox(
        "Filter by routing",
        ["All", "AUTO_ACCEPT", "AUTO_REJECT", "HITL"]
    )
    filter_fraud = col_f2.selectbox(
        "Filter by ground truth",
        ["All", "Fraud only", "Legit only"]
    )

    df_view = df_samples.copy()
    if filter_type != "All":
        df_view = df_view[df_view["routing"] == filter_type]
    if filter_fraud == "Fraud only":
        df_view = df_view[df_view["is_fraud"] == 1]
    elif filter_fraud == "Legit only":
        df_view = df_view[df_view["is_fraud"] == 0]

    if len(df_view) == 0:
        st.warning("No transactions match the current filter.")
        st.stop()

    # Select transaction
    idx = st.selectbox(
        f"Select transaction ({len(df_view)} results):",
        range(len(df_view)),
        format_func=lambda i: (
            f"#{i} | Amount: ${df_view.iloc[i]['amount']:>12,.0f} | "
            f"Type: {df_view.iloc[i].get('type', '?'):>10} | "
            f"Ground truth: {'🔴 FRAUD' if df_view.iloc[i]['is_fraud'] else '🟢 LEGIT'} | "
            f"Routing: {df_view.iloc[i]['routing']}"
        )
    )

    row = df_view.iloc[idx]
    st.markdown("---")

    # ── Ground truth ───────────────────────────────────────────
    gt_col, _ = st.columns([1, 3])
    with gt_col:
        if row["is_fraud"]:
            st.error("🔴 Ground Truth: FRAUD")
        else:
            st.success("🟢 Ground Truth: LEGITIMATE")

    # ── Transaction info ───────────────────────────────────────
    st.subheader("Transaction Details")
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Amount",     f"${row['amount']:,.0f}")
    d2.metric("Step (hour)", f"{int(row['step'])}")
    d3.metric("Hour of day", f"{int(row['hour']):02d}:00")
    d4.metric("isFlaggedFraud", "Yes" if row["isFlaggedFraud"] else "No")

    # ── LAYER 1: Rules ─────────────────────────────────────────
    st.subheader("Layer 1 — Rule Engine")
    rule_val = int(row["rule_decision"])
    violations = []
    if row["amount"] <= 0:          violations.append("INVALID_AMOUNT")
    if row["amount"] > 10_000_000:  violations.append("EXCEED_LIMIT")
    if row["isFlaggedFraud"]:       violations.append("FLAGGED_BY_SYSTEM")

    r1c, r2c, r3c = st.columns(3)
    r1c.metric("Amount valid",   "✅ OK" if row["amount"] > 0 else "❌ FAIL")
    r2c.metric("Within limit",   "❌ EXCEED" if row["amount"] > 10_000_000 else "✅ OK")
    r3c.metric("System flag",    "🚨 YES" if row["isFlaggedFraud"] else "✅ NO")

    if rule_val == -1:
        st.success("**Rule decision:** Auto-accept (non-risky transaction type)")
    elif rule_val == 1:
        st.error(f"**Rule decision:** REJECT — {', '.join(violations) if violations else 'flagged'}")
    else:
        st.info("**Rule decision:** Neutral — forward to ML layer")

    # ── LAYER 2: ML ────────────────────────────────────────────
    st.subheader("Layer 2 — ML Model (XGBoost)")
    ml_score = float(row["ml_score"])

    # Score bar
    fig, ax = plt.subplots(figsize=(8, 1))
    ax.barh(0, 1, color="#ecf0f1", height=0.6)
    color_bar = "#e74c3c" if ml_score > theta_high else \
                "#f39c12" if ml_score > theta_low  else "#27ae60"
    ax.barh(0, ml_score, color=color_bar, height=0.6)
    ax.axvline(theta_low,  color="#f39c12", linestyle="--", lw=2,
               label=f"θ_low={theta_low}")
    ax.axvline(theta_high, color="#e74c3c", linestyle="--", lw=2,
               label=f"θ_high={theta_high}")
    ax.set_xlim(0, 1)
    ax.set_yticks([])
    ax.set_xlabel("Fraud Probability Score")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title(f"ML Score: {ml_score:.4f}", fontweight="bold")
    st.pyplot(fig)
    plt.close()

    sc1, sc2, sc3 = st.columns(3)
    sc1.metric("ML Score",  f"{ml_score:.4f}")
    sc2.metric("Zone",
               "HIGH RISK" if ml_score > theta_high else
               "GRAY ZONE" if ml_score > theta_low  else "SAFE")
    sc3.metric("vs threshold", f"threshold={ml_threshold}")

    # ── LAYER 3: Routing ───────────────────────────────────────
    st.subheader("Layer 3 — Decision & Routing")

    routing  = row["routing"]
    case     = row["routing_case"]

    case_descriptions = {
        "Case1": "Rule OK + ML confident → Auto Accept",
        "Case2": "Rule REJECT but ML low score → Conflict → HITL",
        "Case3": "ML score in gray zone → Uncertain → HITL",
        "Case4": "Rule REJECT + ML high score → Both agree → Auto Reject",
        "Case5": "Rule OK but ML high score → Conflict → HITL",
    }

    rc1, rc2 = st.columns(2)
    with rc1:
        st.markdown(f"**Routing case:** `{case}`")
        st.markdown(f"**Reason:** {case_descriptions.get(case, '')}")

    with rc2:
        if routing == "AUTO_ACCEPT":
            st.success("## ✅ AUTO ACCEPT")
        elif routing == "AUTO_REJECT":
            st.error("## ❌ AUTO REJECT")
        else:
            st.warning("## 👤 HITL — Human Review Required")

    # Correct or not
    st.markdown("---")
    if routing == "AUTO_ACCEPT":
        system_pred = 0
    elif routing == "AUTO_REJECT":
        system_pred = 1
    else:
        system_pred = int(row["is_fraud"])  # HITL = correct

    ground_truth = int(row["is_fraud"])
    if system_pred == ground_truth:
        st.success(f"✅ **System decision CORRECT** — Ground truth: {'Fraud' if ground_truth else 'Legit'}")
    else:
        st.error(f"❌ **System decision WRONG** — Predicted: {'Fraud' if system_pred else 'Legit'} | Actual: {'Fraud' if ground_truth else 'Legit'}")

# ══════════════════════════════════════════════════════════════
# PAGE 3 — HITL REVIEW QUEUE
# ══════════════════════════════════════════════════════════════
elif page == "HITL Review Center":
    st.title("HITL Review Center")
    st.markdown(
        "Review transactions routed to the HITL queue. "
        "Each case had **conflicting signals** between Rules and ML, "
        "or fell in the **ML uncertainty zone** (θ_low ≤ score ≤ θ_high)."
    )

    # ── Filter HITL cases ──────────────────────────────────────
    hitl_df = df_samples[df_samples["routing"] == "HITL"].copy().reset_index(drop=True)

    if len(hitl_df) == 0:
        st.warning("No HITL cases in the demo dataset.")
        st.stop()

    # ── Queue Overview Metrics ─────────────────────────────────
    total_hitl = len(hitl_df)
    reviewed = sum(1 for i in range(total_hitl) if i in st.session_state.hitl_decisions)
    pending = total_hitl - reviewed

    correct = 0
    if reviewed > 0:
        for idx, dec in st.session_state.hitl_decisions.items():
            if idx >= total_hitl:
                continue
            gt = bool(hitl_df.loc[idx, "is_fraud"])
            human_says_fraud = (dec["decision"] == "fraud")
            if human_says_fraud == gt:
                correct += 1
        accuracy = correct / reviewed
    else:
        accuracy = 0.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total in Queue", f"{total_hitl}")
    m2.metric("Pending", f"{pending}")
    m3.metric("Reviewed", f"{reviewed}", f"{reviewed/total_hitl*100:.0f}% done" if total_hitl else "")
    m4.metric("Human Accuracy", f"{accuracy*100:.1f}%" if reviewed > 0 else "—")

    st.progress(reviewed / total_hitl if total_hitl > 0 else 0)
    st.markdown("---")

    # ── Tabs ───────────────────────────────────────────────────
    tab_review, tab_audit, tab_dashboard = st.tabs([
        "Review Cases", "Audit Trail", "Performance Dashboard"
    ])

    # ══════════════════════════════════════════════════════════
    # TAB 1 — REVIEW CASES
    # ══════════════════════════════════════════════════════════
    with tab_review:
        fc1, fc2, fc3 = st.columns(3)
        with fc1:
            show_filter = st.selectbox(
                "Trạng thái", ["Chỉ chờ duyệt", "Tất cả hồ sơ", "Reviewed"]
            )
        with fc2:
            sort_by = st.selectbox(
                "Sort by", ["Risk Score ↓ (High First)", "Risk Score ↑ (Low First)", "Amount ↓"]
            )
        with fc3:
            case_filter = st.selectbox(
                "Alert Type", ["All", "Case2 (Rule↑ ML↓)", "Case3 (Uncertain)", "Case5 (Rule↓ ML↑)"]
            )

        # Apply filters
        display_df = hitl_df.copy()
        display_df["reviewed"] = display_df.index.map(
            lambda i: i in st.session_state.hitl_decisions
        )

        if show_filter == "Pending Only":
            display_df = display_df[~display_df["reviewed"]]
        elif show_filter == "Reviewed":
            display_df = display_df[display_df["reviewed"]]

        if case_filter != "All":
            case_map = {"Case2 (Rule↑ ML↓)": "Case2", "Case3 (Uncertain)": "Case3", "Case5 (Rule↓ ML↑)": "Case5"}
            display_df = display_df[display_df["routing_case"] == case_map.get(case_filter, "")]

        if sort_by == "Risk Score ↓ (High First)":
            display_df = display_df.sort_values("ml_score", ascending=False)
        elif sort_by == "Risk Score ↑ (Low First)":
            display_df = display_df.sort_values("ml_score", ascending=True)
        else:
            display_df = display_df.sort_values("amount", ascending=False)

        if len(display_df) == 0:
            st.info("No cases match the current filter.")
        else:
            case_idx = st.selectbox(
                f"Select case ({len(display_df)} shown):",
                display_df.index.tolist(),
                format_func=lambda i: (
                    f"{'✅' if i in st.session_state.hitl_decisions else '⏳'} "
                    f"#{i} | Điểm rủi ro: {hitl_df.loc[i, 'ml_score']:.4f} | "
                    f"${hitl_df.loc[i, 'amount']:,.0f} | {hitl_df.loc[i, 'routing_case']}"
                )
            )

            row = hitl_df.loc[case_idx]
            st.markdown("---")

            # ── Case Detail + Action Panel ─────────────────────
            detail_col, action_col = st.columns([3, 1])

            with detail_col:
                st.subheader(f"Case #{case_idx}")

                # Transaction info
                d1, d2, d3, d4 = st.columns(4)
                d1.metric("Amount", f"${row['amount']:,.0f}")
                d2.metric("Step", f"{int(row['step'])}")
                d3.metric("Hour", f"{int(row['hour']):02d}:00")
                d4.metric("System Flag", "Yes" if row["isFlaggedFraud"] else "No")

                # Rule engine
                st.markdown("**Layer 1 — Rule Engine:**")
                rc1, rc2, rc3 = st.columns(3)
                rc1.markdown(f"Amount valid: {'✅' if row['amount'] > 0 else '❌'}")
                rc2.markdown(f"Within limit: {'❌ EXCEED' if row['amount'] > 10_000_000 else '✅ OK'}")
                rc3.markdown(f"Flagged: {'🚨 YES' if row['isFlaggedFraud'] else '✅ NO'}")
                rule_label = {-1: "ACCEPT ✅", 0: "NEUTRAL ➖", 1: "REJECT ❌"}
                st.markdown(f"Rule decision: **{rule_label.get(int(row['rule_decision']), '?')}**")

                # ML Score bar
                st.markdown("**Layer 2 — ML Risk Analysis:**")
                ml_score = float(row["ml_score"])
                fig, ax = plt.subplots(figsize=(8, 0.8))
                ax.barh(0, 1, color="#ecf0f1", height=0.5)
                bar_color = "#e74c3c" if ml_score > theta_high else \
                            "#f39c12" if ml_score > theta_low else "#27ae60"
                ax.barh(0, ml_score, color=bar_color, height=0.5)
                ax.axvline(theta_low, color="#f39c12", ls="--", lw=1.5)
                ax.axvline(theta_high, color="#e74c3c", ls="--", lw=1.5)
                ax.set_xlim(0, 1)
                ax.set_yticks([])
                ax.text(theta_low, -0.35, f"θ_low={theta_low}", ha="center", fontsize=7)
                ax.text(theta_high, -0.35, f"θ_high={theta_high}", ha="center", fontsize=7)
                ax.set_title(f"ML Fraud Score: {ml_score:.4f}", fontsize=10, fontweight="bold")
                st.pyplot(fig)
                plt.close()

                # Routing explanation
                case_desc = {
                    "Case2": "⚠️ Rule=REJECT but ML score LOW → Conflict → Human review needed",
                    "Case3": "🔶 ML score in GRAY ZONE (uncertain) → Human verification needed",
                    "Case5": "⚠️ Rule=OK but ML score HIGH → Conflict → Human review needed",
                }
                st.info(f"**{row['routing_case']}** — {case_desc.get(row['routing_case'], '')}")

                # Key risk factors
                st.markdown("**Key Risk Factors:**")
                risks = []
                if row["amount"] > 1_000_000:
                    risks.append(f"High amount: ${row['amount']:,.0f}")
                if row.get("type_TRANSFER", 0) == 1:
                    risks.append("Transfer transaction (high-risk type)")
                if row.get("type_CASH_OUT", 0) == 1:
                    risks.append("Cash-out transaction (high-risk type)")
                if row.get("dest_zero_before", 0) == 1:
                    risks.append("Destination account had zero balance (newly created)")
                if row.get("orig_zero_before", 0) == 1:
                    risks.append("Origin account had zero balance")
                if ml_score > 0.5:
                    risks.append(f"High ML risk score: {ml_score:.4f}")
                if not risks:
                    risks.append("No major risk factors detected")
                for r in risks:
                    st.markdown(f"- {r}")

                # ── SHAP Explanation ───────────────────────────
                st.markdown("**XAI — Why this score? (SHAP Analysis):**")
                explainer = get_shap_explainer()
                if explainer is not None:
                    case_dict = {f: [float(row[f])] for f in FEATURES}
                    case_df = pd.DataFrame(case_dict)
                    shap_vals = explainer.shap_values(case_df)[0]

                    def get_shap_desc(f, feat_val, is_positive):
                        if f in ["amount", "amount_log"]:
                            return "Unusually large transaction amount" if is_positive else "Normal/small transaction amount"
                        if f == "type_TRANSFER":
                            return "Transfer transaction" if feat_val == 1 else "Not a transfer transaction"
                        if f == "type_CASH_OUT":
                            return "Cash-out transaction" if feat_val == 1 else "Not a cash-out transaction"
                        if f == "dest_zero_before":
                            return "Destination account is brand new (no prior transactions)" if feat_val == 1 else "Destination account has established transaction history"
                        if f == "orig_zero_before":
                            return "Origin account has no stable balance history" if feat_val == 1 else "Origin account has clear transaction history"
                        if f == "is_merchant_dest":
                            return "Transfer to merchant account" if feat_val == 1 else "Person-to-person transfer"
                        if f == "isFlaggedFraud":
                            return "Flagged by legacy system" if feat_val == 1 else "Not flagged by legacy system"
                        if f in ["step", "hour", "day"]:
                            return f"Transaction timing ({f})"
                        return f"Feature: {f}"

                    # Filter positive impacts (pushing score UP toward fraud)
                    positive_impacts = [(f, val) for f, val in zip(FEATURES, shap_vals) if val > 0]
                    total_positive = sum(val for _, val in positive_impacts)
                    
                    if total_positive > 0:
                        st.markdown("**Top factors INCREASING fraud risk:**")
                        positive_impacts.sort(key=lambda x: x[1], reverse=True)
                        
                        for f, val in positive_impacts[:3]: # Show top 3 reasons
                            pct = (val / total_positive) * 100
                            if pct < 2: continue # Ignore negligible factors
                            desc = get_shap_desc(f, row[f], True)
                            st.markdown(f"- **{desc}**: Contributes **{pct:.1f}%** to the fraud alert.")
                            st.progress(float(pct / 100.0))
                    else:
                        st.markdown("Model assessment: Low fraud risk — no significant risk factors found.")
                        
                    # Show mitigating factors
                    negative_impacts = [(f, val) for f, val in zip(FEATURES, shap_vals) if val < 0]
                    total_negative = sum(abs(val) for _, val in negative_impacts)
                    
                    if total_negative > 0 and st.checkbox("Show mitigating factors (reducing fraud risk)"):
                        negative_impacts.sort(key=lambda x: abs(x[1]), reverse=True)
                        for f, val in negative_impacts[:2]:
                            pct = (abs(val) / total_negative) * 100
                            if pct < 5: continue
                            desc = get_shap_desc(f, row[f], False)
                            st.markdown(f"  - *{desc}*: Reduces fraud risk by {pct:.1f}%")
                else:
                    st.caption("SHAP not available. Install: `pip install shap`")

            with action_col:
                st.subheader("Decision")
                if ml_score > theta_high:
                    st.markdown("<div style='padding: 10px; border-radius: 5px; background-color: #fee2e2;'><span class='tag-high'>RỦI RO CAO</span></div>", unsafe_allow_html=True)
                elif ml_score > theta_low:
                    st.markdown("<div style='padding: 10px; border-radius: 5px; background-color: #fef3c7;'><span class='tag-med'>CẦN XÁC MINH</span></div>", unsafe_allow_html=True)
                else:
                    st.markdown("<div style='padding: 10px; border-radius: 5px; background-color: #d1fae5;'><span class='tag-low'>AN TOÀN</span></div>", unsafe_allow_html=True)

                st.markdown("---")

                if case_idx in st.session_state.hitl_decisions:
                    prev = st.session_state.hitl_decisions[case_idx]
                    dec_text = "FRAUD" if prev["decision"] == "fraud" else "LEGITIMATE"
                    st.info(f"Decision: **{dec_text}**")
                    if st.button("Re-review", key=f"re_{case_idx}", use_container_width=True):
                        del st.session_state.hitl_decisions[case_idx]
                        st.rerun()
                else:
                    if st.button("Approve (Legitimate)", key=f"ap_{case_idx}",
                                 use_container_width=True, type="secondary"):
                        st.session_state.hitl_decisions[case_idx] = {
                            "decision": "legitimate",
                            "timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "ml_score": ml_score,
                            "routing_case": row["routing_case"],
                        }
                        st.rerun()

                    st.markdown("")

                    if st.button("Reject (Fraud)", key=f"rj_{case_idx}",
                                 use_container_width=True, type="primary"):
                        st.session_state.hitl_decisions[case_idx] = {
                            "decision": "fraud",
                            "timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "ml_score": ml_score,
                            "routing_case": row["routing_case"],
                        }
                        st.rerun()

                st.markdown("---")
                if st.checkbox("Reveal ground truth (Demo only)", key=f"gt_{case_idx}"):
                    if row["is_fraud"]:
                        st.error("Ground Truth: FRAUD")
                    else:
                        st.success("Ground Truth: LEGITIMATE")

    # ══════════════════════════════════════════════════════════
    # TAB 2 — AUDIT TRAIL
    # ══════════════════════════════════════════════════════════
    with tab_audit:
        if not st.session_state.hitl_decisions:
            st.info("No decisions yet. Start reviewing in the Review Cases tab.")
        else:
            st.subheader("Decision Audit Trail")
            audit_rows = []
            for idx, dec in sorted(st.session_state.hitl_decisions.items()):
                if idx >= total_hitl:
                    continue
                gt = "FRAUD" if hitl_df.loc[idx, "is_fraud"] else "LEGIT"
                human = dec["decision"].upper()
                is_correct = (human == "FRAUD" and gt == "FRAUD") or \
                             (human == "LEGITIMATE" and gt == "LEGIT")
                audit_rows.append({
                    "Case #": idx,
                    "Timestamp": dec["timestamp"],
                    "ML Score": f"{dec['ml_score']:.4f}",
                    "Routing": dec["routing_case"],
                    "Human Decision": human,
                    "Ground Truth": gt,
                    "Correct?": "✅" if is_correct else "❌",
                })
            st.dataframe(pd.DataFrame(audit_rows), use_container_width=True, hide_index=True)

            if st.button("Clear All Decisions", type="secondary"):
                st.session_state.hitl_decisions = {}
                st.rerun()

    # ══════════════════════════════════════════════════════════
    # TAB 3 — PERFORMANCE DASHBOARD
    # ══════════════════════════════════════════════════════════
    with tab_dashboard:
        if reviewed < 2:
            st.info("Review at least 2 cases to see performance metrics.")
        else:
            st.subheader("Human Reviewer Performance")

            # Collect human predictions
            y_true_h, y_pred_h = [], []
            for idx, dec in st.session_state.hitl_decisions.items():
                if idx >= total_hitl:
                    continue
                y_true_h.append(int(hitl_df.loc[idx, "is_fraud"]))
                y_pred_h.append(1 if dec["decision"] == "fraud" else 0)

            y_true_h = np.array(y_true_h)
            y_pred_h = np.array(y_pred_h)
            human_acc = (y_true_h == y_pred_h).mean()

            # Metrics row
            p1, p2, p3 = st.columns(3)
            p1.metric("Accuracy", f"{human_acc*100:.1f}%")
            n_fraud_gt = y_true_h.sum()
            n_fraud_pred = y_pred_h.sum()
            if n_fraud_gt > 0:
                human_recall = y_pred_h[y_true_h == 1].sum() / n_fraud_gt
                p2.metric("Fraud Recall", f"{human_recall*100:.1f}%")
            else:
                p2.metric("Fraud Recall", "N/A (no fraud in reviewed)")
            if n_fraud_pred > 0:
                human_prec = y_true_h[y_pred_h == 1].sum() / n_fraud_pred
                p3.metric("Fraud Precision", f"{human_prec*100:.1f}%")
            else:
                p3.metric("Fraud Precision", "N/A (none flagged)")

            # Confusion matrix
            st.markdown("---")
            st.subheader("Human Confusion Matrix")
            if len(set(y_true_h)) > 1 or len(set(y_pred_h)) > 1:
                cm = confusion_matrix(y_true_h, y_pred_h, labels=[0, 1])
                fig, ax = plt.subplots(figsize=(4, 3))
                im = ax.imshow(cm, cmap="Blues")
                ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
                ax.set_xticklabels(["Legit", "Fraud"], fontsize=9)
                ax.set_yticklabels(["Legit", "Fraud"], fontsize=9)
                ax.set_xlabel("Human Decision", fontsize=9)
                ax.set_ylabel("Ground Truth", fontsize=9)
                for i in range(2):
                    for j in range(2):
                        ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                                fontsize=14, fontweight="bold",
                                color="white" if cm[i, j] > cm.max()/2 else "black")
                ax.set_title("Human Review Results", fontsize=11, fontweight="bold")
                st.pyplot(fig)
                plt.close()

            # Simulated system F1 with this human accuracy
            st.markdown("---")
            st.subheader("Impact on System Performance")
            st.markdown(
                f"Based on your current accuracy of **{human_acc*100:.1f}%**, "
                f"here is the estimated performance of the full Hybrid+HITL system:"
            )

            # Reference values
            s2_f1_ref = 0.6091  # from experiment results
            s4_perfect_f1 = 0.9110
            # Interpolate approximate F1 based on human accuracy
            # Using linear interpolation from sensitivity data
            acc_f1_map = [
                (0.75, 0.4889), (0.80, 0.5615), (0.85, 0.6362),
                (0.90, 0.7018), (0.95, 0.8063), (1.00, 0.9110),
            ]
            est_f1 = acc_f1_map[-1][1]
            for i in range(len(acc_f1_map) - 1):
                a1, f1_ = acc_f1_map[i]
                a2, f2_ = acc_f1_map[i + 1]
                if a1 <= human_acc <= a2:
                    t = (human_acc - a1) / (a2 - a1)
                    est_f1 = f1_ + t * (f2_ - f1_)
                    break
            if human_acc < 0.75:
                est_f1 = acc_f1_map[0][1] * (human_acc / 0.75)

            sc1, sc2, sc3 = st.columns(3)
            sc1.metric("S2 ML-Only F1", f"{s2_f1_ref:.4f}")
            sc2.metric("S4 Estimated F1", f"{est_f1:.4f}",
                       f"{'+' if est_f1 > s2_f1_ref else ''}{est_f1 - s2_f1_ref:.4f} vs S2")
            sc3.metric("S4 Perfect HITL F1", f"{s4_perfect_f1:.4f}")

            if human_acc >= 0.85:
                st.success(
                    f"At {human_acc*100:.0f}% accuracy, HITL **outperforms** ML-Only (F1 {est_f1:.4f} > {s2_f1_ref:.4f}). "
                    f"The hybrid architecture is justified!"
                )
            else:
                st.warning(
                    f"At {human_acc*100:.0f}% accuracy, HITL underperforms ML-Only. "
                    f"Minimum 85% human accuracy required for break-even."
                )

# ══════════════════════════════════════════════════════════════
# PAGE 3 — TRADE-OFF ANALYSIS
# ══════════════════════════════════════════════════════════════
elif page == "System Settings":
    st.title("System Settings & Optimization")
    st.markdown(
        "The Hybrid architecture allows operators to adjust **θ_low** and **θ_high** "
        "to trade off between Accuracy, Automation, and Human Cost."
    )

    with st.spinner("Running threshold sweep..."):
        res_base = run_4_systems(
            df_samples, xgb_model, ml_threshold, theta_low, theta_high
        )
        scores = res_base["scores"]
        rules  = res_base["rules"]
        y      = res_base["y"]

        # Sweep configs
        configs = [
            ("Conservative", 0.2, 0.8),
            ("Balanced",     0.3, 0.7),
            ("Aggressive",   0.4, 0.6),
        ]

        sweep_rows = []
        for name, tl, th in configs:
            c1 = (rules != 1) & (scores < tl)
            c4 = (rules == 1) & (scores > th)
            auto = c1 | c4
            hitl = ~auto
            s4_auto  = np.zeros(len(y), dtype=int)
            s4_auto[c4] = 1
            s4_final = s4_auto.copy()
            s4_final[hitl] = y[hitl]
            sweep_rows.append({
                "Config"       : name,
                "θ_low / θ_high": f"{tl} / {th}",
                "F1"           : round(f1_score(y, s4_final, zero_division=0), 4),
                "Coverage %"   : round(auto.mean() * 100, 1),
                "HITL Rate %"  : round(hitl.mean() * 100, 1),
                "E2E Accuracy" : round((s4_final == y).mean(), 4),
                "HITL/10K"     : round(hitl.mean() * 10000),
            })

    sweep_df = pd.DataFrame(sweep_rows)

    # ── Table ──────────────────────────────────────────────────
    st.subheader("Threshold Configuration Comparison")
    st.dataframe(sweep_df, use_container_width=True, hide_index=True)

    # ── Trade-off chart ────────────────────────────────────────
    st.subheader("Trade-off: F1 vs Automation Rate vs HITL Cost")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    colors    = ["#e74c3c", "#f39c12", "#27ae60"]
    xlabels   = [r["Config"] for r in sweep_rows]

    for ax, metric, title, ylabel in [
        (axes[0], "F1",           "F1-Score",          "F1"),
        (axes[1], "Coverage %",   "Automation Rate",   "Coverage (%)"),
        (axes[2], "HITL Rate %",  "Human Review Rate", "HITL Rate (%)"),
    ]:
        vals = [r[metric] for r in sweep_rows]
        bars = ax.bar(xlabels, vals, color=colors)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + max(vals)*0.01,
                    str(v), ha="center", fontsize=10, fontweight="bold")
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # ── Key insight ────────────────────────────────────────────
    st.info(
        "**Key Insight:** There is no universally 'best' threshold — "
        "only trade-offs suited to each business context. "
        "Conservative → Higher accuracy but higher human review cost. "
        "Aggressive → Higher automation but accepts more risk. "
        "ML-Only has no such tuning knob — this is the core value of the Hybrid architecture."
    )