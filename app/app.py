"""
NIFTY 50 Markov-Switching First-Passage Risk — Interactive Streamlit Webapp.

Deploy directly on Streamlit Community Cloud or Hugging Face Spaces.
Run locally: `streamlit run app.py`
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from engine import (
    CRIMSON,
    NAVY,
    SLATE,
    TEAL,
    build_markdown_summary,
    build_pdf_report,
    evaluate_prospective_series,
    load_artifacts,
    render_fan_chart_png,
    render_oos_comparison_png,
    resolve_project_root,
    simulate_paths,
    validate_uploaded_csv,
)

st.set_page_config(
    page_title="NIFTY 50 HMM vs. GBM — First-Passage Risk Lab",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean academic styling
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 12px 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def get_project_data() -> dict:
    root = resolve_project_root(Path(__file__).resolve().parent)
    return load_artifacts(root)


try:
    data = get_project_data()
except FileNotFoundError as exc:
    st.error(
        f"Could not find `models/inference_state.json` or `results/experiment_config.json` ({exc}). "
        "Place `app.py` and `engine.py` inside your `PSP_Project` repository (or alongside `models/` and `results/`)."
    )
    st.stop()

bundle = data["inference_state"]
config = data["config"]
gbm_p = bundle["gbm_model"]
hmm_p = bundle["hmm_model"]

# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
st.sidebar.title("Forecast Controls")
st.sidebar.caption("Frozen training weights (zero retraining)")

horizon = st.sidebar.slider("Forecast Horizon (Trading Days)", min_value=5, max_value=40, value=20, step=5)
barrier_pct = st.sidebar.slider("Downside Barrier (%)", min_value=2.0, max_value=15.0, value=5.0, step=0.5) / 100.0
n_paths = st.sidebar.select_slider("Monte Carlo Paths", options=[2_000, 5_000, 10_000, 20_000], value=10_000)
seed = st.sidebar.number_input("Random Seed", min_value=0, max_value=999_999, value=int(config.get("primary_seed", 42)), step=1)

st.sidebar.divider()
st.sidebar.markdown("**Optional: Upload Unseen OHLC CSV**")
uploaded_file = st.sidebar.file_uploader(
    "Upload post-cutoff CSV (extra columns dropped automatically)",
    type=["csv"],
)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("NIFTY 50 Markov-Switching First-Passage Risk")
st.caption(
    "Interactive probabilistic comparison between a **Two-State Gaussian Hidden Markov Model (HMM)** "
    "and **Geometric Brownian Motion (GBM)** using strict causal forward filtering."
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🎯 Live Forecast Studio",
        "📊 Model Comparison & Backtest",
        "📈 Interactive Graph Gallery",
        "🧭 Visual Project Explainer",
    ]
)

# ===========================================================================
# TAB 1: Live Forecast Studio + PDF & Markdown Download
# ===========================================================================
with tab1:
    origin_date = str(bundle["last_date"])
    s0 = float(bundle["last_close"])
    p_low = float(bundle["last_filtered_probs"][0])
    p_high = float(bundle["last_filtered_probs"][1])
    uploaded_fc_df = None
    uploaded_metrics = None

    if uploaded_file is not None:
        try:
            raw_up = pd.read_csv(uploaded_file)
            clean_up, dropped_cols = validate_uploaded_csv(
                raw_up,
                required_cols=list(bundle["required_columns"]),
                last_main_date=pd.Timestamp(bundle["last_date"]),
            )
            if dropped_cols:
                st.info(f"Schema cleanup: automatically dropped extra columns `{dropped_cols}`.")
            with st.spinner("Updating causal HMM filter & running prospective backtest on uploaded CSV..."):
                uploaded_fc_df, uploaded_metrics = evaluate_prospective_series(
                    clean_up, bundle, horizon=horizon, barrier_pct=barrier_pct, n_paths=min(n_paths, 5_000), seed=int(seed)
                )
            origin_date = str(uploaded_metrics["latest_date"])
            s0 = float(uploaded_metrics["latest_close"])
            p_low = float(uploaded_metrics["latest_p_low"])
            p_high = float(uploaded_metrics["latest_p_high"])
            st.success(
                f"Loaded **{len(clean_up):,}** unseen trading days through **{origin_date}** "
                f"(bridged seamlessly from `{bundle['last_date']}`)."
            )
        except Exception as err:
            st.error(f"Uploaded CSV validation failed: {err}")

    barrier = (1.0 - barrier_pct) * s0
    gbm_paths, hmm_paths = simulate_paths(s0, p_low, gbm_p, hmm_p, horizon=horizon, n_paths=int(n_paths), seed=int(seed))

    p_gbm = float(np.mean(np.min(gbm_paths[:, 1:], axis=1) <= barrier))
    p_hmm = float(np.mean(np.min(hmm_paths[:, 1:], axis=1) <= barrier))
    se_gbm = float(np.sqrt(p_gbm * (1.0 - p_gbm) / n_paths))
    se_hmm = float(np.sqrt(p_hmm * (1.0 - p_hmm) / n_paths))

    days = np.arange(horizon + 1)
    g05, g50, g95 = np.percentile(gbm_paths, [5, 50, 95], axis=0)
    h05, h50, h95 = np.percentile(hmm_paths, [5, 50, 95], axis=0)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Origin Close (S₀)", f"{s0:,.2f}", delta=f"Date: {origin_date}", delta_color="off")
    c2.metric("Live Causal Regime", f"{p_high*100:.1f}% High-Vol", delta=f"{p_low*100:.1f}% Low-Vol", delta_color="off")
    c3.metric("GBM Crossing Prob", f"{p_gbm*100:.2f}%", delta=f"± {se_gbm*100:.2f}% MC SE", delta_color="off")
    c4.metric(
        "HMM Crossing Prob",
        f"{p_hmm*100:.2f}%",
        delta=f"{(p_hmm - p_gbm)*100:+.2f} pp vs GBM",
        delta_color="inverse",
    )

    # Interactive Plotly Fan Chart
    fig_fan = go.Figure()
    fig_fan.add_trace(
        go.Scatter(
            x=np.concatenate([days, days[::-1]]),
            y=np.concatenate([g95, g05[::-1]]),
            fill="toself",
            fillcolor="rgba(93, 109, 126, 0.16)",
            line=dict(color="rgba(255,255,255,0)"),
            name="GBM 5%–95% Band",
        )
    )
    fig_fan.add_trace(
        go.Scatter(
            x=np.concatenate([days, days[::-1]]),
            y=np.concatenate([h95, h05[::-1]]),
            fill="toself",
            fillcolor="rgba(27, 54, 93, 0.20)",
            line=dict(color="rgba(255,255,255,0)"),
            name="HMM 5%–95% Band",
        )
    )
    fig_fan.add_trace(go.Scatter(x=days, y=g50, mode="lines", line=dict(color=SLATE, width=2, dash="dash"), name="GBM Median"))
    fig_fan.add_trace(go.Scatter(x=days, y=h50, mode="lines", line=dict(color=NAVY, width=2.8), name="HMM Median"))
    fig_fan.add_hline(
        y=barrier,
        line_dash="dot",
        line_color=CRIMSON,
        line_width=2,
        annotation_text=f"{barrier_pct*100:.1f}% Downside Barrier ({barrier:,.0f})",
        annotation_position="bottom right",
    )
    fig_fan.update_layout(
        title=f"{horizon}-Day Forward Price Fan Chart — GBM vs. Two-State HMM (Origin: {origin_date})",
        xaxis_title="Forward Trading Days",
        yaxis_title="Projected NIFTY 50 Close",
        hovermode="x unified",
        template="plotly_white",
        height=460,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_fan, use_container_width=True)

    # If user uploaded a multi-week CSV, show live prospective scoring
    if uploaded_fc_df is not None and uploaded_metrics and uploaded_metrics["n_eligible"] > 0:
        st.subheader("Uploaded CSV — Prospective Backtest Score")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Eligible Origins", f"{uploaded_metrics['n_eligible']:,}")
        m2.metric("Realised Crossing Rate", f"{uploaded_metrics['event_rate']*100:.2f}%")
        m3.metric("GBM Brier Score", f"{uploaded_metrics['bs_gbm']:.5f}")
        m4.metric(
            "HMM Brier Score",
            f"{uploaded_metrics['bs_hmm']:.5f}",
            delta=f"{uploaded_metrics['brier_skill_pct']:+.2f}% skill",
        )

    # Download Summary Section (PDF + Markdown)
    st.divider()
    st.subheader("Download Executive Summary Report")
    forecast_info = {
        "origin_date": origin_date,
        "s0": s0,
        "horizon": int(horizon),
        "barrier_pct": float(barrier_pct),
        "barrier": float(barrier),
        "n_paths": int(n_paths),
        "seed": int(seed),
        "p_low": p_low,
        "p_high": p_high,
        "p_gbm": p_gbm,
        "p_hmm": p_hmm,
        "se_gbm": se_gbm,
        "se_hmm": se_hmm,
        "gbm_p05": float(g05[-1]),
        "gbm_p95": float(g95[-1]),
        "hmm_p05": float(h05[-1]),
        "hmm_p95": float(h95[-1]),
    }

    md_bytes = build_markdown_summary(forecast_info, data["primary_eval"], data["prospective_eval"]).encode("utf-8")
    fan_png = render_fan_chart_png(s0, barrier, int(horizon), gbm_paths, hmm_paths, origin_date)
    oos_png = render_oos_comparison_png(data["oos_df"]) if data["oos_df"] is not None else None
    pdf_bytes = build_pdf_report(forecast_info, data["primary_eval"], fan_png=fan_png, oos_png=oos_png)

    dl1, dl2 = st.columns(2)
    dl1.download_button(
        label="📄 Download PDF Report (Summary + Graphs)",
        data=pdf_bytes,
        file_name=f"nifty50_risk_report_{origin_date}.pdf",
        mime="application/pdf",
        use_container_width=True,
    )
    dl2.download_button(
        label="📝 Download Markdown Summary (.md)",
        data=md_bytes,
        file_name=f"nifty50_risk_summary_{origin_date}.md",
        mime="text/markdown",
        use_container_width=True,
    )

# ===========================================================================
# TAB 2: Model Comparison & Backtest
# ===========================================================================
with tab2:
    st.subheader("Out-of-Sample & Prospective Holdout Performance")
    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("#### Primary Test Window (2020–2026)")
        if data["primary_eval"] is not None:
            st.dataframe(data["primary_eval"], use_container_width=True, hide_index=True)
    with col_right:
        st.markdown("#### Prospective Unseen Holdout")
        if data["prospective_eval"] is not None:
            st.dataframe(data["prospective_eval"], use_container_width=True, hide_index=True)
        else:
            st.info("Run Notebook 07 to populate `results/prospective_evaluation.csv`.")

    if data["oos_df"] is not None:
        oos_df = data["oos_df"]
        st.markdown("#### Interactive Calibration (Reliability) Diagram")
        bins = pd.qcut(oos_df["p_hmm"], q=8, duplicates="drop")
        cal = oos_df.groupby(bins, observed=False).agg(
            mean_pred=("p_hmm", "mean"),
            emp_rate=("realised_crossing", "mean"),
            count=("realised_crossing", "size"),
        )
        max_lim = max(0.55, float(cal["mean_pred"].max()) * 1.15, float(oos_df["p_gbm"].mean()) * 1.2)
        fig_cal = go.Figure()
        fig_cal.add_trace(go.Scatter(x=[0, max_lim], y=[0, max_lim], mode="lines", line=dict(color=SLATE, dash="dash"), name="Perfect Calibration (45°)"))
        fig_cal.add_trace(
            go.Scatter(
                x=cal["mean_pred"],
                y=cal["emp_rate"],
                mode="lines+markers",
                marker=dict(size=9, color=NAVY),
                line=dict(color=NAVY, width=2.2),
                text=[f"n = {c} origins" for c in cal["count"]],
                name="Two-State HMM (8 Quantile Bins)",
            )
        )
        fig_cal.add_trace(
            go.Scatter(
                x=[float(oos_df["p_gbm"].mean())],
                y=[float(oos_df["realised_crossing"].mean())],
                mode="markers",
                marker=dict(size=13, symbol="diamond", color=CRIMSON),
                name="GBM Constant Forecast",
            )
        )
        fig_cal.update_layout(
            xaxis_title="Mean Predicted Crossing Probability",
            yaxis_title="Observed Crossing Frequency",
            template="plotly_white",
            height=430,
        )
        st.plotly_chart(fig_cal, use_container_width=True)

    if data["sensitivity_summary"] is not None:
        sens_df = data["sensitivity_summary"]
        st.markdown("#### Pre-Specified Sensitivity Grid (GBM vs. HMM Brier Score)")
        fig_sens = go.Figure()
        fig_sens.add_trace(go.Bar(x=sens_df["Scenario"], y=sens_df["BS (GBM)"], name="GBM Brier Score", marker_color=SLATE))
        fig_sens.add_trace(go.Bar(x=sens_df["Scenario"], y=sens_df["BS (HMM)"], name="HMM Brier Score", marker_color=NAVY))
        fig_sens.update_layout(barmode="group", yaxis_title="Brier Score (Lower is Better)", template="plotly_white", height=380)
        st.plotly_chart(fig_sens, use_container_width=True)
        st.dataframe(sens_df, use_container_width=True, hide_index=True)

# ===========================================================================
# TAB 3: Interactive Graph Gallery
# ===========================================================================
with tab3:
    st.subheader("Interactive Regime, Volatility & Forecast Explorer")

    if data["filtered_df"] is not None:
        fdf = data["filtered_df"].copy()
        cutoff = pd.Timestamp(config["test_start"])

        fig_reg = make_subplots(
            rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07, row_heights=[0.6, 0.4],
            subplot_titles=("NIFTY 50 Closing Level", "Causal Filtered High-Volatility Probability P(Z_t = 2 | r_1:t)"),
        )
        fig_reg.add_trace(go.Scatter(x=fdf["Date"], y=fdf["Close"], line=dict(color=NAVY, width=1.5), name="NIFTY 50 Close"), row=1, col=1)
        fig_reg.add_trace(
            go.Scatter(
                x=fdf["Date"],
                y=fdf["filtered_state_2_probability"],
                fill="tozeroy",
                fillcolor="rgba(192, 57, 43, 0.25)",
                line=dict(color=CRIMSON, width=1.2),
                name="P(High-Vol)",
            ),
            row=2,
            col=1,
        )
        fig_reg.add_vline(x=cutoff, line_dash="dash", line_color=TEAL, line_width=1.6)
        fig_reg.update_layout(height=560, template="plotly_white", hovermode="x unified", showlegend=False)
        st.plotly_chart(fig_reg, use_container_width=True)

    if data["oos_df"] is not None:
        oos_df = data["oos_df"]
        fig_oos = go.Figure()
        fig_oos.add_trace(
            go.Scatter(
                x=oos_df["origin_date"],
                y=oos_df["realised_crossing"] * 0.65,
                fill="tozeroy",
                fillcolor="rgba(192, 57, 43, 0.14)",
                line=dict(width=0),
                name="Realised 5% Crossing Window",
            )
        )
        fig_oos.add_trace(go.Scatter(x=oos_df["origin_date"], y=oos_df["p_gbm"], line=dict(color=SLATE, dash="dash", width=1.8), name="GBM Baseline"))
        fig_oos.add_trace(go.Scatter(x=oos_df["origin_date"], y=oos_df["p_hmm"], line=dict(color=NAVY, width=1.8), name="Two-State HMM"))
        fig_oos.update_layout(
            title="Out-of-Sample 20-Day 5% Downside Probabilities vs. Realised Events",
            yaxis_title="Predicted Probability",
            template="plotly_white",
            hovermode="x unified",
            height=420,
        )
        st.plotly_chart(fig_oos, use_container_width=True)

# ===========================================================================
# TAB 4: Visual Project Explainer
# ===========================================================================
with tab4:
    st.subheader("How the Stochastic Models Work")
    e1, e2 = st.columns(2)
    with e1:
        st.markdown(
            """
            #### 1. Geometric Brownian Motion (GBM Baseline)
            Assumes daily close-to-close log returns are i.i.d. Gaussian with a single constant mean and volatility:
            $$r_t = m_d + s_d \\varepsilon_t, \\qquad \\varepsilon_t \\sim \\mathcal{N}(0, 1)$$
            Because GBM averages calm years and crisis shocks (2008, March 2020) into one static variance, it predicts a nearly constant downside crossing probability every day.
            """
        )
    with e2:
        st.markdown(
            """
            #### 2. Two-State Gaussian HMM (Regime-Switching)
            Introduces a latent Markov chain $Z_t \\in \\{1, 2\\}$ switching between a **Lower-Volatility** regime and a **Higher-Volatility** regime:
            $$r_t \\mid (Z_t = j) \\sim \\mathcal{N}(m_j, s_j^2), \\qquad P(Z_t = j \\mid Z_{t-1} = i) = p_{ij}$$
            At each test day $t$, regime probabilities $P(Z_t = j \\mid r_1, \\dots, r_t)$ are updated strictly via **causal forward filtering** (zero future look-ahead).
            """
        )

    st.divider()
    st.markdown("#### Fitted Regime Parameters & Transition Matrix")
    r1, r2 = st.columns([1.2, 1.0])
    with r1:
        if data["hmm_regime"] is not None:
            st.dataframe(data["hmm_regime"], use_container_width=True, hide_index=True)
        if data["desc_stats"] is not None:
            st.markdown("#### Train vs. Test Volatility Shift (Why HMM Wins)")
            st.dataframe(
                data["desc_stats"][["Sample", "Start", "End", "Ann. Vol (%)", "Excess Kurtosis", "Segment Max DD (%)"]],
                use_container_width=True,
                hide_index=True,
            )
    with r2:
        P = np.asarray(hmm_p["trans_mat"], dtype=float)
        fig_tm = go.Figure(
            data=go.Heatmap(
                z=P,
                x=["To State 1 (Low-Vol)", "To State 2 (High-Vol)"],
                y=["From State 1 (Low-Vol)", "From State 2 (High-Vol)"],
                text=np.round(P, 4),
                texttemplate="%{text}",
                colorscale="Blues",
                zmin=0,
                zmax=1,
            )
        )
        fig_tm.update_layout(title="Fitted Markov Transition Matrix P", height=320, template="plotly_white")
        st.plotly_chart(fig_tm, use_container_width=True)