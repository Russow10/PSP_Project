"""
NIFTY 50 Markov-Switching First-Passage Risk — Interactive Streamlit Webapp.

Dark-mode-first, theme-adaptive UI (looks crisp in both Dark and Light modes).
Deploy directly on Streamlit Community Cloud or Hugging Face Spaces.
Run locally: `python -m streamlit run app/app.py`
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from engine import (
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

# High-contrast palette designed to pop cleanly on BOTH dark and light themes
C_HMM = "#38BDF8"      # Sky / Cobalt Blue (Primary HMM)
C_GBM = "#94A3B8"      # Cool Silver-Slate (GBM Baseline)
C_ALERT = "#F87171"    # Vibrant Coral Red (Downside Barrier / High-Vol)
C_ACCENT = "#2DD4BF"   # Bright Emerald Teal (Split Cutoff / Realised Rate)
C_GRID = "rgba(148, 163, 184, 0.20)"

st.set_page_config(
    page_title="NIFTY 50 HMM vs. GBM — First-Passage Risk Lab",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Theme-adaptive CSS using Streamlit's native CSS variables (works in Dark & Light modes)
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2.2rem; }
    div[data-testid="stMetric"] {
        background-color: var(--secondary-background-color);
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 10px;
        padding: 14px 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def apply_adaptive_layout(fig: go.Figure, title: str | None = None, height: int = 440, **extra) -> go.Figure:
    """Style Plotly figures with transparent backgrounds so Dark & Light modes both shine."""
    layout_kwargs = dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=50, r=25, t=55 if title else 30, b=45),
        xaxis=dict(gridcolor=C_GRID, zerolinecolor=C_GRID),
        yaxis=dict(gridcolor=C_GRID, zerolinecolor=C_GRID),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    if title:
        layout_kwargs["title"] = dict(text=title, x=0.0, xanchor="left")
    layout_kwargs.update(extra)
    fig.update_layout(**layout_kwargs)
    return fig


@st.cache_data(show_spinner=False)
def get_project_data() -> dict:
    root = resolve_project_root(Path(__file__).resolve().parent)
    return load_artifacts(root)


@st.cache_data(show_spinner=False)
def get_cached_oos_png(oos_df: pd.DataFrame) -> bytes:
    return render_oos_comparison_png(oos_df)


try:
    data = get_project_data()
except FileNotFoundError as exc:
    st.error(
        f"Could not find `models/inference_state.json` or `results/experiment_config.json` ({exc}). "
        "Place `app.py` and `engine.py` inside `PSP_Project/app/` (or alongside `models/` and `results/`)."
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

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "🎯 Live Forecast Studio",
        "📊 Model Comparison & Backtest",
        "📈 Interactive Graph Gallery",
        "🧭 Visual Project Explainer",
        "ℹ️ About",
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

    # Interactive Dark/Light-Adaptive Plotly Fan Chart
    fig_fan = go.Figure()
    fig_fan.add_trace(
        go.Scatter(
            x=np.concatenate([days, days[::-1]]),
            y=np.concatenate([g95, g05[::-1]]),
            fill="toself",
            fillcolor="rgba(148, 163, 184, 0.16)",
            line=dict(color="rgba(0,0,0,0)"),
            name="GBM 5%–95% Band",
        )
    )
    fig_fan.add_trace(
        go.Scatter(
            x=np.concatenate([days, days[::-1]]),
            y=np.concatenate([h95, h05[::-1]]),
            fill="toself",
            fillcolor="rgba(56, 189, 248, 0.20)",
            line=dict(color="rgba(0,0,0,0)"),
            name="HMM 5%–95% Band",
        )
    )
    fig_fan.add_trace(go.Scatter(x=days, y=g50, mode="lines", line=dict(color=C_GBM, width=2, dash="dash"), name="GBM Median"))
    fig_fan.add_trace(go.Scatter(x=days, y=h50, mode="lines", line=dict(color=C_HMM, width=2.8), name="HMM Median"))
    fig_fan.add_hline(
        y=barrier,
        line_dash="dot",
        line_color=C_ALERT,
        line_width=2.2,
        annotation_text=f"{barrier_pct*100:.1f}% Downside Barrier ({barrier:,.0f})",
        annotation_position="bottom right",
        annotation_font_color=C_ALERT,
    )
    apply_adaptive_layout(
        fig_fan,
        title=f"{horizon}-Day Forward Price Fan Chart — GBM vs. Two-State HMM (Origin: {origin_date})",
        height=460,
        xaxis_title="Forward Trading Days",
        yaxis_title="Projected NIFTY 50 Close",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, bgcolor="rgba(0,0,0,0)"),
    )
    st.plotly_chart(fig_fan, use_container_width=True, theme="streamlit")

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

    # Download Summary Section (Lazy PDF build keeps sliders fast & cloud boots snappy)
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

    dl1, dl2 = st.columns(2)
    with dl1:
        if st.button("📄 Generate PDF Report (Summary + Graphs)", use_container_width=True):
            with st.spinner("Rendering print-ready PDF with high-DPI charts..."):
                fan_png = render_fan_chart_png(s0, barrier, int(horizon), gbm_paths, hmm_paths, origin_date)
                oos_png = get_cached_oos_png(data["oos_df"]) if data["oos_df"] is not None else None
                st.session_state["pdf_bytes"] = build_pdf_report(
                    forecast_info, data["primary_eval"], fan_png=fan_png, oos_png=oos_png
                )
                st.session_state["pdf_name"] = f"nifty50_risk_report_{origin_date}.pdf"
        if "pdf_bytes" in st.session_state:
            st.download_button(
                label="⬇️ Click to Save PDF",
                data=st.session_state["pdf_bytes"],
                file_name=st.session_state["pdf_name"],
                mime="application/pdf",
                use_container_width=True,
            )
    with dl2:
        st.download_button(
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
        fig_cal.add_trace(go.Scatter(x=[0, max_lim], y=[0, max_lim], mode="lines", line=dict(color=C_GBM, dash="dash"), name="Perfect Calibration (45°)"))
        fig_cal.add_trace(
            go.Scatter(
                x=cal["mean_pred"],
                y=cal["emp_rate"],
                mode="lines+markers",
                marker=dict(size=9, color=C_HMM),
                line=dict(color=C_HMM, width=2.4),
                text=[f"n = {c} origins" for c in cal["count"]],
                name="Two-State HMM (8 Quantile Bins)",
            )
        )
        fig_cal.add_trace(
            go.Scatter(
                x=[float(oos_df["p_gbm"].mean())],
                y=[float(oos_df["realised_crossing"].mean())],
                mode="markers",
                marker=dict(size=13, symbol="diamond", color=C_ALERT),
                name="GBM Constant Forecast",
            )
        )
        apply_adaptive_layout(
            fig_cal,
            height=430,
            xaxis_title="Mean Predicted Crossing Probability",
            yaxis_title="Observed Crossing Frequency",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, bgcolor="rgba(0,0,0,0)"),
        )
        st.plotly_chart(fig_cal, use_container_width=True, theme="streamlit")

    if data["sensitivity_summary"] is not None:
        sens_df = data["sensitivity_summary"]
        st.markdown("#### Pre-Specified Sensitivity Grid (GBM vs. HMM Brier Score)")
        fig_sens = go.Figure()
        fig_sens.add_trace(go.Bar(x=sens_df["Scenario"], y=sens_df["BS (GBM)"], name="GBM Brier Score", marker_color=C_GBM))
        fig_sens.add_trace(go.Bar(x=sens_df["Scenario"], y=sens_df["BS (HMM)"], name="HMM Brier Score", marker_color=C_HMM))
        apply_adaptive_layout(
            fig_sens,
            height=380,
            barmode="group",
            yaxis_title="Brier Score (Lower is Better)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, bgcolor="rgba(0,0,0,0)"),
        )
        st.plotly_chart(fig_sens, use_container_width=True, theme="streamlit")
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
            rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.6, 0.4],
            subplot_titles=("NIFTY 50 Closing Level", "Causal Filtered High-Volatility Probability P(Z_t = 2 | r_1:t)"),
        )
        fig_reg.add_trace(go.Scatter(x=fdf["Date"], y=fdf["Close"], line=dict(color=C_HMM, width=1.6), name="NIFTY 50 Close"), row=1, col=1)
        fig_reg.add_trace(
            go.Scatter(
                x=fdf["Date"],
                y=fdf["filtered_state_2_probability"],
                fill="tozeroy",
                fillcolor="rgba(248, 113, 113, 0.28)",
                line=dict(color=C_ALERT, width=1.3),
                name="P(High-Vol)",
            ),
            row=2,
            col=1,
        )
        fig_reg.add_vline(x=cutoff, line_dash="dash", line_color=C_ACCENT, line_width=1.8)
        apply_adaptive_layout(fig_reg, height=560, hovermode="x unified", showlegend=False)
        fig_reg.update_xaxes(gridcolor=C_GRID)
        fig_reg.update_yaxes(gridcolor=C_GRID)
        st.plotly_chart(fig_reg, use_container_width=True, theme="streamlit")

    if data["oos_df"] is not None:
        oos_df = data["oos_df"]
        fig_oos = go.Figure()
        fig_oos.add_trace(
            go.Scatter(
                x=oos_df["origin_date"],
                y=oos_df["realised_crossing"] * 0.65,
                fill="tozeroy",
                fillcolor="rgba(248, 113, 113, 0.20)",
                line=dict(width=0),
                name="Realised 5% Crossing Window",
            )
        )
        fig_oos.add_trace(go.Scatter(x=oos_df["origin_date"], y=oos_df["p_gbm"], line=dict(color=C_GBM, dash="dash", width=1.8), name="GBM Baseline"))
        fig_oos.add_trace(go.Scatter(x=oos_df["origin_date"], y=oos_df["p_hmm"], line=dict(color=C_HMM, width=2.0), name="Two-State HMM"))
        apply_adaptive_layout(
            fig_oos,
            title="Out-of-Sample 20-Day 5% Downside Probabilities vs. Realised Events",
            height=420,
            yaxis_title="Predicted Probability",
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, bgcolor="rgba(0,0,0,0)"),
        )
        st.plotly_chart(fig_oos, use_container_width=True, theme="streamlit")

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
                textfont=dict(size=14),
                colorscale="Teal",
                zmin=0,
                zmax=1,
            )
        )
        apply_adaptive_layout(fig_tm, title="Fitted Markov Transition Matrix P", height=320)
        st.plotly_chart(fig_tm, use_container_width=True, theme="streamlit")


# ===========================================================================
# TAB 5: About
# ===========================================================================
with tab5:
    st.subheader("About — Subject, Project & Repository")

    # GitHub Repo Banner with theme-adaptive inline SVG GitHub logo
    st.markdown(
        """
        <div style="
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 16px;
            background-color: var(--secondary-background-color);
            border: 1px solid rgba(148, 163, 184, 0.28);
            border-radius: 12px;
            padding: 18px 22px;
            margin-bottom: 1.2rem;
        ">
            <div style="display: flex; align-items: center; gap: 16px;">
                <svg height="44" width="44" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true">
                    <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38
                    0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01
                    1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95
                    0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68
                    0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15
                    0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013
                    8.013 0 0016 8c0-4.42-3.58-8-8-8z"/>
                </svg>
                <div>
                    <div style="font-size: 1.15rem; font-weight: 700;">Russow10 / PSP_Project</div>
                    <div style="opacity: 0.8; font-size: 0.92rem;">
                        Full 8-notebook reproducible research pipeline, frozen JSON weights, 300-DPI figures &amp; report.md
                    </div>
                </div>
            </div>
            <a href="https://github.com/Russow10/PSP_Project" target="_blank" style="
                display: inline-flex;
                align-items: center;
                gap: 8px;
                background-color: #38BDF8;
                color: #0F172A;
                font-weight: 700;
                text-decoration: none;
                padding: 9px 18px;
                border-radius: 8px;
                font-size: 0.92rem;
            ">
                View on GitHub &rarr;
            </a>
        </div>
        """,
        unsafe_allow_html=True,
    )

    a1, a2 = st.columns(2)

    with a1:
        st.markdown(
            """
            #### About the Subject
            **Probability & Stochastic Processes (M.Tech Coursework)**

            This project applies core theoretical concepts from Probability & Stochastic Processes to real-world
            financial time series:
            * **Brownian Motion & Diffusion (GBM):** Modeling continuous-time price evolution via independent Gaussian log-return increments.
            * **Discrete-Time Markov Chains:** Characterizing persistent market regimes through transition probabilities $P = [p_{ij}]$ and expected sojourn times $1 / (1 - p_{ii})$.
            * **Hidden Markov Models (HMM) & Filtering:** Estimating latent states via scaled log-space Baum–Welch EM and updating beliefs sequentially via causal forward recursion $P(Z_t = j \mid r_1, \dots, r_t)$.
            * **First-Passage Time Risk:** Evaluating the stopping-time probability that a stochastic price trajectory crosses a downside barrier within a fixed horizon.
            """
        )

    with a2:
        st.markdown(
            """
            #### About the Project
            **NIFTY 50 Markov-Switching Return Dynamics & Downside First-Passage Risk**

            * **Research Question:** Does a two-state Gaussian HMM produce more accurate out-of-sample probabilities of a **5% downside closing-price barrier** being crossed within **20 trading days** than a GBM baseline?
            * **Data & Split:** 20 years of daily NIFTY 50 returns (`2006–2026`, `4,904` log returns) under a strict chronological **70% train / 30% test** split with zero look-ahead leakage.
            * **Key Result:** Reduced out-of-sample Brier loss by **24.88%** (`0.1144` vs. `0.1523`, Diebold–Mariano Newey–West HAC $t = -4.05$, $p < 0.0001$) and **26.70%** on an unseen prospective holdout (`Apr–Oct 2026`, $n = 125$).
            * **Author:** **Hariharan C K** — M.Tech in Financial Engineering, *College of Engineering, Trivandrum (CET)* ([GitHub: @Russow10](https://github.com/Russow10)).
            """
        )

    st.info(
        "**Academic Scope Disclaimer:** This project is an empirical stochastic-model comparison for M.Tech coursework. "
        "It does not constitute investment advice, trading signals, or guaranteed crash prediction."
    )

  