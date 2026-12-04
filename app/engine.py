"""
Core stochastic inference, CSV schema validation, and PDF/Markdown report
generation engine for the NIFTY 50 Markov-Switching First-Passage Risk webapp.
"""
from __future__ import annotations

import io
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logsumexp

# Cohesive academic palette
NAVY = "#1B365D"
CRIMSON = "#C0392B"
TEAL = "#0E7C7B"
SLATE = "#5D6D7E"


def resolve_project_root(start_dir: Path | None = None) -> Path:
    """Locate the PSP_Project root containing `models/` and `results/`."""
    base = (start_dir or Path(__file__).resolve().parent)
    for candidate in (base, base.parent, Path.cwd(), Path.cwd().parent):
        if (candidate / "models" / "inference_state.json").exists():
            return candidate
    return base


def load_artifacts(root: Path) -> dict[str, Any]:
    """Load frozen model weights and precomputed result CSVs from PSP_Project."""
    models_dir = root / "models"
    results_dir = root / "results"
    data_dir = root / "data"

    with (models_dir / "inference_state.json").open("r", encoding="utf-8") as fh:
        inference_state = json.load(fh)
    with (results_dir / "experiment_config.json").open("r", encoding="utf-8") as fh:
        config = json.load(fh)

    def _safe_csv(path: Path, parse_dates: list[str] | None = None) -> pd.DataFrame | None:
        if not path.exists():
            return None
        return pd.read_csv(path, parse_dates=parse_dates or [])

    return {
        "root": root,
        "inference_state": inference_state,
        "config": config,
        "clean_df": _safe_csv(data_dir / "nifty50_clean.csv", ["Date"]),
        "filtered_df": _safe_csv(results_dir / "filtered_state_probs.csv", ["Date"]),
        "oos_df": _safe_csv(results_dir / "oos_first_passage_forecasts.csv", ["origin_date"]),
        "primary_eval": _safe_csv(results_dir / "primary_oos_evaluation.csv"),
        "sensitivity_summary": _safe_csv(results_dir / "sensitivity_summary.csv"),
        "prospective_eval": _safe_csv(results_dir / "prospective_evaluation.csv"),
        "prospective_fc": _safe_csv(results_dir / "prospective_forecasts.csv", ["origin_date"]),
        "desc_stats": _safe_csv(results_dir / "descriptive_statistics.csv"),
        "hmm_regime": _safe_csv(results_dir / "hmm_regime_summary.csv"),
        "gbm_summary": _safe_csv(results_dir / "gbm_training_summary.csv"),
    }


def validate_uploaded_csv(
    raw_df: pd.DataFrame,
    required_cols: list[str],
    last_main_date: pd.Timestamp,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Validate an uploaded post-cutoff OHLC CSV, automatically drop extra columns,
    and enforce date/OHLC integrity checks.
    """
    df = raw_df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Found: {list(df.columns)}")

    dropped = [c for c in df.columns if c not in required_cols]
    df = df[required_cols].copy()

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", format="mixed").dt.normalize()
    df = df.dropna(subset=["Date"]).drop_duplicates(subset=["Date"], keep="last")
    df = df.sort_values("Date").reset_index(drop=True)
    df = df[df["Date"] > last_main_date].copy().reset_index(drop=True)

    price_cols = ["Open", "High", "Low", "Close"]
    for col in price_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if df[price_cols].isna().any().any():
        raise ValueError("Uploaded CSV contains missing or non-numeric OHLC values.")
    if (df[price_cols] <= 0).any().any() or not np.isfinite(df[price_cols].to_numpy()).all():
        raise ValueError("Uploaded CSV contains non-positive or non-finite prices.")

    ohlc_bad = int(
        (
            (df["High"] < df[["Open", "Close"]].max(axis=1))
            | (df["Low"] > df[["Open", "Close"]].min(axis=1))
            | (df["High"] < df["Low"])
        ).sum()
    )
    if ohlc_bad > 0:
        raise ValueError(f"Uploaded CSV has {ohlc_bad} OHLC inequality violations.")
    if len(df) == 0:
        raise ValueError(f"No trading dates found strictly after {last_main_date.strftime('%Y-%m-%d')}.")

    return df, dropped


def log_gaussian_pdf(x: np.ndarray, means: np.ndarray, stds: np.ndarray) -> np.ndarray:
    var = np.maximum(stds ** 2, 1e-12)
    return -0.5 * (np.log(2.0 * np.pi * var)[None, :] + ((x[:, None] - means[None, :]) ** 2) / var[None, :])


def forward_filter_continue(
    returns: np.ndarray,
    trans_mat: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
    init_prev_filtered: np.ndarray,
) -> np.ndarray:
    """Continue strict causal forward filtering from `init_prev_filtered`."""
    n_obs = len(returns)
    n_states = len(means)
    log_emit = log_gaussian_pdf(returns, means, stds)
    log_A = np.log(np.clip(trans_mat, 1e-300, 1.0))

    log_alpha = np.empty((n_obs, n_states), dtype=float)
    prev_log = np.log(np.clip(init_prev_filtered, 1e-300, 1.0))
    prior_log = logsumexp(prev_log[:, None] + log_A, axis=0)

    unnorm_0 = prior_log + log_emit[0]
    log_alpha[0] = unnorm_0 - float(logsumexp(unnorm_0))

    for t in range(1, n_obs):
        pred_log = logsumexp(log_alpha[t - 1][:, None] + log_A, axis=0)
        unnorm_t = pred_log + log_emit[t]
        log_alpha[t] = unnorm_t - float(logsumexp(unnorm_t))

    return np.exp(log_alpha)


def simulate_paths(
    s0: float,
    p1_t: float,
    gbm_p: dict[str, Any],
    hmm_p: dict[str, Any],
    horizon: int,
    n_paths: int,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate paired GBM and 2-state HMM forward closing paths from `s0`."""
    rng = np.random.default_rng(seed)
    m_gbm = float(gbm_p["m_d"])
    s_gbm = float(gbm_p["s_d_sample"])

    P = np.asarray(hmm_p["trans_mat"], dtype=float)
    means = np.asarray(hmm_p["means"], dtype=float)
    stds = np.asarray(hmm_p["stds"], dtype=float)

    gbm_r = rng.normal(loc=m_gbm, scale=s_gbm, size=(n_paths, horizon))
    gbm_paths = np.column_stack([np.full(n_paths, s0), s0 * np.exp(np.cumsum(gbm_r, axis=1))])

    state = (rng.random(n_paths) >= np.clip(p1_t, 0.0, 1.0)).astype(np.int8)
    hmm_r = np.empty((n_paths, horizon), dtype=float)
    z_norm = rng.standard_normal(size=(n_paths, horizon))
    u_trans = rng.random(size=(n_paths, horizon))
    for h in range(horizon):
        p_to_0 = np.where(state == 0, P[0, 0], P[1, 0])
        state = (u_trans[:, h] >= p_to_0).astype(np.int8)
        hmm_r[:, h] = means[state] + stds[state] * z_norm[:, h]
    hmm_paths = np.column_stack([np.full(n_paths, s0), s0 * np.exp(np.cumsum(hmm_r, axis=1))])
    return gbm_paths, hmm_paths


def evaluate_prospective_series(
    prosp_df: pd.DataFrame,
    bundle: dict[str, Any],
    horizon: int,
    barrier_pct: float,
    n_paths: int,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run causal filtering + paired Monte Carlo backtest on an unseen post-cutoff DataFrame."""
    prev_closes = np.concatenate([[float(bundle["last_close"])], prosp_df["Close"].to_numpy(dtype=float)[:-1]])
    returns = np.log(prosp_df["Close"].to_numpy(dtype=float) / prev_closes)

    hmm_p = bundle["hmm_model"]
    gbm_p = bundle["gbm_model"]
    filt = forward_filter_continue(
        returns=returns,
        trans_mat=np.asarray(hmm_p["trans_mat"], dtype=float),
        means=np.asarray(hmm_p["means"], dtype=float),
        stds=np.asarray(hmm_p["stds"], dtype=float),
        init_prev_filtered=np.asarray(bundle["last_filtered_probs"], dtype=float),
    )

    df_out = prosp_df.copy()
    df_out["log_return"] = returns
    df_out["p_low_vol"] = filt[:, 0]
    df_out["p_high_vol"] = filt[:, 1]

    n_elig = max(0, len(df_out) - horizon)
    closes = df_out["Close"].to_numpy(dtype=float)
    dates_str = df_out["Date"].dt.strftime("%Y-%m-%d").to_numpy()
    rng = np.random.default_rng(seed)

    rows = []
    for idx in range(n_elig):
        s0 = float(closes[idx])
        barrier = (1.0 - barrier_pct) * s0
        realised = int(np.min(closes[idx + 1 : idx + horizon + 1]) <= barrier)
        g_paths, h_paths = simulate_paths(
            s0, float(filt[idx, 0]), gbm_p, hmm_p, horizon, n_paths, seed=int(rng.integers(0, 1_000_000))
        )
        p_g = float(np.mean(np.min(g_paths[:, 1:], axis=1) <= barrier))
        p_h = float(np.mean(np.min(h_paths[:, 1:], axis=1) <= barrier))
        rows.append(
            {
                "origin_date": dates_str[idx],
                "start_close": s0,
                "p_low_vol": float(filt[idx, 0]),
                "p_high_vol": float(filt[idx, 1]),
                "p_gbm": p_g,
                "p_hmm": p_h,
                "realised_crossing": realised,
            }
        )

    fc_df = pd.DataFrame(rows)
    metrics: dict[str, Any] = {
        "n_days": len(df_out),
        "n_eligible": n_elig,
        "latest_date": dates_str[-1],
        "latest_close": float(closes[-1]),
        "latest_p_low": float(filt[-1, 0]),
        "latest_p_high": float(filt[-1, 1]),
    }

    if n_elig > 0:
        y = fc_df["realised_crossing"].to_numpy(dtype=float)
        pg = fc_df["p_gbm"].to_numpy(dtype=float)
        ph = fc_df["p_hmm"].to_numpy(dtype=float)
        bs_g = float(np.mean((pg - y) ** 2))
        bs_h = float(np.mean((ph - y) ** 2))
        eps = 1e-6
        ll_g = float(-np.mean(y * np.log(np.clip(pg, eps, 1 - eps)) + (1 - y) * np.log(np.clip(1 - pg, eps, 1 - eps))))
        ll_h = float(-np.mean(y * np.log(np.clip(ph, eps, 1 - eps)) + (1 - y) * np.log(np.clip(1 - ph, eps, 1 - eps))))
        metrics.update(
            {
                "event_rate": float(np.mean(y)),
                "bs_gbm": bs_g,
                "bs_hmm": bs_h,
                "brier_skill_pct": float(100.0 * (1.0 - bs_h / bs_g)) if bs_g > 0 else 0.0,
                "ll_gbm": ll_g,
                "ll_hmm": ll_h,
            }
        )

    return fc_df, metrics


def render_fan_chart_png(
    s0: float,
    barrier: float,
    horizon: int,
    gbm_paths: np.ndarray,
    hmm_paths: np.ndarray,
    origin_label: str,
) -> bytes:
    """Render a crisp 300-DPI matplotlib fan chart PNG for PDF embedding."""
    days = np.arange(horizon + 1)
    g05, g50, g95 = np.percentile(gbm_paths, [5, 50, 95], axis=0)
    h05, h50, h95 = np.percentile(hmm_paths, [5, 50, 95], axis=0)

    fig, ax = plt.subplots(figsize=(8.2, 4.0), dpi=200)
    ax.fill_between(days, g05, g95, color=SLATE, alpha=0.18, label="GBM 5%–95% Band")
    ax.fill_between(days, h05, h95, color=NAVY, alpha=0.22, label="HMM 5%–95% Band")
    ax.plot(days, g50, color=SLATE, linestyle="--", lw=1.6, label="GBM Median")
    ax.plot(days, h50, color=NAVY, lw=2.0, label="HMM Median")
    ax.axhline(barrier, color=CRIMSON, linestyle=":", lw=1.8, label=f"Downside Barrier ({barrier:,.0f})")

    ax.set_title(f"NIFTY 50 {horizon}-Day Forward Fan Chart (Origin: {origin_label}, S0 = {s0:,.1f})", fontweight="bold")
    ax.set_xlabel("Forward Trading Days")
    ax.set_ylabel("Projected NIFTY 50 Close")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.legend(loc="lower left", fontsize=8.5)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def render_oos_comparison_png(oos_df: pd.DataFrame) -> bytes:
    """Render a compact 300-DPI OOS probability comparison PNG for PDF embedding."""
    dates = pd.to_datetime(oos_df["origin_date"])
    realised = oos_df["realised_crossing"].to_numpy() == 1

    fig, ax = plt.subplots(figsize=(8.2, 3.6), dpi=200)
    ax.fill_between(dates, 0.0, 1.0, where=realised, color=CRIMSON, alpha=0.14, label="Realised 5% Crossing")
    ax.plot(dates, oos_df["p_gbm"], color=SLATE, linestyle="--", lw=1.4, label="GBM Baseline")
    ax.plot(dates, oos_df["p_hmm"], color=NAVY, lw=1.3, label="Two-State HMM")
    ax.set_ylim(-0.02, max(0.70, float(oos_df["p_hmm"].max()) * 1.12))
    ax.set_title("Out-of-Sample 20-Day 5% Downside Probabilities: GBM vs. Two-State HMM", fontweight="bold")
    ax.set_ylabel("Predicted Crossing Probability")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def build_markdown_summary(
    forecast_info: dict[str, Any],
    primary_eval: pd.DataFrame | None,
    prospective_eval: pd.DataFrame | None,
) -> str:
    """Build a clean, downloadable Markdown report summarizing live forecast & backtest results."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")

    def _df_md(df: pd.DataFrame | None) -> str:
        if df is None or df.empty:
            return "_Not available._"
        cols = [str(c) for c in df.columns]
        hdr = "| " + " | ".join(cols) + " |"
        sep = "| " + " | ".join(["---"] * len(cols)) + " |"
        body = ["| " + " | ".join(str(v).replace("|", "\\|") for v in r) + " |" for r in df.itertuples(index=False, name=None)]
        return "\n".join([hdr, sep, *body])

    md_text = f"""# NIFTY 50 Downside First-Passage Risk — Executive Summary Report

*Generated on {ts} from frozen training weights (`models/inference_state.json`).*

---

## 1. Live Forecast Snapshot

| Parameter / Metric | Value |
| --- | --- |
| Forecast Origin Date | {forecast_info['origin_date']} |
| Starting NIFTY 50 Close ($S_0$) | {forecast_info['s0']:,.2f} |
| Forecast Horizon / Downside Barrier | {forecast_info['horizon']} trading days / {forecast_info['barrier_pct']*100:.1f}% ({forecast_info['barrier']:,.2f}) |
| Monte Carlo Paths / Seed | {forecast_info['n_paths']:,} / {forecast_info['seed']} |
| Causal Filtered Regime | P(Low-Vol) = {forecast_info['p_low']*100:.1f}% \\| P(High-Vol) = {forecast_info['p_high']*100:.1f}% |
| **GBM Crossing Probability** | **{forecast_info['p_gbm']*100:.2f}%** (± {forecast_info['se_gbm']*100:.2f}%) |
| **Two-State HMM Crossing Probability** | **{forecast_info['p_hmm']*100:.2f}%** (± {forecast_info['se_hmm']*100:.2f}%) |
| GBM 5th–95th Terminal Range | [{forecast_info['gbm_p05']:,.0f}, {forecast_info['gbm_p95']:,.0f}] |
| HMM 5th–95th Terminal Range | [{forecast_info['hmm_p05']:,.0f}, {forecast_info['hmm_p95']:,.0f}] |

## 2. Primary Out-of-Sample Benchmark (2020–2026)

{_df_md(primary_eval)}

## 3. Prospective Unseen Holdout Benchmark

{_df_md(prospective_eval)}

## 4. Key Takeaway

A constant-volatility GBM averages tranquil and crisis periods into a single static variance, systematically overpredicting downside risk during calmer market regimes. The two-state Gaussian HMM updates regime probabilities causally via forward filtering, adapting downside crossing probabilities in real time without look-ahead bias.
"""
    return md_text.strip() + "\n"


def build_pdf_report(
    forecast_info: dict[str, Any],
    primary_eval: pd.DataFrame | None,
    fan_png: bytes,
    oos_png: bytes | None = None,
) -> bytes:
    """Generate a clean, portable PDF summary report with embedded charts using fpdf2."""
    from fpdf import FPDF

    def _ascii_safe(text: str) -> str:
        return (
            str(text)
            .replace("—", "-")
            .replace("–", "-")
            .replace("±", "+/-")
            .replace("≥", ">=")
            .replace("≤", "<=")
            .encode("latin-1", "replace")
            .decode("latin-1")
        )

    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Header banner
    pdf.set_fill_color(27, 54, 93)
    pdf.rect(0, 0, 210, 28, "F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 15)
    pdf.set_xy(14, 7)
    pdf.cell(0, 7, "NIFTY 50 Downside First-Passage Risk Report", ln=True)
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_x(14)
    pdf.cell(0, 6, f"Two-State Gaussian HMM vs. Geometric Brownian Motion  |  Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}", ln=True)

    pdf.set_text_color(30, 30, 30)
    pdf.ln(8)

    # Section 1: Executive Summary
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(27, 54, 93)
    pdf.cell(0, 7, "1. Live Forecast Summary", ln=True)
    pdf.set_text_color(30, 30, 30)
    pdf.set_font("Helvetica", "", 9.5)
    summary_blurb = (
        f"Forecast origin {forecast_info['origin_date']} (Close = {forecast_info['s0']:,.2f}) evaluated for a "
        f"{forecast_info['barrier_pct']*100:.1f}% downside barrier ({forecast_info['barrier']:,.2f}) over "
        f"{forecast_info['horizon']} trading days using {forecast_info['n_paths']:,} Monte Carlo paths (seed {forecast_info['seed']}). "
        f"Causal forward filtering estimates P(Low-Vol) = {forecast_info['p_low']*100:.1f}% and "
        f"P(High-Vol) = {forecast_info['p_high']*100:.1f}%."
    )
    pdf.multi_cell(0, 5.5, _ascii_safe(summary_blurb))
    pdf.ln(2)

    # Compact Forecast KPI Table
    rows = [
        ("Model", "Crossing Prob", "MC Std Error", "5th - 95th Terminal Range"),
        (
            "GBM Baseline",
            f"{forecast_info['p_gbm']*100:.2f}%",
            f"+/- {forecast_info['se_gbm']*100:.2f}%",
            f"[{forecast_info['gbm_p05']:,.0f}, {forecast_info['gbm_p95']:,.0f}]",
        ),
        (
            "Two-State HMM",
            f"{forecast_info['p_hmm']*100:.2f}%",
            f"+/- {forecast_info['se_hmm']*100:.2f}%",
            f"[{forecast_info['hmm_p05']:,.0f}, {forecast_info['hmm_p95']:,.0f}]",
        ),
    ]
    col_w = [48, 36, 36, 62]
    for r_idx, row in enumerate(rows):
        if r_idx == 0:
            pdf.set_fill_color(235, 240, 246)
            pdf.set_font("Helvetica", "B", 9.5)
        else:
            pdf.set_fill_color(255, 255, 255)
            pdf.set_font("Helvetica", "", 9.5)
        for c_idx, val in enumerate(row):
            pdf.cell(col_w[c_idx], 7, _ascii_safe(val), border=1, fill=(r_idx == 0), align="C" if c_idx > 0 else "L")
        pdf.ln()

    pdf.ln(4)
    pdf.image(io.BytesIO(fan_png), x=14, w=182)
    pdf.ln(4)

    # Section 2: Out-of-Sample Evaluation Benchmark
    if primary_eval is not None and not primary_eval.empty:
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(27, 54, 93)
        pdf.cell(0, 7, "2. Primary Out-of-Sample Evaluation Benchmark", ln=True)
        pdf.set_text_color(30, 30, 30)
        pdf.ln(1)

        pdf.set_fill_color(235, 240, 246)
        pdf.set_font("Helvetica", "B", 9)
        pdf.cell(102, 6.5, "Evaluation Metric / Hypothesis Test", border=1, fill=True)
        pdf.cell(80, 6.5, "Out-of-Sample Result", border=1, fill=True, align="R")
        pdf.ln()

        pdf.set_font("Helvetica", "", 8.8)
        for metric, val in primary_eval.itertuples(index=False, name=None):
            pdf.cell(102, 6, _ascii_safe(metric), border=1)
            pdf.cell(80, 6, _ascii_safe(val), border=1, align="R")
            pdf.ln()

        if oos_png is not None:
            pdf.ln(5)
            pdf.image(io.BytesIO(oos_png), x=14, w=182)

    out = pdf.output(dest="S")
    return bytes(out) if isinstance(out, (bytes, bytearray)) else out.encode("latin-1")