# Markov-Switching Return Dynamics and Downside First-Passage Risk in the NIFTY 50: A Comparison with Geometric Brownian Motion (GBM)

**M.Tech Microproject | Probability & Stochastic Processes**  
*Generated dynamically from verified artifacts in `models/` and `results/` via `08_Final_Project_Summary_and_Report.ipynb`.*

---

## 1. Introduction, Motivation & Research Question

Standard equity risk models frequently assume that daily index log returns are independent and identically distributed with constant drift and constant volatility—the discrete-time counterpart of Geometric Brownian Motion (GBM). Empirical equity indices such as India's benchmark **NIFTY 50**, however, exhibit pronounced volatility clustering and heavy tails: tranquil stretches of steady movement punctuated by turbulent episodes of sharp drawdown risk.

**Primary Research Question:**  
> *Does a two-state Gaussian Markov-switching model of daily NIFTY 50 returns produce more accurate out-of-sample probabilities of a 5% downside closing-price barrier being crossed within the next 20 trading days than a GBM baseline?*

This study is strictly a disciplined probabilistic model-comparison exercise—not a trading strategy, portfolio optimizer, or causal claim about market crashes.

---

## 2. Probability & Stochastic-Process Background

Let $S_t$ denote the NIFTY 50 daily closing level on trading day $t$, with daily close-to-close log return $r_t = \ln(S_t / S_{t-1})$.

* **GBM Baseline:** $r_t = m_d + s_d \varepsilon_t$, $\varepsilon_t \overset{\text{i.i.d.}}{\sim} \mathcal{N}(0, 1)$, with multi-step close $S_{t+h} = S_t \exp\left(\sum_{k=1}^{h} r_{t+k}\right)$.
* **Two-State Gaussian HMM:** A latent state $Z_t \in \{1, 2\}$ follows a first-order homogeneous Markov chain with transition matrix $P = [p_{ij}]$ and state-conditional Gaussian emissions $r_t \mid (Z_t = j) \sim \mathcal{N}(m_j, s_j^2)$. Expected sojourn time in state $i$ is $1 / (1 - p_{ii})$ trading days.
* **Downside First-Passage Event:** At forecast origin $t$ (after close $S_t$), define barrier $B_t = 0.95\, S_t$ and horizon $H = 20$ trading days:

$$Y_t = \mathbb{1}\{\min(S_{t+1}, \dots, S_{t+20}) \le 0.95\, S_t\}$$

---

## 3. Dataset Provenance, Validation & Exploratory Diagnostics

### 3.1 Validation Summary

| Validation Criterion | Verified Value |
| --- | --- |
| Source Formula | =GOOGLEFINANCE("INDEXNSE:NIFTY_50","all", DATE(2006,4,1), DATE(2026,3,31),"DAILY") |
| Raw SHA-256 Digest | d779e3c5c10bfd2e... |
| Valid Trading Days (Prices) | 4,905 (2006-04-03 to 2026-03-30) |
| Date Parse Failures / Duplicates | 0 / 0 |
| Originally Sorted Ascending | True |
| Missing / Non-Positive Prices | 0 / 0 |
| OHLC Inequality Violations | 0 |
| Volume Column Treatment | Not present in raw CSV |
| Valid Log Returns | 4,904 (2006-04-04 to 2026-03-30) |
| Training Sample (70.0%) | 3,432 obs \| 2006-04-04 to 2020-04-13 |
| Testing Sample (30.0%) | 1,472 obs \| 2020-04-15 to 2026-03-30 |
| Eligible Test Origins (H = 20) | 1,452 origins (final 20 days reserved) |

### 3.2 Descriptive Statistics (Segment-Local Drawdowns)

| Sample | Obs | Start | End | Mean Daily r (%) | Median Daily r (%) | Daily Vol (%) | Ann. Vol (%) | Min (%) | Q01 (%) | Q05 (%) | Q95 (%) | Q99 (%) | Max (%) | Skewness | Excess Kurtosis | Segment Max DD (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full Sample | 4,904 | 2006-04-04 | 2026-03-30 | 0.0379 | 0.0705 | 1.3284 | 21.09 | -13.9 | -4.08 | -1.94 | 1.9 | 3.54 | 16.33 | -0.282 | 12.24 | -59.4 |
| Train (70%) | 3,432 | 2006-04-04 | 2020-04-13 | 0.0277 | 0.0626 | 1.4607 | 23.19 | -13.9 | -4.42 | -2.17 | 2.12 | 3.82 | 16.33 | -0.223 | 11.36 | -59.4 |
| Test (30%) | 1,472 | 2020-04-15 | 2026-03-30 | 0.0618 | 0.0892 | 0.9509 | 15.1 | -6.11 | -2.69 | -1.51 | 1.5 | 2.4 | 4.63 | -0.578 | 4.0 | -17.23 |

### 3.3 Stylized-Facts Tests (Non-Normality & Volatility Clustering)

| Sample | Jarque-Bera Stat | JB p-Value | Ljung-Box(r^2, lag 5) | LB(5) p-Value | Ljung-Box(r^2, lag 20) | LB(20) p-Value | ARCH-LM(10) Stat | ARCH-LM p-Value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full Sample | 30611.7 | 0.00e+00 | 934.96 | 7.21e-200 | 2447.61 | 0.00e+00 | 697.26 | 2.43e-143 |
| Train (70%) | 18433.62 | 0.00e+00 | 635.79 | 3.73e-135 | 1602.76 | 0.00e+00 | 488.67 | 1.16e-98 |
| Test (30%) | 1053.45 | 1.77e-229 | 113.01 | 9.45e-23 | 240.16 | 1.09e-39 | 135.08 | 4.29e-24 |

![NIFTY 50 Close and Split](figures/fig01_nifty50_close_split.png)

![Returns, Rolling Volatility & Drawdown](figures/fig02_returns_vol_drawdown.png)

![Return Distribution & Q-Q Plot](figures/fig03_return_distribution.png)

---

## 4. Model Specification & Training-Only Estimation

Both models were estimated **strictly on the first 70% of valid returns** (`2006-04-04` to `2020-04-13`, $n = 3,432$) and frozen inside `models/`.

### 4.1 GBM Baseline Estimates

| GBM Parameter | Training Estimate |
| --- | --- |
| Training Observations | 3,432 |
| Mean Daily Log Return (m_d) | 0.0277% |
| Daily Std Dev — Sample (ddof=1, used) | 1.4607% |
| Daily Std Dev — MLE (ddof=0) | 1.4605% |
| Annualized Volatility (252d) | 23.19% |

![GBM Sample Paths](figures/fig04_gbm_sample_paths.png)

### 4.2 Two-State Gaussian HMM Estimates

The two-state HMM was fitted via custom scaled log-space Baum–Welch EM from `15` randomized starts (`15/15` converged; best start `#3` with training log-likelihood `10407.47` in `25` iterations). States are labeled strictly by volatility ($s_1 < s_2$). Note that the boundary initial-state vector $\pi$ at $t=0$ is standard single-sequence MLE behavior whose influence vanishes rapidly over `3,432` training days.

| Regime | Mean Daily r (%) | Daily Std Dev (%) | Ann. Vol (%) | Self-Transition (p_ii) | Expected Duration (Days) | Train Occupancy |
| --- | --- | --- | --- | --- | --- | --- |
| State 1 (Lower Volatility) | 0.0706% | 0.8587% | 13.63% | 0.9903 | 102.8 | 75.8% |
| State 2 (Higher Volatility) | -0.1024% | 2.5197% | 40.00% | 0.9704 | 33.8 | 24.2% |

![Causal Filtered High-Volatility Probability](figures/fig05_hmm_filtered_high_vol_prob.png)

---

## 5. Simulation & Leakage-Safe Out-of-Sample Design

* **Zero Look-Ahead:** Out-of-sample regime probabilities $P(Z_t = j \mid r_1, \dots, r_t)$ are updated strictly via causal forward filtering with frozen training weights (no full-sample smoothing and no test-period refitting).
* **Fair Comparison:** Both models share identical forecast origins (`1,452` origins for $H=20$), starting closes $S_t$, barrier $0.95\, S_t$, realised outcomes $Y_t$, simulation count ($N = 10,000$, `seed = 42`), and a stability check ($N = 20,000$, `seed = 2026`).
* **Dependence-Aware Inference:** Because daily 20-day horizons overlap by 19 trading days, paired Brier loss differentials $d_t = (p_{\text{HMM},t} - Y_t)^2 - (p_{\text{GBM},t} - Y_t)^2$ are tested under $H_0: \mathbb{E}[d_t] \ge 0$ vs. $H_1: \mathbb{E}[d_t] < 0$ ($\alpha = 5\%$) using Newey–West HAC standard errors (`19` lags) and null-centered moving-block bootstrap ($L = 20, 40$).

---

## 6. Empirical Results

### 6.1 Primary Out-of-Sample Evaluation (`5% Barrier, 20 Trading Days`)

| Evaluation Metric / Hypothesis Test | Out-of-Sample Result |
| --- | --- |
| Eligible Test Forecast Origins (n) | 1,452 |
| Realised 5% Crossing Frequency | 12.12% |
| GBM Baseline Brier Score | 0.152271 |
| Two-State HMM Brier Score | 0.114392 |
| Brier Skill Improvement (HMM vs. GBM) | 24.88% |
| GBM Clipped Log Loss (eps=1e-6) | 0.491166 |
| HMM Clipped Log Loss (eps=1e-6) | 0.387216 |
| Mean Paired Loss Diff d_bar (HMM - GBM) | -0.037879 |
| Newey-West HAC Std Error (19 lags) | 0.009356 |
| Diebold-Mariano HAC t-Statistic | -4.0488 |
| One-Sided p-Value (H1: E[d_t] < 0) | 0.0000 |
| 95% HAC Confidence Interval for E[d_t] | [-0.056216, -0.019543] |
| Null-Centered Block Bootstrap (L=20) p / 95% CI | p = 0.0000 \| [-0.058169, -0.022455] |
| Null-Centered Block Bootstrap (L=40) p / 95% CI | p = 0.0000 \| [-0.061210, -0.020132] |
| Mean Monte Carlo SE (GBM / HMM, N=10k) | 0.00472 / 0.00364 |

![Out-of-Sample Forecast Probabilities](figures/fig06_oos_forecast_probabilities.png)

### 6.2 Calibration & Forecast Distribution

![Reliability and Forecast Distribution](figures/fig07_reliability_and_distribution.png)

### 6.3 Pre-Specified Sensitivity & Robustness Checks

| Scenario | Origins | HAC Lags | Event Rate | BS (GBM) | BS (HMM) | Mean Diff d_bar | HAC t-Stat | One-Sided p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MC Stability (N=20k, Seed=2026) | 1,452 | 19 | 12.12% | 0.152452 | 0.114342 | -0.03811 | -4.083 | 0.0 |
| Barrier 3% (H=20) | 1,452 | 19 | 30.58% | 0.2605 | 0.21769 | -0.04281 | -2.692 | 0.0036 |
| Barrier 10% (H=20) | 1,452 | 19 | 0.69% | 0.011038 | 0.011623 | 0.000585 | 0.508 | 0.6943 |
| Horizon 10d (b=5%) | 1,462 | 9 | 6.36% | 0.07439 | 0.065513 | -0.008878 | -2.303 | 0.0107 |
| Horizon 40d (b=5%) | 1,432 | 39 | 21.58% | 0.2384 | 0.181745 | -0.056655 | -3.369 | 0.0004 |

### 6.4 Prospective Unseen Holdout (Post-`2026-03-30`)

To test generalization beyond the primary 70/30 test window without any parameter refitting, both frozen models in `models/` were evaluated on unseen post-cutoff data bridged seamlessly from the final filtered state vector on `2026-03-30`:

| Prospective Metric | Unseen Holdout Result |
| --- | --- |
| Prospective Source File | data.csv |
| Prospective Window | 2026-04-01 to 2026-10-30 |
| Eligible Prospective Origins (n) | 125 |
| Realised 5% Crossing Frequency | 9.60% |
| GBM Baseline Brier Score | 0.143778 |
| Two-State HMM Brier Score | 0.105386 |
| Brier Skill Improvement (HMM vs. GBM) | +26.70% |
| GBM Clipped Log Loss (eps=1e-6) | 0.473492 |
| HMM Clipped Log Loss (eps=1e-6) | 0.366788 |
| Mean Paired Loss Diff d_bar (HMM - GBM) | -0.038392 |
| Newey-West HAC Std Error (19 lags) | 0.029629 |
| Diebold-Mariano HAC t-Statistic | -1.2957 |
| One-Sided p-Value (H1: E[d_t] < 0) | 0.0987 |
| 95% HAC Confidence Interval | [-0.096465, 0.019681] |
| Prospective Verdict | Two-State HMM achieves lower out-of-sample Brier loss on the prospective holdout, though the difference is not statistically significant at 5%. |

![Prospective Holdout Comparison](figures/fig08_prospective_comparison.png)

---

## 7. Discussion, Limitations & Conclusion

### 7.1 Interpretation of Findings
* **Primary Outcome:** Across `1,452` out-of-sample test origins (realised 5% crossing frequency `12.12%`), the two-state Gaussian HMM achieves a Brier Score of **`0.114392`** versus **`0.152271`** for GBM—a **`24.88%`** reduction in Brier loss ($\bar{d} = -0.037879$, HAC $t = -4.0488$, one-sided $p = 0.0000$), corroborated by both null-centered block bootstraps and the 20,000-path / secondary-seed check.
* **Why HMM Outperforms GBM Here:** Annualized volatility fell from **`23.19%`** in the training window (which includes the 2008 Global Financial Crisis and March 2020 COVID shock) to **`15.10%`** in the test window. Constant-volatility GBM bakes that crisis-elevated training variance into every test day, systematically overpredicting downside risk during tranquil markets, whereas causal HMM filtering adapts into the lower-volatility regime during calm stretches while elevating crossing risk during stressed episodes.
* **Extreme-Tail Caveat:** At the `10%` downside barrier, crossings are extremely rare and Gaussian emissions in both models struggle to differentiate extreme tails—highlighting why sensitivity checks must be reported transparently without selective reporting.

### 7.2 Limitations
1. **Data provenance:** Daily prices come from Google Sheets (`GOOGLEFINANCE`), not a direct exchange feed; minor historical revisions should be acknowledged.
2. **Model simplification:** A two-state Gaussian HMM cannot fully capture asymmetric leverage effects, power-law tail events, or structural breaks; because both means and variances switch across states, improvements reflect joint return-distribution switching rather than volatility switching alone.
3. **Parameter uncertainty:** Monte Carlo paths condition on point estimates of training parameters rather than propagating full parameter estimation uncertainty.
4. **Scope boundary:** Findings are specific to the NIFTY 50, sample period, chronological cutoff, barrier, and horizon; they do not imply guaranteed crash prediction or profitable trading signals.

### 7.3 References
* Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. *Monthly Weather Review*, 78(1), 1–3.
* Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263.
* Hamilton, J. D. (1989). A new approach to the economic analysis of nonstationary time series and the business cycle. *Econometrica*, 57(2), 357–384.
* Politis, D. N., & Romano, J. P. (1994). The stationary bootstrap. *Journal of the American Statistical Association*, 89(428), 1303–1313.
* Rabiner, L. R. (1989). A tutorial on hidden Markov models and selected applications in speech recognition. *Proceedings of the IEEE*, 77(2), 257–286.
