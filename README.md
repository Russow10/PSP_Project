# Markov-Switching Return Dynamics and Downside First-Passage Risk in the NIFTY 50

**M.Tech Microproject — Probability & Stochastic Processes**  
**Benchmark Comparison:** Two-State Gaussian Hidden Markov Model (HMM) vs. Geometric Brownian Motion (GBM)

---

## 1. Research Question
> *Does a two-state Gaussian Markov-switching model of daily NIFTY 50 returns produce more accurate out-of-sample probabilities of a 5% downside closing-price barrier being crossed within the next 20 trading days than a Geometric Brownian Motion (GBM) baseline?*

---

## 2. Repository Architecture

```text
NIFTY50_Markov_First_Passage/
├── data/
│   ├── nifty50.csv                        # Read-only raw GOOGLEFINANCE daily export
│   └── nifty50_clean.csv                  # Validated OHLC + close-to-close log returns
├── notebooks/
│   ├── 00_environment_check.ipynb         # Python 3.14 runtime audit & folder setup
│   ├── 01_data_validation.ipynb           # Provenance SHA-256, OHLC checks & 70/30 split
│   ├── 02_exploratory_analysis.ipynb      # Return moments, rolling volatility & drawdowns
│   ├── 03_gbm_baseline.ipynb              # Training-only GBM drift/volatility & path sanity check
│   ├── 04_hmm_model.ipynb                 # 15-start Baum-Welch EM & causal forward filtering
│   ├── 05_first_passage_forecasts.ipynb   # Leakage-safe Monte Carlo barrier probabilities
│   └── 06_oos_evaluation.ipynb            # Brier scores, HAC Diebold-Mariano test & calibration
├── outputs/
│   ├── figures/                           # Publication-grade PNG plots (180 DPI)
│   ├── tables/                            # Summary CSVs & locked experiment_config.json
│   └── forecasts/                         # Filtered state series & origin-level OOS forecasts
├── environment_snapshot.txt               # Exact Python & package version audit
├── requirements.txt                       # Core numerical dependencies
└── README.md                              # Project documentation & reproducibility protocol
```

---

## 3. Methodology & Leakage-Safe Design

* **Data Provenance:** Daily NIFTY 50 OHLC observations retrieved via Google Sheets (`=GOOGLEFINANCE("INDEXNSE:NIFTY_50", "all", DATE(2006,4,1), DATE(2026,3,31), "DAILY")`), normalized to calendar dates without synthetic holiday filling.
* **Chronological Split:** First **70%** of valid log-return observations ($r_t = \ln(\text{Close}_t / \text{Close}_{t-1})$) used for parameter estimation; final **30%** held out for out-of-sample evaluation.
* **First-Passage Event ($b = 5\%, H = 20$):** At forecast origin $t$ after close $S_t$, $Y_t = \mathbb{I}(\min_{1 \le h \le 20} S_{t+h} \le 0.95 S_t)$.
* **Causal Filtering Guarantee:** At each test origin $t$, HMM state probabilities $\mathbb{P}(Z_t = j \mid r_1, \dots, r_t)$ are updated strictly via forward filtering—never full-sample smoothing.
* **Statistical Evaluation:** Paired Brier loss differential $d_t = (p_{\text{HMM},t} - Y_t)^2 - (p_{\text{GBM},t} - Y_t)^2$ tested under $H_0: \mathbb{E}[d_t] \ge 0$ vs. $H_1: \mathbb{E}[d_t] < 0$ using Newey–West HAC standard errors (`maxlags = 19`) and moving-block bootstrap ($L \in \{20, 40\}$).

---

## 4. Execution Order
Run notebooks sequentially from `00` through `06`:
1. `00_environment_check.ipynb`
2. `01_data_validation.ipynb`
3. `02_exploratory_analysis.ipynb`
4. `03_gbm_baseline.ipynb`
5. `04_hmm_model.ipynb`
6. `05_first_passage_forecasts.ipynb`
7. `06_oos_evaluation.ipynb`
