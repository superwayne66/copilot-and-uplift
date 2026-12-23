# Project 1: Causal Uplift Auditing, Industrial-Scale Evaluation & Budget-Constrained Subsidy Optimization

## Overview
A rigorous, three-part empirical study of **when causal uplift modeling adds real business value over simple heuristics and naive propensity targeting — and when it does not**:

1. **Act I — Forensic Cross-Fitted Audit on Real Hillstrom RCT (`N = 64,000`, 3 arms)**:
   - Full DuckDB relational warehouse & SQL feature engineering (`build_warehouse.sql`, 6 zero-error DQ assertions), SRM (`p = 0.9037`), 1,000-split A/A test (`FPR = 4.4%`, KS `p = 0.1185`), 19-feature covariate balance (`max |SMD| = 0.0128`), and out-of-fold ML-CUPED (`0.47%` classic CUPED → `2.48%` absolute variance reduction on Visit).
   - **Full-64k Cross-Fitted Audit (6 seeds × 5 folds, SNIPS + DR-OPE)**:
     - Debunks single-split noise: full-sample Blanket Mens E-Mail iROI is **`+0.08x`** (`95% CI [-$0.080, +$0.119]/user`, essentially break-even — not `-0.31x` seen in a single 20% holdout).
     - Across 6 cross-fitted seeds on heavy-tailed `spend` (99.1% zeros), Causal Uplift MILP wins only **`1/6`** splits vs Naive Propensity (`mean diff = -$0.0081/user`, none statistically significant). Exact analytical power forensics shows detecting a `$0.029/user` difference at 80% power requires **`~863,000` users**.
     - **Model Skepticism Benchmark**: On Hillstrom `visit`, a **1-line category-affinity rule** (*"Womens_Only → Womens E-Mail; else → Mens E-Mail"*) delivers **`+7.81` incremental visits per 100 users**, matching 5-fold ML (`+7.68/100`, paired `p = 0.437`) with zero model complexity.
2. **Act II — Real Industrial-Scale Validation on Criteo Uplift v2.1 (`N = 13,979,592` rows → `1.5M` Stratified Experiment)**:
   - Out-of-core DuckDB SQL audit over all **13,979,592 real RCT rows** (`treatment = 85%`, `visit = 4.70%`, `conversion = 0.29%`) + `1,000,000` Train / `500,000` Held-Out Test benchmark across Naive Propensity, S-, T-, X-, and DR-Learners.
   - **Empirical Findings at Scale**:
     - Strong concentration of incremental lift (`T-Learner` Qini **`+1,534`**, Top Decile empirical visit lift **`+5.94pp`** vs Deciles 3–9 `≈ 0.0pp`, CATE calibration slope **`0.78`**, ECE **`0.363pp`**).
     - **DR-OPE reduces policy SE by `16.6%–17.2%`** compared to SNIPS across all budget caps (`20%/30%/50%`), beating Random targeting by ~`2.6x`.
     - **Important Economic Boundary**: Even at 500k test scale, `T-Learner` ties `Naive Propensity` (`Qini +1,534` vs `+1,523`, paired `p = 0.99`) because display ads have a low, non-saturated `4.7%` baseline with near-proportional lift (no high-organic "Sure Things" cannibalization).
     - **Production Scalability**: Our $O(N \cdot K)$ **Lagrangian Dual** solver allocates **`1,000,000` real Criteo users in `21.1 ms`**.
3. **Act III — Multi-Tier Subsidy Optimization (`5 / 10 / 20 RMB`) & Fair-Baseline OR Audit (Explicitly Calibrated Simulation)**:
   - Demonstrates the exact economic regime where Uplift + OR genuinely beats both Naive Propensity and strong simple rules: high organic baseline (`Sure Things`) + conversion-conditional coupon costs.
   - **Fair Baselines Included**: Compares against **`Blanket All 5 RMB`** (DR-OPE `¥4.46M`, DGP `¥6.56M`) and **`Exclude-Champions 5 RMB` 1-line RFM rule** (DR-OPE `¥5.22M`, DGP `¥8.02M`, cost `¥6.48M`), not just strawman baselines.
   - **Exact MILP vs Lagrangian Dual**: Under a `¥10M/month` budget (`4M` users), `Uplift + Exact HiGHS MILP` achieves **DR-OPE `¥14.26M` (CI `[11.04, 17.49]`, DGP `¥15.79M`, cost `¥9.70M`)** — **`2.0x–2.7x`** the strongest fair simple rule (`Exclude-Champions 5 RMB`) — while **Lagrangian Dual matches MILP at `¥14.25M` (`< 0.01%` gap)**.
   - **Winner's Curse Defense**: Uncertainty-penalized optimization ($\hat{\tau} - \gamma \cdot \text{SE}$) with $\gamma = 0.30$ lifts held-out DR-OPE profit further to **`¥14.64M`** while narrowing optimizer over-optimism.
   - *Optional Real Multi-Tier Hook*: Includes `src/mt_lift_loader.py` ready to run directly on Meituan's 5.54M 5-arm `MT-LIFT` dataset when `train.csv`/`test.csv` are placed in `data/raw/mt_lift/`.

---

## Visual Highlights
![Act I Forensic Audit](outputs/figures/02_hillstrom_forensic_audit.png)
![Act II Criteo 1.5M Qini & Calibration](outputs/figures/03_criteo_1_5m_qini_and_deciles.png)
![Act III Fair Baselines & Winner's Curse](outputs/figures/05_trackB_fair_baselines_and_winners_curse.png)

## Reproducibility
```bash
# Requires raw Hillstrom CSV (included) & Criteo Uplift v2.1 CSV.gz (auto-download instructions in src/criteo_scale.py)
python -m project1_uplift_subsidy.run_pipeline
```
See full reports: [Executive Decision Report](docs/EXECUTIVE_DECISION_REPORT.md) | [Statistical & OR Methodology](docs/METHODOLOGY.md).
