# Project 1: Causal Uplift Auditing, Observational Debiasing & Budget-Constrained Subsidy Optimization

## Overview
A rigorous, **four-act empirical study** spanning **three real industrial datasets (`15.15M+` total rows)** plus a fair-baseline multi-tier optimization calibration — establishing **when causal uplift modeling adds genuine business value over simple rules, naive propensity, and unadjusted observational models — and when it does not**:

1. **Act I — Forensic Cross-Fitted Audit on Real Hillstrom RCT (`N = 64,000`, 3 arms)**:
   - Full DuckDB relational warehouse & SQL feature engineering (`build_warehouse.sql`, 6 zero-error DQ assertions), SRM (`p = 0.9037`), 1,000-split A/A test (`FPR = 4.4%`, KS `p = 0.1185`), 19-feature covariate balance (`max |SMD| = 0.0128`), and out-of-fold ML-CUPED (`0.47%` classic CUPED → `2.48%` absolute variance reduction on Visit).
   - **Full-64k Cross-Fitted Audit (6 seeds × 5 folds, SNIPS + DR-OPE)**:
     - Debunks single-split noise: full-sample Blanket Mens E-Mail iROI is **`+0.08x`** (`95% CI [-$0.080, +$0.119]/user`, essentially break-even — not `-0.31x` seen in a single 20% holdout).
     - Across 6 cross-fitted seeds on heavy-tailed `spend` (99.1% zeros), Causal Uplift MILP wins only **`1/6`** splits vs Naive Propensity (`mean diff = -$0.0081/user`, none statistically significant). Exact analytical power forensics shows detecting a `$0.029/user` difference at 80% power requires **`~863,000` users**.
     - **Model Skepticism Benchmark**: On Hillstrom `visit`, a **1-line category-affinity rule** (*"Womens_Only → Womens E-Mail; else → Mens E-Mail"*) delivers **`+7.81` incremental visits per 100 users**, matching 5-fold ML (`+7.68/100`, paired `p = 0.437`) with zero model complexity.

2. **Act II — Massive Unbiased Display-Ad RCT on Real Criteo Uplift v2.1 (`N = 13,979,592` rows → `1.5M` Experiment)**:
   - Out-of-core DuckDB SQL audit over all **13,979,592 real RCT rows** (`treatment = 85%`, `visit = 4.70%`, `conversion = 0.29%`) + `1,000,000` Train / `500,000` Held-Out Test benchmark across Naive Propensity, S-, T-, X-, and DR-Learners.
   - Strong lift concentration (`T-Learner` Qini **`+1,534`**, Top Decile empirical visit lift **`+5.94pp`** vs Deciles 3–9 `≈ 0.0pp`, CATE calibration slope **`0.78`**, ECE **`0.363pp`**); **DR-OPE reduces policy SE by `16.6%–17.2%`** vs SNIPS across all budget caps (`20%/30%/50%`), beating Random targeting by ~`2.6x`.
   - **Economic Boundary**: Even at 500k test scale, `T-Learner` ties `Naive Propensity` (`Qini +1,534` vs `+1,523`, paired `p = 0.99`) because display ads have a low, non-saturated `4.7%` baseline with near-proportional lift.
   - **Production Scalability**: $O(N \cdot K)$ **Lagrangian Dual** allocates **`1,000,000` real Criteo users in `21.1 ms`**.

3. **Act III — Real E-Commerce Voucher Observational Debiasing & True RCT Validation (`Alibaba Lazada SIGKDD 2022`, `N = 1,108,338` rows, 83 features)** (`src/lazada_debias.py`):
   - **Selection-Bias Forensics**: Production training logs (`926,669` rows, `22.17%` treated) exhibit extreme targeting bias (**Propensity AUC = `0.9357`**, 83-feature **Mean `|SMD| = 0.4184`**), inflating apparent voucher lift to **`+4.720pp`** (`5.664%` vs `0.944%`) — a **`12.6×` overstatement** of the **true unbiased causal ATE (`+0.374pp ± 0.169pp`)** measured on the **`181,669`-user TRUE RCT test set** (`Propensity AUC = 0.5021`, `Mean |SMD| = 0.0075`)!
   - **Covariate Balance Restoration**: Reweighting biased logs slashes 83-feature Mean `|SMD|` from **`0.4184` → `0.1776` (Stabilized IPW) → `0.0871` (Li-Morgan-Zaslavsky Overlap Weighting, `<0.10` balance threshold)**.
   - **Debiasing Shootout on 181.7k True RCT**: Unadjusted `Biased_T_Learner` collapses under selection bias (`Qini = +29.2`, `Biased_S_Learner = +30.6`), whereas propensity-debiased **`Cross_Fitted_DR_Learner` reaches #1 (`Qini = +79.8`, `2.73×` Biased T-Learner, paired bootstrap `+50.6`, `p = 0.080`)** while cutting ATE bias (`+1.12pp → +0.81pp`). `Overlap_Weighted_DR_Learner` achieves the highest Top-Decile empirical lift (`+1.82pp`, `4.9×` overall ATE).
   - **Coverage Frontier (DR-OPE + `O(N)` Lagrangian Dual, `76.6 ms` for 181.7k users)**: At **Top 30% coverage**, `Cross_Fitted_DR_Learner + Dual` captures **`77.7%` of total 100%-blanket voucher lift (`+0.291/100` vs `+0.374/100`)**, outperforming unadjusted `Biased_T_Learner` (`+0.200/100`) by **`+45.3%` (`p = 0.035`)** and `Random` (`+0.125/100`) by **`2.32×` (`p = 0.008`)**; its built-in negative-CATE guardrail automatically skips the bottom `42.9%` of users while retaining `90%` of blanket lift!

4. **Act IV — Multi-Tier Subsidy Optimization (`5 / 10 / 20 RMB`, `¥10M/month`, Explicitly Calibrated Simulation)**:
   - Demonstrates the high-organic-baseline cannibalization regime (`Sure Things` redeeming unneeded coupons) where Uplift + OR genuinely beats both Naive Propensity (`DR-OPE ¥-1.06M`) and fair simple rules (**`Blanket All 5 RMB` = `¥4.46M`**, **`Exclude-Champions 5 RMB` = `¥5.22M`**).
   - `Uplift + Exact HiGHS MILP` achieves **DR-OPE `¥14.26M` (CI `[11.04, 17.49]`, DGP `¥15.79M`, cost `¥9.70M`)** — **`2.0x–2.7x`** the strongest fair simple rule — while **Lagrangian Dual matches MILP at `¥14.25M` (`0.003%` gap, `671x` faster)**.
   - **Winner's Curse Defense**: Conservative uncertainty shrinkage ($\hat{\tau} - 0.30 \cdot \text{SE}$) lifts held-out DR-OPE profit further to **`¥14.64M`**.

---

## Visual Highlights
![Act I Forensic Audit](outputs/figures/02_hillstrom_forensic_audit.png)
![Act II Criteo 1.5M Qini & Calibration](outputs/figures/03_criteo_1_5m_qini_and_deciles.png)
![Act III Alibaba Lazada 1.11M Observational Debiasing & True RCT](outputs/figures/08_lazada_observational_debiasing_rct.png)
![Act IV Fair Baselines & Winner's Curse](outputs/figures/05_trackB_fair_baselines_and_winners_curse.png)

## Reproducibility
```bash
# Run full pipeline (auto-detects local Criteo & Alibaba Lazada datasets if downloaded)
python -m project1_uplift_subsidy.run_pipeline
# Or run Act III Alibaba Lazada 1.11M observational debiasing standalone:
python -m project1_uplift_subsidy.src.lazada_debias
```
See full reports: [Executive Decision Report](docs/EXECUTIVE_DECISION_REPORT.md) | [Statistical & OR Methodology](docs/METHODOLOGY.md).
