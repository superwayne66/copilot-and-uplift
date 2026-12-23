# Executive Decision Report: Empirical Boundaries of Causal Uplift, Observational Debiasing & Subsidy Optimization

## Executive Summary
Before deploying causal ML into marketing budget allocation, leadership must answer three operational questions: **(1) Is our experiment powered enough and does ML beat simple rules?** **(2) If we train on biased production logs instead of expensive full-traffic RCTs, how badly do standard uplift models break — and how do we debias them?** and **(3) Under what unit-economics regime does multi-tier optimization pay for itself?**

Our 4-act audit across **64,000 real Hillstrom users**, **13.98M real Criteo ad impressions**, **1.11M real Alibaba/Lazada voucher records (biased prod logs → true RCT)**, and a **¥10M/month multi-tier coupon calibration** establishes four concrete deployment rules:

1. **Do NOT deploy complex Uplift ML on underpowered or rule-dominated campaigns (Act I — Hillstrom 64k)**:
   - On full 64,000 users, Blanket Mens E-Mail is near break-even (`iROI = +0.08x`, 95% CI spanning 0), debunking single-split `-0.31x`.
   - Across 6 cross-fitted seeds on heavy-tailed 2-week `spend` (99.1% zeros), Causal MILP shows no statistically significant gain over Naive Propensity (wins `1/6`); verifying a `$0.029/user` profit lift at 80% power requires **`~863,000` users**.
   - On `visit`, a **1-line SQL rule** (*Womens_Only → Womens E-Mail; else → Mens E-Mail*) delivers **`+7.81` visits/100**, matching 5-fold ML (`+7.68/100`, `p = 0.437`). **Decision: Ship the 1-line rule.**

2. **Know the Economic Boundary on Low-Baseline Media (Act II — Real Criteo 13.98M / 1.5M)**:
   - At 500k held-out scale, top-20% targeting captures the vast majority of incremental visits (`Decile 1 = +5.94pp` vs `Deciles 3–9 ≈ 0.0pp`), outperforming Random targeting by ~`2.6x`, while **DR-OPE shrinks evaluation SE by `16.6%–17.2%`** vs SNIPS.
   - Because display ad baseline CTR is low (`4.7%`, non-saturated) with near-proportional lift, Uplift ties Naive Propensity (`Qini +1,534` vs `+1,523`, `p = 0.99`).
   - Engineering readiness verified: **Lagrangian Dual $O(NK)$ allocates `1,000,000` real users in `21.1 ms`**.

3. **NEVER Train Unadjusted T/S-Learners on Biased Production Voucher Logs — Use Cross-Fitted DR-Learner + Overlap Weighting (Act III — Real Alibaba/Lazada 1.11M)**:
   - Production voucher logs (`926,669` rows, Propensity AUC `0.9357`) overstate true voucher lift by **`12.6×`** (`+4.720pp` naive diff vs `+0.374pp ± 0.169pp` true ATE on the `181,669` RCT test set).
   - Unadjusted `Biased_T_Learner` (`Qini = +29.2`) and `Biased_S_Learner` (`+30.6`) suffer severe covariate shift and underperform even Naive Propensity (`+70.9`).
   - **Cross-Fitted DR-Learner (`Qini = +79.8`, `2.73×` Biased T-Learner, bootstrap `p = 0.080`)** and **Li-Morgan-Zaslavsky Overlap Weighting** (restoring 83-feature Mean `|SMD|` from `0.418 → 0.087 < 0.10`, Top-Decile lift `+1.82pp`) repair selection bias. At **Top 30% voucher coverage**, `DR-Learner + Dual` (`76.6 ms`) captures **`77.7%` of full-blanket lift** (`+0.291/100`), significantly beating unadjusted `Biased_T_Learner` by **`+45.3%` (`p = 0.035`)** and `Random` by **`2.32×` (`p = 0.008`)**.

4. **Deploy Multi-Tier Uplift + Lagrangian Dual When Subsidy Cannibalization Is High (Act IV — ¥10M/Month Coupon Calibration)**:
   - When high-value organic buyers (`Champions`, 55%–82% organic CVR) redeem coupons they did not need, Naive Propensity 10元 destroys margin (**DR-OPE `¥-1.06M`**).
   - Even against strong fair simple baselines (**`Blanket All 5 RMB` = DR-OPE `¥4.46M`**; **`Exclude-Champions 5 RMB` = `¥5.22M`**), **Uplift + MILP / Lagrangian Dual** delivers **DR-OPE `¥14.26M / ¥14.25M` (`2.0x–2.7x` strongest heuristic)** while matching MILP within `0.003%` at **`671x` speedup**.
   - Adding conservative uncertainty shrinkage ($\hat{\tau} - 0.30\cdot\text{SE}$) to counter optimizer Winner's Curse raises held-out DR-OPE profit further to **`¥14.64M`** (CI `[11.45, 17.83]`).

## Rollout Guardrails
- Maintain a permanent **5% global RCT holdout** (mirroring Lazada's RCT evaluation structure) for unbiased DR-OPE monitoring and debiasing calibration.
- Enforce **30-day repeat retention & refund-rate guardrails** alongside short-term incremental profit.
- Use **Lagrangian Dual shadow pricing ($\lambda^*$)** in production batch/online scoring to scale linearly to tens of millions of DAU while keeping daily budget pacing exact.
