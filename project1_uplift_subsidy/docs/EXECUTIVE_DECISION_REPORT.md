# Executive Decision Report: Empirical Boundaries of Causal Uplift & Budget-Constrained Subsidy Allocation

## Executive Summary
Before deploying complex causal ML into marketing budget allocation, leadership must answer two questions: **(1) Is our experiment powered enough and does ML actually beat simple business rules?** and **(2) Under what unit-economics regime does multi-tier optimization pay for itself?**

Our 3-act audit across **64,000 real Hillstrom users**, **13.98M real Criteo ad impressions**, and a **¥10M/month multi-tier coupon calibration** establishes clear operational deployment rules:

1. **Do NOT deploy complex Uplift ML on underpowered or rule-dominated campaigns (Act I — Hillstrom 64k)**:
   - On full 64,000 users, Blanket Mens E-Mail is near break-even (`iROI = +0.08x`, 95% CI spanning 0), not deeply negative as noisy single-split evaluation suggested.
   - Across 6 cross-fitted seeds on heavy-tailed 2-week `spend` (99.1% zeros), Causal MILP shows no statistically significant gain over Naive Propensity (wins `1/6` splits); verifying a `$0.029/user` profit lift at 80% power requires **`~863,000` users**.
   - On `visit`, a **1-line SQL rule** (*send Womens E-Mail to `Womens_Only`, Mens E-Mail to everyone else*) delivers **`+7.81` visits / 100 users**, matching 5-fold ML (`+7.68/100`, `p = 0.437`). **Decision: Ship the 1-line rule, not an ML pipeline.**

2. **Know the Economic Boundary on Low-Baseline Media (Act II — Real Criteo 13.98M / 1.5M)**:
   - At 500k held-out scale, targeting the top 20% captures the vast majority of incremental visits (`Decile 1 = +5.94pp` vs `Deciles 3–9 ≈ 0.0pp`), outperforming Random targeting by ~`2.6x`, while **DR-OPE shrinks evaluation SE by `16.6%–17.2%`** vs SNIPS.
   - However, because display ad baseline CTR is low (`4.7%`, non-saturated) and lift scales proportionally with baseline propensity, Uplift ties Naive Propensity (`Qini +1,534` vs `+1,523`, `p = 0.99`).
   - Engineering readiness verified: **Lagrangian Dual $O(NK)$ allocates `1,000,000` real users in `21.1 ms`**.

3. **Deploy Multi-Tier Uplift + Lagrangian Dual When Subsidy Cannibalization Is High (Act III — ¥10M/Month Coupon Calibration)**:
   - When high-value organic buyers (`Champions`, 55%–82% organic CVR) redeem coupons they did not need, Naive Propensity 10元 destroys margin (**DR-OPE `¥-1.06M`**).
   - Even against strong, fair simple baselines (**`Blanket All 5 RMB` = DR-OPE `¥4.46M` / DGP `¥6.56M`**; **`Exclude-Champions 5 RMB` 1-line RFM rule = DR-OPE `¥5.22M` / DGP `¥8.02M`**), **Uplift + MILP / Lagrangian Dual** delivers **DR-OPE `¥14.26M` (CI `[11.04, 17.49]`, DGP `¥15.79M`, cost `¥9.70M`)** — **`2.0x–2.7x`** the strongest simple heuristic.
   - Adding conservative uncertainty shrinkage ($\hat{\tau} - 0.30\cdot\text{SE}$) to counter optimizer Winner's Curse raises held-out DR-OPE profit further to **`¥14.64M`** (CI `[11.45, 17.83]`).

## Rollout Guardrails
- Maintain a permanent **5% global holdout** for unbiased DR-OPE monitoring and retraining against strategic coupon-waiting behavior.
- Enforce **30-day repeat retention & refund-rate guardrails** alongside short-term incremental profit.
- Use **Lagrangian Dual shadow pricing ($\lambda^*$)** in production batch/online scoring to scale linearly to tens of millions of DAU while keeping daily budget pacing exact.
