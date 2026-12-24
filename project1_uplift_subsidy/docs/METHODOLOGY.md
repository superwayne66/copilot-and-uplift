# Statistical & Operations Research Methodology (Project 1)

## 1. Experiment Diagnostics & Variance Reduction
- **SRM & Balance**: Exact $\chi^2$ goodness-of-fit against randomization ratio (`Hillstrom: 1/3 each, p=0.9037`; `Criteo 13.98M: 85/15`); 1,000-split A/A null uniformity check (`FPR=4.4%`, KS `p=0.1185`); Standardized Mean Differences (`Hillstrom max |SMD| = 0.0128`; `Lazada RCT test mean |SMD| = 0.0075`).
- **Cross-Fitted ML-CUPED (CUPAC)**: Fits 5-fold treatment-blind LightGBM $\hat{Y}_0(X)$ out-of-fold and adjusts $Y_{\text{cupac}} = Y - \theta(\hat{Y}_0(X) - \overline{\hat{Y}_0})$. Variance reduction is strictly bounded by $R^2 = \text{Corr}(Y, \hat{Y}_0)^2$: on Hillstrom's coarse annual covariates, Visit variance reduction moves from `0.47%` (single-variable `log_history_spend`) to `2.48%` (ML-CUPED), while 99.1%-zero 2-week Spend reduces by `0.04%`.

## 2. Observational Selection-Bias Debiasing (Alibaba Lazada 1.11M)
When training on biased production voucher logs ($e(X) = P(T=1\mid X)$ non-constant; Lazada train Propensity AUC = `0.9357`, raw 83-feature Mean `|SMD| = 0.4184`, naive lift `+4.720pp` vs trial effect `+0.374pp`, a factor of `12.6`), models that ignore the targeting rank users less well on the trial (mean Qini over five training runs: S-Learner `52`, T-Learner `26`, against `76` for the DR-Learner). Three corrections are evaluated on the `181,669`-user randomized trial:
- **Stabilized Inverse Propensity Weighting (IPW)**: Clips cross-fitted $\hat{e}(X) \in [0.05, 0.95]$ and applies stabilized weights $w_1 = \bar{p}/\hat{e}(X)$, $w_0 = (1-\bar{p})/(1-\hat{e}(X))$ (`Mean |SMD| 0.4184 → 0.1776`; mean Qini of the T-Learner `26 → 56`).
- **Cross-Fitted DR-Learner (Kennedy 2023)**: Constructs doubly robust AIPW pseudo-outcomes out-of-fold:
  $$\psi_i = \big(\hat{\mu}_1(X_i) - \hat{\mu}_0(X_i)\big) + \frac{T_i(Y_i - \hat{\mu}_1(X_i))}{\hat{e}(X_i)} - \frac{(1 - T_i)(Y_i - \hat{\mu}_0(X_i))}{1 - \hat{e}(X_i)}$$
  with 3-fold cross-fitting. It has the highest Qini on the trial in 4 of 5 training runs (mean `76`, range 63 to 83). With predictions averaged over the runs, the lead is significant against the unadjusted T-Learner (`p = 0.04`) but not against a plain conversion model (`p = 0.80`). At 30% coverage the first run beats the T-Learner with `p = 0.035`, which becomes `0.21` after Holm's correction for the six coverage levels examined.
- **Overlap Weighting (Li, Morgan & Zaslavsky 2018)**: Applies smooth propensity-overlap weights $w_1 = 1 - \hat{e}(X)$, $w_0 = \hat{e}(X)$ (and $w_{\text{ATO}}(x) = \hat{e}(x)(1-\hat{e}(x))$ in stage-2 DR regression), downweighting users who were almost certain to get, or not to get, a voucher. The weights balance covariates exactly only if $\hat{e}(X)$ comes from a logistic regression. With the boosted trees used here the mean `|SMD|` falls to `0.0871`, but the largest is `0.206` and 30 of 83 features stay above `0.10` (raw logs: 67, IPW: 55).
- **Normalized Qini**: the area over random divided by that of a perfect ranking, the quantity scikit-uplift calls `qini_auc_score` and the DESCN paper reports as AUUC.
- **Training noise and test noise**: five training runs move the DR-Learner's Qini by `±8` (standard deviation) and the S-Learner's by `±15`, enough to reorder the middle of the table. The paired bootstrap resamples the trial users and shows a larger uncertainty: a 95% interval of about `±48` Qini points for the difference between two models (`±0.015` normalized).
- **Same population**: trial users convert at `3.52%`, log users at `1.99%`, so part of the factor of `12.6` is a different population. The mean of the AIPW pseudo-outcomes over the log users estimates the effect for them: `+0.59pp` (standard error 0.04), against `+4.72pp` in the raw logs, a factor of about 8. This assumes that the 83 features capture the targeting.

## 3. Unbiased Off-Policy Evaluation & Power Forensics
- **SNIPS (Hájek Self-Normalized IPW)** vs **DR-OPE (Cross-Fitted AIPW)**:
  $$\hat{V}_{\text{DR}}(\pi) = \frac{1}{N}\sum_{i=1}^N \left[\hat{R}_{\pi(X_i)}(X_i) + \frac{\mathbb{I}(T_i = \pi(X_i))}{e(T_i)}\big(R_i - \hat{R}_{T_i}(X_i)\big)\right]$$
  Both are consistent on RCT data (SNIPS has a small finite-sample bias); on Criteo 500k held-out users, DR-OPE reduces policy standard error by **`16.6%–17.2%`** compared to SNIPS.
- **Paired Influence-Function Power Forensics**: Using paired user-level influence functions $\Delta_i = \text{IF}_i(\pi_A) - \text{IF}_i(\pi_B)$, the minimum sample size to detect effect $\delta$ at 80% power ($\alpha=0.05$) is:
  $$N_{\text{req}} = N \cdot \left(\frac{(z_{0.975} + z_{0.80}) \cdot \text{SE}(\Delta)}{\delta}\right)^2$$
  Applied to Hillstrom 64k heavy-tailed spend, detecting a `+$0.029/user` policy lift requires **`~863,000` users**, explaining why a single 12.8k split yields misleadingly volatile point estimates.

## 4. Exact MCKP MILP vs Lagrangian Dual ($O(N \cdot K)$)
Formulating multi-tier subsidy allocation as a Multiple-Choice Knapsack Problem:
$$\max_{x_{i,k} \in \{0,1\}} \sum_{i=1}^N \sum_{k=0}^K x_{i,k}\big(m \cdot \hat{\tau}^{\text{GMV}}_{i,k} - \hat{c}_{i,k}\big) \quad \text{s.t.} \quad \sum_{k=0}^K x_{i,k} = 1, \quad \sum_{i,k} \hat{c}_{i,k} x_{i,k} \le B$$
with guardrail $x_{i,k} = 0$ whenever $m \cdot \hat{\tau}^{\text{GMV}}_{i,k} - \hat{c}_{i,k} \le 0$ and conversion-conditional redemption cost $\hat{c}_{i,k} = c_{\text{push}} + \hat{p}^{\text{conv}}_{i,k} \cdot v_k$.

- **LP Relaxation & Lagrangian Dual**: With $N$ assignment constraints and 1 global budget constraint, the LP relaxation has at most **1 fractional user**, and dualizing the budget via shadow price $\lambda^* \ge 0$ decouples the problem into $N$ independent $O(K)$ argmax operations:
  $$x_i^*(\lambda) = \arg\max_{k \in \{0..K\}} \big(r_{i,k} - \lambda \cdot \hat{c}_{i,k}\big)$$
  1D bisection over $\lambda$ takes 38 iterations. On 12,800 users the profit is within `0.003%` of the exact HiGHS MILP, in `6.5 ms` instead of `4.7 s`. `181,669` Lazada users take about `0.1 s` and `1,000,000` simulated users `0.7 s`, each with a budget that binds. (An earlier figure of `21.1 ms` for a million users came from a budget that did not bind, which the solver answers in one pass.)
- **Optimizer's curse**: users whose effect is overestimated are more likely to be selected, so the forecast profit is too high (`¥18.7M` forecast, `¥15.8M` true in the simulator). Using $\hat{\tau}_{i,k} - \gamma \cdot \text{SE}_{i,k}$ brings the forecast closer to the truth, but the true profit does not improve for any $\gamma$ (`15.79` at 0, `15.74` at 0.3, `15.35` at 1). No $\gamma$ is recommended: choosing the one with the best held-out DR-OPE would be tuning on the test set.
- **Lookup-table baseline**: average GMV and redemption rate per segment and coupon from the training data, passed to the same solver (`src/lookup_benchmark.py`). In the simulator, 16 cells of recency and spend reach 92% to 101% of the uplift model's true profit.
