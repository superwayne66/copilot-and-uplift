# Statistical & Operations Research Methodology (Project 1)

## 1. Experiment Diagnostics & Variance Reduction
- **SRM & Balance**: Exact $\chi^2$ goodness-of-fit against randomization ratio (`Hillstrom: 1/3 each, p=0.9037`; `Criteo 13.98M: 85/15`); 1,000-split A/A null uniformity check (`FPR=4.4%`, KS `p=0.1185`); Standardized Mean Differences (`Hillstrom max |SMD| = 0.0128`; `Lazada RCT test mean |SMD| = 0.0075`).
- **Cross-Fitted ML-CUPED (CUPAC)**: Fits 5-fold treatment-blind LightGBM $\hat{Y}_0(X)$ out-of-fold and adjusts $Y_{\text{cupac}} = Y - \theta(\hat{Y}_0(X) - \overline{\hat{Y}_0})$. Variance reduction is strictly bounded by $R^2 = \text{Corr}(Y, \hat{Y}_0)^2$: on Hillstrom's coarse annual covariates, Visit variance reduction moves from `0.47%` (single-variable `log_history_spend`) to `2.48%` (ML-CUPED), while 99.1%-zero 2-week Spend reduces by `0.04%`.

## 2. Observational Selection-Bias Debiasing (Alibaba Lazada 1.11M)
When training on biased production voucher logs ($e(X) = P(T=1\mid X)$ non-constant; Lazada train Propensity AUC = `0.9357`, raw 83-feature Mean `|SMD| = 0.4184`, naive lift `+4.720pp` vs true RCT ATE `+0.374pp` = **`12.6×` inflation**), unadjusted S/T-Learners suffer severe covariate shift (`Qini = +29.2`). We implement and benchmark three principled debiasing estimators evaluated on the `181,669`-user true RCT holdout:
- **Stabilized Inverse Propensity Weighting (IPW)**: Clips cross-fitted $\hat{e}(X) \in [0.05, 0.95]$ and applies stabilized weights $w_1 = \bar{p}/\hat{e}(X)$, $w_0 = (1-\bar{p})/(1-\hat{e}(X))$ (`Mean |SMD| 0.4184 → 0.1776`, `Qini 29.2 → 71.4`).
- **Cross-Fitted DR-Learner (Kennedy 2023)**: Constructs doubly robust AIPW pseudo-outcomes out-of-fold:
  $$\psi_i = \big(\hat{\mu}_1(X_i) - \hat{\mu}_0(X_i)\big) + \frac{T_i(Y_i - \hat{\mu}_1(X_i))}{\hat{e}(X_i)} - \frac{(1 - T_i)(Y_i - \hat{\mu}_0(X_i))}{1 - \hat{e}(X_i)}$$
  achieving #1 RCT Qini (**`+79.8`**, `2.73×` Biased T-Learner, bootstrap `p = 0.080`) and statistically significant `+45.3%` Top-30% DR-OPE lift over Biased T-Learner (exact paired `p = 0.035`).
- **Overlap Weighting (Li, Morgan & Zaslavsky 2018)**: Applies smooth propensity-overlap weights $w_1 = 1 - \hat{e}(X)$, $w_0 = \hat{e}(X)$ (and $w_{\text{ATO}}(x) = \hat{e}(x)(1-\hat{e}(x))$ in stage-2 DR regression), downweighting positivity-violation extremes without hard trimming. On Lazada, Overlap Weighting slashes 83-feature Mean `|SMD|` to **`0.0871` (`< 0.10`)** and yields the highest Top-Decile empirical lift (`+1.82pp`).

## 3. Unbiased Off-Policy Evaluation & Power Forensics
- **SNIPS (Hájek Self-Normalized IPW)** vs **DR-OPE (Cross-Fitted AIPW)**:
  $$\hat{V}_{\text{DR}}(\pi) = \frac{1}{N}\sum_{i=1}^N \left[\hat{R}_{\pi(X_i)}(X_i) + \frac{\mathbb{I}(T_i = \pi(X_i))}{e(T_i)}\big(R_i - \hat{R}_{T_i}(X_i)\big)\right]$$
  Both are unbiased on RCT data; on Criteo 500k held-out users, DR-OPE reduces policy standard error by **`16.6%–17.2%`** compared to SNIPS.
- **Paired Influence-Function Power Forensics**: Using paired user-level influence functions $\Delta_i = \text{IF}_i(\pi_A) - \text{IF}_i(\pi_B)$, the minimum sample size to detect effect $\delta$ at 80% power ($\alpha=0.05$) is:
  $$N_{\text{req}} = N \cdot \left(\frac{(z_{0.975} + z_{0.80}) \cdot \text{SE}(\Delta)}{\delta}\right)^2$$
  Applied to Hillstrom 64k heavy-tailed spend, detecting a `+$0.029/user` policy lift requires **`~863,000` users**, explaining why a single 12.8k split yields misleadingly volatile point estimates.

## 4. Exact MCKP MILP vs Production Lagrangian Dual ($O(N \cdot K)$)
Formulating multi-tier subsidy allocation as a Multiple-Choice Knapsack Problem:
$$\max_{x_{i,k} \in \{0,1\}} \sum_{i=1}^N \sum_{k=0}^K x_{i,k}\big(m \cdot \hat{\tau}^{\text{GMV}}_{i,k} - \hat{c}_{i,k}\big) \quad \text{s.t.} \quad \sum_{k=0}^K x_{i,k} = 1, \quad \sum_{i,k} \hat{c}_{i,k} x_{i,k} \le B$$
with guardrail $x_{i,k} = 0$ whenever $m \cdot \hat{\tau}^{\text{GMV}}_{i,k} - \hat{c}_{i,k} \le 0$ and conversion-conditional redemption cost $\hat{c}_{i,k} = c_{\text{push}} + \hat{p}^{\text{conv}}_{i,k} \cdot v_k$.

- **LP Relaxation & Lagrangian Dual**: With $N$ assignment constraints and 1 global budget constraint, the LP relaxation has at most **1 fractional user**, and dualizing the budget via shadow price $\lambda^* \ge 0$ decouples the problem into $N$ independent $O(K)$ argmax operations:
  $$x_i^*(\lambda) = \arg\max_{k \in \{0..K\}} \big(r_{i,k} - \lambda \cdot \hat{c}_{i,k}\big)$$
  1D bisection over $\lambda$ converges in ~38 iterations, matching Exact HiGHS MILP within **`< 0.01%`** profit gap (`671x` speedup) while solving **`1,000,000` real Criteo users in `21.1 ms`** and **`181,669` real Lazada users in `76.6 ms`**.
- **Mitigating Optimizer Winner's Curse**: Replacing raw point estimates $\hat{\tau}_{i,k}$ with conservative lower bounds $\hat{\tau}_{i,k} - \gamma \cdot \text{SE}_{i,k}$ (using bootstrap ensemble SEs) reduces upward allocation bias and improves held-out DR-OPE profit (`¥14.26M → ¥14.64M` at $\gamma = 0.30$).
