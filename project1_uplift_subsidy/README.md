# Project 1: when does uplift modeling beat a simple rule?

An uplift model predicts who changes their behavior because of a coupon, not who will buy anyway. It is more work than a rule or a plain conversion model. This project tests, on four datasets, when that work pays off.

| | Data | Finding |
| :--- | :--- | :--- |
| **Act I** | Hillstrom email experiment, 64,000 users, randomized | A one-line category rule does as well as machine learning (7.81 vs 7.68 extra visits per 100 users, p = 0.44) |
| **Act II** | Criteo ads, 13,979,592 rows, randomized | Uplift models tie a plain visit model (p = 0.99) |
| **Act III** | Alibaba Lazada vouchers, 926,669 biased log rows, tested on a randomized trial of 181,669 users | The logs overstate the effect 12.6 times. Correcting for who received vouchers removes most of the error; grounding on a 5% RCT cuts 10-decile calibration error by 46% (0.91 → 0.49 points) while keeping the log ranking |
| **Act IV** | Simulated 5 / 10 / 20 RMB coupons with a 10M RMB monthly budget | 16-cell lookup tables earn 92% to 101% of what the uplift model earns |

## Act I. Hillstrom: check the sample size before the model

- The experiment is sound: sample ratio p = 0.90, false-positive rate 4.4% over 1,000 A/A splits, largest covariate imbalance 0.013.
- Mailing everyone breaks even: $0.02 net per user, 95% CI −$0.08 to +$0.12.
- Six cross-fitted runs compare the uplift policy with ranking by purchase probability. The uplift policy earns $0.008 less per user on average, and no run shows a significant difference. Detecting a gain of $0.029 per user would take about **863,000 users**. The experiment has 64,000.
- On visits, *"bought only women's items → women's email, everyone else → men's email"* brings 7.81 extra visits per 100 users. Five-fold machine learning brings 7.68. **The rule is the one to ship.**

![Act I](outputs/figures/02_hillstrom_forensic_audit.png)

## Act II. Criteo: more data does not help if buyers are the persuadable ones

- 1M rows to train, 500k held out. Qini: T-Learner 1,534, plain visit model 1,523, difference not significant (p = 0.99).
- On conversions the plain model is ahead of the X-Learner (208 vs 152).
- Both concentrate the effect well: the top tenth gains 5.96 percentage points, tenths 3 to 9 almost nothing. At 30% coverage the policy brings 2.9 times the extra visits of random targeting.
- DR-OPE, which combines a model with the randomization, estimates policy value with 17% less standard error than SNIPS.

![Act II](outputs/figures/03_criteo_1_5m_qini_and_deciles.png)

## Act III. Lazada: learning from logs in which vouchers were targeted

Lazada gave vouchers to users who were likely to buy. In its logs, 5.66% of users with a voucher convert and 0.94% of the others, a difference of **4.72** percentage points. A separate randomized trial puts the effect at **0.37** (95% CI 0.20 to 0.54).

Seven models are trained on the logs only and judged on the trial only. Each is trained five times with different random seeds:

| Model | Error of the average effect (points) | Qini on the trial, mean of 5 runs (range) | Extra conversions per 100 users, top 30% get vouchers |
| :--- | :---: | :---: | :---: |
| **DR-Learner** | 0.42 | **76** (63–83) | **0.282** |
| Plain conversion model | – | 70 (66–72) | 0.251 |
| DR-Learner, overlap weights | 0.43 | 64 (55–71) | 0.243 |
| T-Learner, inverse-propensity weights | 1.00 | 56 (45–71) | 0.240 |
| S-Learner, no correction | 0.68 | 52 (31–65) | 0.240 |
| X-Learner | 0.37 | 47 (29–61) | 0.227 |
| T-Learner, no correction | 0.71 | 26 (20–30) | 0.196 |
| Treated minus control in the logs | 4.35 | – | – |
| Random targeting | – | 0 | 0.112 |

**What holds up in all five runs.** The error of the average effect falls from 4.35 points to about 0.42 with the DR-Learner. Giving vouchers to its top 30% brings 2.4 to 2.6 times the extra conversions of random targeting (p ≤ 0.002 in each run), about three quarters of the effect of giving everyone a voucher.

**What does not.** The DR-Learner ranks first in 4 of 5 runs, but it is not significantly better than a plain conversion model (p = 0.80 with predictions averaged over the runs). It does rank users better than the uncorrected T-Learner (p = 0.04). At a fixed coverage even that gain is uncertain. In the first run, p < 0.05 appears at one of six coverage levels and disappears after correcting for the six tests:

| Share of users with a voucher | DR-Learner | T-Learner, no correction | p | p, Holm | Plain model | p | p, Holm |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 10% | 0.145 | 0.125 | 0.54 | 0.97 | 0.153 | 0.84 | 1.00 |
| 20% | 0.261 | 0.191 | 0.08 | 0.40 | 0.204 | 0.14 | 0.83 |
| 30% | 0.291 | 0.200 | **0.035** | 0.21 | 0.248 | 0.24 | 1.00 |
| 50% | 0.298 | 0.233 | 0.15 | 0.59 | 0.310 | 0.74 | 1.00 |
| 70% | 0.337 | 0.292 | 0.32 | 0.97 | 0.331 | 0.88 | 1.00 |
| 100% | 0.337 | 0.374 | 0.34 | 0.97 | 0.374 | 0.34 | 1.00 |

Three more things to know:

- **The trial users are not the log users.** 3.52% of them convert, against 1.99% in the logs. Adjusting the logs for who received a voucher (AIPW) gives an effect of 0.59 for the log users themselves. For the same users, the raw logs therefore overstate the effect about 8 times, not 12.6. This assumes that the 83 features capture how vouchers were targeted.
- **Weighting does not restore full balance.** Before weighting, 67 of 83 features differ by more than 0.1 standard deviations between users with and without a voucher. Inverse-propensity weights leave 55, overlap weights 30. The average difference with overlap weights is 0.087, below the usual limit of 0.10, but the largest is 0.206.
- **Compared with the paper.** On the normalized scale (`qini_auc_score` in [scikit-uplift](https://github.com/maks-sh/scikit-uplift)) the DR-Learner scores 0.023 on average. The [paper that released the data](https://arxiv.org/abs/2207.09920) reports 0.034 for its best model and 0.023 for an X-Learner. Its public [evaluation script](https://github.com/kailiang-zhong/DESCN/blob/main/eval4real_data.py) keeps the checkpoint that scores best on the trial itself, which flatters the result. A difference between two models on this trial is uncertain by about ±0.015, so the results here neither beat nor contradict the paper.

![Act III](outputs/figures/08_lazada_observational_debiasing_rct.png)

### Act IIIb. Grounding biased logs with a 5% randomized holdout (Experimental Grounding)

Even after DR-Learner debiasing on 926,669 logs, unobserved targeting factors and extreme propensity scores (AUC 0.936) leave a residual gap: mean predicted uplift is +0.82 points against +0.36 on the trial, and 10-decile calibration error (ECE) is 0.91 points (top decile predicted +5.91 vs observed +1.32 points). This step tests whether a small permanent randomized holdout—5% of the trial (**9,083 users**) used to calibrate the log-trained model, judged on the remaining 95% (**172,586 untouched users**) across five random seeds—fixes calibration without throwing away the ranking learned from 927k logs (`src/lazada_data_fusion.py`):

| Method (mean of 5 seeds on 95% untouched RCT) | ATE error (points) | 10-decile ECE (points) | Qini (range) | Top-30% DR-OPE / 100 |
| :--- | :---: | :---: | :---: | :---: |
| Biased logs only (`Obs_DR_Only`) | 0.46 | 0.91 | **77.4** (69–87) | 0.284 |
| 5% RCT only (`RCT_5pct_Only`, 9,083 users) | 0.30 | 2.62 | 26.3 (10–46) | 0.186 |
| Logs + 5% RCT affine recalibration (`Fusion_Affine`) | 0.34 | **0.49** (−46%) | **77.4** (69–87) | 0.284 |
| Logs + 5% RCT isotonic recalibration (`Fusion_Isotonic`) | 0.34 | 0.52 (−43%) | 66.0 (48–90) | **0.343** |
| Logs + 5% RCT residual ridge (`Fusion_KPS_Ridge`) | 0.32 | 1.03 | 61.7 (28–90) | 0.239 |

- **Why keep both the logs and the holdout.** Training on the 5% RCT alone loses 66% of Qini (`77.4 → 26.3`, trailing fusion on 5 of 5 seeds by +27 to +76 Qini points) and blows up decile calibration error to 2.62 points. Recalibrating the log-trained DR-Learner on the same 5% holdout preserves 100% of the ranking while cutting 10-decile ECE by 46% (`0.91 → 0.49` points).
- **Holdout size matters (0% → 10% sweep on a fixed 85% evaluation set).** At 0% anchor (logs only), ATE error is `0.44` points and ECE is `0.88`; at 5% (9,083 users), `0.33` and `0.42`; at 10% (18,167 users), **`0.17`** (−62%) and **`0.38`** (−57%), whereas training on the 10% RCT alone still yields unstable Qini (−39.3).
- **Finite-sample limit.** A single 9,083-user anchor has an ATE standard error of ~0.38 points (binomial noise at 3.5% conversion), so mean-level error still fluctuates across individual seeds (SD 0.44 points) and 1%–2% anchors are too noisy for two-parameter slope recalibration. In practice, a 5%–10% holdout is the minimum needed to anchor both level and slope reliably.

![Act IIIb](outputs/figures/09_lazada_rct_data_fusion.png)

## Act IV. Simulated coupons: how much of the gain needs a model?

Public experiments do not contain several coupon values, so this act simulates them on Hillstrom's real users: frequent buyers who redeem coupons they did not need, undecided users who react, and some who react badly. The simulator knows the true profit of every policy.

True monthly profit, RMB million, mean of six simulated datasets:

| Policy | Profit | Share of the uplift model |
| :--- | :---: | :---: |
| 5 RMB for everyone | 6.33 | 40% |
| 5 RMB for everyone except the best customers | 7.84 | 50% |
| Lookup table: 6 RFM segments | 13.55 | 86% |
| Lookup table: recency quartile × spend quartile | 14.58 | 92% |
| Lookup table: 3-month recency band × spend quartile | **16.02** | 101% |
| Uplift model (DR-Learner) | **15.82** | 100% |
| Best possible | 17.48 | 110% |

A lookup table holds the average spend and redemption rate per segment and coupon in the training data. It uses the same budget solver as the model. Most of the gain over "5 RMB for everyone" therefore comes from choosing coupon values per segment, not from machine learning. The simulator writes its effects mostly on recency and spend, which favors these tables. On real data the order may differ, and a table is the baseline a model has to beat first.

- **Budget solver.** Bisection on the price of the budget comes within 0.003% of the exact integer program for 12,800 users, in 6.5 ms instead of 4.7 s. One million users take 0.73 s.
- **Penalizing uncertain estimates** (effect − γ × standard error) makes the model's own forecast more realistic, from 18% too high to 4% at γ = 0.5. It does not raise the true profit (15.79 at γ = 0, 15.69 at γ = 0.5).

![Act IV](outputs/figures/05_trackB_fair_baselines_and_winners_curse.png)

## Run it

```bash
python -m project1_uplift_subsidy.run_pipeline               # Hillstrom is included; acts without data keep their saved results
python -m project1_uplift_subsidy.src.lazada_debias          # Act III alone, five seeds
python -m project1_uplift_subsidy.src.lazada_data_fusion     # Act IIIb alone, five seeds (5% RCT grounding + anchor sweep)
```

Criteo and Lazada have to be downloaded; the links are at the top of [`run_pipeline.py`](run_pipeline.py).

More detail: [decision report](docs/EXECUTIVE_DECISION_REPORT.md), [methods](docs/METHODOLOGY.md).
