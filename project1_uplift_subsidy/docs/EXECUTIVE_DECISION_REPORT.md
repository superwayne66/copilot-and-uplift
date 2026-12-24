# Decision report: when to use uplift modeling for coupons

**Recommendation.** Start with a segment lookup table and a randomized holdout. Move to an uplift model when it beats that table in a test large enough to tell them apart. Do not estimate the effect of coupons from logs without correcting for who received them.

The evidence comes from three public datasets and one simulation. Details and limits are in the [project README](../README.md).

## 1. Is the test large enough, and does a rule do the job?

Hillstrom email experiment, 64,000 users.

- Mailing everyone breaks even ($0.02 net per user, 95% CI −$0.08 to +$0.12).
- The uplift policy does not beat ranking by purchase probability: −$0.008 per user on average over six runs, none of them significant. Verifying a gain of $0.029 per user takes about 863,000 users.
- A one-line rule on past category purchases matches machine learning on visits (7.81 vs 7.68 per 100 users, p = 0.44).

**Decision:** ship the rule. Run the power calculation before the next model comparison.

## 2. Will more data make the uplift model win?

Criteo ads, 13.98M rows, 500k held out.

- The uplift model ties a plain visit model (p = 0.99) and trails it on conversions.
- Both find the same users: the top tenth holds most of the effect.

**Decision:** where likely visitors are also the persuadable ones, use the plain model. It is cheaper and equally good.

## 3. Can we learn from logs in which coupons were targeted?

Alibaba Lazada vouchers, 926,669 log rows, checked against a randomized trial of 181,669 users.

- The logs suggest that a voucher adds 4.72 points of conversion. The trial shows 0.37 (95% CI 0.20 to 0.54), 12.6 times less. For the same users, the raw logs overstate the effect about 8 times.
- A DR-Learner trained on the logs brings the estimate to 0.8. Sending vouchers to its top 30% brings 2.4 to 2.6 times the extra conversions of random targeting in five training runs (p ≤ 0.002 each).
- It is not significantly better than a plain conversion model (p = 0.80).
- **Why a 5%–10% permanent holdout pays off (`Act IIIb`).** Training on a 5% holdout (9,083 users) alone loses 66% of Qini (77.4 → 26.3), while using biased logs alone leaves 0.91 points of 10-decile calibration error. Grounding the log-trained DR-Learner on that 5% holdout keeps 100% of the log ranking (Qini 77.4) while cutting decile calibration error by 46% (0.91 → 0.49 points); at 10% holdout, average-effect error falls 62% (0.44 → 0.17 points).

**Decision:** correct for targeting, keep a 5%–10% randomized holdout to recalibrate levels and slopes, and do not promise a ranking gain over the current conversion model yet.

## 4. How should a budget be split across coupon values?

Simulated 5 / 10 / 20 RMB coupons, 4 million users, 10M RMB per month.

- 5 RMB for everyone except the best customers: 7.8M RMB true monthly profit.
- A 16-cell table of recency and spend: 14.6 to 16.0M.
- Uplift model: 15.8M. Best possible: 17.5M.
- The budget solver handles one million users in 0.73 s.

**Decision:** test several coupon values per segment first. That is where most of the gain is, and it needs no model. This result is simulated and should be confirmed on real coupon data.

## Before rollout

- Keep a permanent randomized holdout (5% of users) to measure the true effect.
- Track repeat purchases after 30 days and the refund rate, not only short-term profit.
- Recompute the price of the budget daily, so that spending stays on plan.
