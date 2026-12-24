# Project 2: an analytics agent whose answers can be checked (DataMind Copilot)

Ask "why did GMV in East China fall last week?" and a language model will always name a cause and always quote numbers. This project builds the agent, and then measures how often the cause is real and whether the numbers are.

**The data is simulated.** `src/warehouse_builder.py` generates a 16-week shop: 433,582 sessions, 49,184 orders, 18,000 users, 100 products, 20 merchants. Weeks 1–9 are clean, weeks 10–16 contain six planted problems. Planting the problems is what makes scoring possible: the true cause is known. It also means the results describe this simulator, not a real company.

## How it works

1. **Route the question.** Refuse requests to change data. Decline questions the warehouse cannot answer.
2. **Retrieve metric definitions** from 42 documents (BM25 + BGE embeddings + reranker), so that "GMV" excludes cancelled and refunded orders.
3. **Write one read-only SQL query** (checked with `sqlglot`, repaired if it fails) and, in parallel, **run a deterministic attribution engine**: GMV decomposition, then a significance test for every slice.
4. **Write the report** from that evidence only.
5. **Check every number** in the report against the evidence. If one fails, the model gets one chance to fix it.

Architecture and formulas: [docs/ARCHITECTURE_AND_EVAL.md](docs/ARCHITECTURE_AND_EVAL.md).

## Results

### 1. Naming causes only when there is one

Without a test, an engine that reports the largest drop names a cause every week. A slice is now named only if its change is at least 3 standard errors, after correcting for the number of slices compared (BH-FDR).

240 random order drops were injected into the clean weeks (random week, region, one or two slices, 40–80% of the slice's orders removed), plus 40 region-weeks with nothing injected:

| | Named causes that are right | Causes found when over 8% of orders are lost | Clean region-weeks with a false alarm |
| :--- | :---: | :---: | :---: |
| Largest drop per dimension | 26.9% | 98.2% | 40 of 40 |
| With the significance gate | **96.7%** | 84.2% | **0 of 40** |

Small problems are missed on purpose: below 3% of orders, 1% are found. This test uses a fast copy of the gate for order counts. The engine itself, on every metric it supports, 240 injections each:

| Metric | Named causes that are right | Causes found, slice over 8% of orders | Clean region-weeks with a false alarm |
| :--- | :---: | :---: | :---: |
| GMV | 98.4% | 89.3% | 0 of 40 |
| Average order value | 89.4% | 68.1% | 1 of 40 |
| Gross margin | 90.5% | 88.1% | 3 of 40 |
| Refund rate | 95.3% | 67.2% | 0 of 40 |
| Conversion rate | 84.6% | 96.3% | 0 of 40 |

![Significance gate](outputs/figures/01_blind_240_anomaly_gating_eval.png)

### 2. Checking the numbers

The first checker accepted a number if anything in the evidence was within 2.5%. With hundreds of numbers in the evidence, almost everything passed. A number now has to match in unit, at the precision written, in direction, and in metric when both sides name one.

| Wrong input | First version let through | Now |
| :--- | :---: | :---: |
| Random percentage with two decimals | 97.1% | **1.8%** |
| Random percentage with one decimal / none | 97.0% / 96.9% | 11.4% / 28.0% |
| True number, direction reversed ("up" for "down") | 35 of 35 | **1 of 35** |
| True number of another metric | 170 of 170 | 10 of 170 |
| One figure changed in a real model-written report | 192 of 303 | **22 of 303** |
| One direction reversed in a real report | 29 of 29 | **2 of 29** |

On the 100 unmodified reports it flags one of 1,084 numbers, and that one is wrong.

It does not catch a correct number attached to the wrong slice, or a conclusion that no number supports.

![What the number checker lets through, and retrieval](outputs/figures/02_verifier_adversarial_and_retrieval.png)

### 3. Does each part of the agent help?

26 questions (8 metric definitions, 6 SQL, 6 "why did it change", 4 unanswerable, 2 destructive), five configurations, one run each:

| Configuration | Correct | Root-cause F1 | Cost per question | Model time, 95th percentile |
| :--- | :---: | :---: | :---: | :---: |
| A. Table schema only | 20 of 26 | 83% | 2.11¢ | 19.8 s |
| B. + retrieved definitions | 25 of 26 | 80% | 2.21¢ | 22.1 s |
| C. + SQL guard and retry | 24 of 26 | 67% | 2.16¢ | 20.3 s |
| D. + attribution engine, number checker | 26 of 26 | 94% | 1.60¢ | 12.0 s |
| E. + small model for simple steps, parallel | 26 of 26 | 94% | **0.90¢** | 10.6 s |

- **Definitions matter most.** Five of A's six mistakes are wrong definitions, such as cancelled orders in the refund rate or refunded orders in GMV. The sixth names the wrong cause.
- **The engine pays for itself.** On "why" questions the model no longer has to find the cause in SQL. Its queries shrink from about 2,300 to 700 characters, and the cost per question from 5.9¢ (C) to 3.5¢ (D).
- **The gap between B and E is one question,** well within chance for one run of 26. What the table does show is that E costs 57% less than A without answering fewer questions correctly.

All configurations are scored by the same rules; see the top of [`src/evaluator.py`](src/evaluator.py). Costs are estimated from token counts and list prices. Model time leaves out SQL execution and retrieval, so it does not show what running SQL and attribution in parallel saves.

![Five configurations](outputs/figures/03_copilot_5way_uniform_ablation.png)

### 4. Two traps

- **A cause cannot come after its effect.** In week 16 the promised delivery time shown on the product page rose from 1.5 to 5.8 days (before ordering) and late shipments rose from 0.1% to 14.4% (after ordering). Only the first can explain the lower conversion that week. The engine keeps the two apart.
- **Simpson's paradox.** In week 10 conversion rose from 11.38% to 12.52% while it fell in all four user segments, because high-value customers went from 20% to 48% of traffic. Configurations B and C measured conversion per user instead of per session and concluded that there was no paradox. D and E got it right.

![East China week 16 and the week 10 paradox](outputs/figures/04_east_china_and_simpsons_paradox.png)

## Limits

- One run per configuration. Repeating it 3–5 times would show how much of the difference is luck.
- The reports in `outputs/` were written with the earlier checker and the earlier AOV and margin tests. They were scored again with the current rules, not written again.
- Orders in the simulator vary less from week to week than in a real business. On real data the threshold should be set from the past variation of each slice.
- One retrieved document (`SOP_GEO_01`) says that South China is strong in livestreaming and beauty, and that the Southwest reacts to social referral. These are the answers to `ATTR_02` and `ATTR_05`, and B to E can see them.
- Question `ATTR_05` says that GMV surged. It fell by 17.5%. D and E say so, B and C do not notice. The scoring ignores this.

## Run it

```bash
python -m project2_analytics_copilot.eval.run_eval                 # everything; the agent part needs the Claude CLI
python -m project2_analytics_copilot.eval.rescore_saved_reports    # score the saved reports again, no model needed
```
