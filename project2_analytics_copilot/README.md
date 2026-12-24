# Project 2: an analytics agent whose answers can be checked (DataMind Copilot)

Ask "why did GMV in East China fall last week?" and a language model will always name a cause and always quote numbers. This project builds the agent, and then measures how often the cause is real and whether the numbers are.

**Two databases.** The main benchmark uses a simulated 16-week shop built by `src/warehouse_builder.py`: 433,582 sessions, 49,184 orders, 18,000 users, 100 products, 20 merchants. Weeks 1–9 are clean, weeks 10–16 contain six planted problems, so the true cause is known. It also means that the results describe this simulator, not a real company. Section 5 runs the same agent on Olist, a public database of a real Brazilian marketplace.

## How it works

1. **Route the question.** Refuse requests to change data. Read the live schema, so that the model can decline questions the database cannot answer. There is no list of forbidden topics.
2. **Retrieve metric definitions** from 42 documents (BM25 + BGE embeddings + reranker), so that "GMV" excludes cancelled and refunded orders.
3. **Write one read-only SQL query** (checked with `sqlglot`, repaired if it fails or returns empty) and, in parallel, **run a deterministic attribution engine**: GMV decomposition, then a significance test for every slice.
4. **Write the report** from that evidence only.
5. **Check every number** in the report against the evidence. If one fails, the model gets one chance to fix it.

The four tools that need no model (schema, read-only SQL, attribution, number checker) are also available to other programs through an MCP server, `src/mcp_server.py`. The SQL tool cannot change data and cannot open files or web addresses.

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
| One figure changed in a real model-written report | 202 of 364 | **12 of 364** |
| One direction reversed in a real report | 31 of 31 | **3 of 31** |

On the 120 unmodified reports it flags 4 of 1,209 numbers, none of them in D or E. All four are correct: a ratio of two rates, and three shares of a decline that it cannot trace.

It skips week numbers, list numbers and whole numbers up to 20 without a unit. It does not catch a correct number attached to the wrong slice, or a conclusion that no number supports.

![What the number checker lets through, and retrieval](outputs/figures/02_verifier_adversarial_and_retrieval.png)

### 3. Does each part of the agent help?

30 questions, five configurations (8 metric definitions, 6 SQL, 6 "why did it change", 4 unanswerable, 4 that only look unanswerable, 2 destructive). The first columns show the committed run (used in the interactive demo); the right column adds **3 independent uncached runs** (450 total executions, `eval/run_multi_trial.py`):

| Configuration | Correct | Root-cause F1 | Cost per question | Model time, 95th percentile | 3 independent runs (range; mean cost) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| A. Table schema only | 23 of 30 | 77% | 2.12¢ | 19.5 s | 23.0 / 30 (22–24; 2.11¢) |
| B. + retrieved definitions | 28 of 30 | 63% | 2.02¢ | 17.4 s | 28.0 / 30 (28–28; 2.00¢) |
| C. + SQL guard and retry | 28 of 30 | 63% | 2.03¢ | 16.9 s | 28.3 / 30 (28–29; 2.03¢) |
| D. + attribution engine, number checker | 30 of 30 | 94% | 1.38¢ | 7.5 s | **30.0 / 30** (30–30; 1.43¢) |
| E. + small model for simple steps, parallel | 30 of 30 | 94% | **0.81¢** | 10.0 s | **29.7 / 30** (29–30; **0.78¢**) |

- **Definitions matter most.** Across all 3 runs, A misses 6–8 questions per run (consistently 0/3 on refund rate, merchant refund ranking, East China GMV, South China AOV, and Southwest margin).
- **The engine finds what SQL alone misses.** Across all 3 runs, B fails South China AOV (0/3) and Simpson's paradox (0/3) every single time; C misses Simpson's paradox 3/3 times and South China AOV 2/3 times. D and E get both right in all 3 runs (94.5% root-cause F1 every run).
- **It also pays for itself.** On "why" questions the SQL shrinks from 2,547 characters in C to 442 in D, and the cost per question from 5.55¢ to 2.44¢. Over 3 runs, E cuts mean cost per question by 63% vs A (2.11¢ → 0.78¢) while passing 89 of 90 question-runs (semantic SQL self-repair fired and recovered once per run, 3/3).
- **No configuration refuses too much or too little.** Across all 3 runs, all five decline the four unanswerable questions (100%) and answer the four that only look unanswerable (0% false refusal).

All configurations are scored by the same rules; see the top of [`src/evaluator.py`](src/evaluator.py). Costs are estimated from token counts and list prices. Model time leaves out SQL execution and retrieval, so it does not show what running SQL and attribution in parallel saves.

![Five configurations](outputs/figures/03_copilot_5way_uniform_ablation.png)

### 4. Two traps

- **A cause cannot come after its effect.** In week 16 the promised delivery time shown on the product page rose from 1.5 to 5.8 days (before ordering) and late shipments rose from 0.1% to 14.4% (after ordering). Only the first can explain the lower conversion that week. The engine keeps the two apart.
- **Simpson's paradox.** In week 10 conversion rose from 11.38% to 12.52% while it fell in all four user segments, because high-value customers went from 20% to 48% of traffic. Configurations B and C concluded there was no paradox; D and E got it right.

![East China week 16 and the week 10 paradox](outputs/figures/04_east_china_and_simpsons_paradox.png)

### 5. The same agent on a real database

`src/olist_generalization.py` runs configuration E unchanged on Olist: 9 tables, 1,550,922 rows, 99,441 real orders. It gets no Olist documents, only the live schema. All 8 SQL questions are right, with joins of up to four tables. The question about advertising cost, which the database cannot answer, is declined, and the request to drop a table is blocked. The mean cost is 0.45¢ per question.

The questions name the tables and columns to use. This tests SQL, refusals and number checking, not the interpretation of business terms. The attribution engine has not been tested on Olist.

## Limits

- Three independent uncached runs per configuration confirm the gaps are stable (`D` 30–30, `E` 29–30 vs `B` 28–28, `C` 28–29, `A` 22–24), though E's single miss in 90 question-runs (`NM_02_CAMPAIGN_BUDGET` on run 2) shows that routing simple queries to a smaller model can introduce occasional variance (~1%).
- The first committed run was scored again after the number checker stopped rejecting two kinds of correct figures: a percentage repeated without its % sign, and names such as `SKU_19` followed by the word for unit price. This moved A from 22 to 23, B from 27 to 28 and E from 29 to 30; runs 2 and 3 ran directly under the fixed checker.
- Orders in the simulator vary less from week to week than in a real business. On real data the threshold should be set from the past variation of each slice.
- No document says in which week or region something went wrong, but four of the six "why" questions retrieve a document that describes the same kind of problem. The document on the limits of the data names the topics of the four unanswerable and the four look-alike questions. A sees no documents and gets all eight right as well.
- `ATTR_04` asks for the device and the category behind a drop. D and E name the device and say that they have no figures by category. The scoring accepts this (F1 0.67).

## Run it

```bash
python -m project2_analytics_copilot.eval.run_eval                 # everything (30 questions); the agent part needs the Claude CLI
python -m project2_analytics_copilot.eval.run_multi_trial --trials 3 # 3 independent uncached runs across all 5 configs (needs Claude CLI)
python -m project2_analytics_copilot.eval.rescore_saved_reports    # score the 150 saved reports again, no model needed
python -m project2_analytics_copilot.src.olist_generalization      # section 5; needs the Olist files and the Claude CLI
python -m project2_analytics_copilot.src.mcp_server                # MCP server over standard input and output
```
