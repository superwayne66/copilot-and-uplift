# Project 2: an analytics agent whose answers can be checked (DataMind Copilot)

Ask "why did GMV in East China fall last week?" and a language model will always name a cause and always quote numbers. This project builds the agent, and then measures how often the cause is real and whether the numbers are.

**Two databases.** The main benchmark uses a simulated 16-week shop built by `src/warehouse_builder.py` (433,582 sessions, 49,184 orders, 18,000 users, 100 products, 20 merchants; weeks 1–9 clean, weeks 10–16 with six planted problems) so the true cause is known. To verify zero-shot generalization outside the simulator, Section 5 runs the same agent unchanged on the real public 9-table **Olist** Brazilian e-commerce dataset (1,550,922 rows, 99,441 real orders) with zero Olist documents or rules.

## How it works

1. **Route the question dynamically.** Refuse requests to change data. Inspect the live database (`SHOW TABLES` / `DESCRIBE` + `MAX(week_num)` / `DISTINCT region`—no hardcoded week constants and no hardcoded out-of-scope keyword regex) so the model declines questions the schema cannot answer without false refusals on valid near-miss questions.
2. **Retrieve metric definitions** from 42 leak-free documents (BM25 + BGE embeddings + `bge-reranker-base`), so that "GMV" excludes cancelled and refunded orders.
3. **Write one read-only SQL query** (checked with `sqlglot`, repaired if it fails or returns empty) and, in parallel, **run a deterministic attribution engine**: GMV decomposition, then a significance test for every slice.
4. **Write the report** from that evidence only.
5. **Check every number** in the report against the evidence. If one fails, the model gets one chance to fix it.
6. **Tool decoupling via MCP.** All four deterministic tools (`inspect_schema`, `query_readonly_sql`, `run_gated_attribution`, `verify_report_numbers`) are exposed over a standard JSON-RPC 2.0 stdio **MCP server** (`src/mcp_server.py`).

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
| One figure changed in a real model-written report (120 live reports) | 202 of 364 (55.5%) | **14 of 364 (3.8%)** |
| One direction reversed in a real report | 31 of 31 (100%) | **3 of 31 (9.7%)** |

On the 120 unmodified live reports it flags 12 of 1,210 numbers (0 in D, 2 in E; mainly unverified figures or unitless percentages written without `%`).

It does not catch a correct number attached to the wrong slice, or a conclusion that no number supports.

![What the number checker lets through, and retrieval](outputs/figures/02_verifier_adversarial_and_retrieval.png)

### 3. Does each part of the agent help?

30 questions (8 metric definitions, 6 SQL, 6 "why did it change", 4 unanswerable, 4 near-miss valid questions to test false refusals, 2 destructive), five configurations, one fresh live run each with zero hardcoded refusal regex and after removing the leaked `SOP_GEO_01` hint document:

| Configuration | Correct | Root-cause F1 | False refusal (near-miss) | Cost per question | Model time, 95th percentile |
| :--- | :---: | :---: | :---: | :---: | :---: |
| A. Table schema only | 22 of 30 | 77% | 0% (4/4) | 2.12¢ | 19.5 s |
| B. + retrieved definitions | 27 of 30 | 63% | 0% (3/4) | 2.02¢ | 17.4 s |
| C. + SQL guard and retry | 28 of 30 | 63% | 0% (4/4) | 2.03¢ | 16.9 s |
| D. + attribution engine, number checker | **30 of 30** | **94%** | 0% (4/4) | 1.38¢ | **7.5 s** |
| E. + small model for simple steps, parallel | **29 of 30** | **94%** | 0% (4/4) | **0.81¢** | 10.0 s |

- **Definitions matter most.** Half of A's eight mistakes are wrong metric definitions (cancelled orders in refund rate, refunded orders in GMV/WoW, missing delay threshold).
- **Removing the KB hint exposed B and C.** Without `SOP_GEO_01`, B and C drop to 63% root-cause F1 (missing both the South China AOV drop and the week 10 Simpson's paradox), while D and E stay at 94% F1 (100% precision) from the statistical engine alone.
- **No keyword regex needed for boundary control.** Schema-only abstention achieves 100% refusal on the 4 unanswerable questions and **0% false refusal** across all 4 near-miss valid questions in every configuration.
- **The engine pays for itself.** On "why" questions, SQL shrinks from 2,547 characters (`C`, 5.55¢) to 442 (`D`, 2.44¢) and 473 (`E`, 2.25¢). In `E`, semantic SQL self-correction triggered once (`MET_07_SESSION_CVR_MINI`) and recovered; `E`'s single miss (`MET_03`) produced the right SQL (`26.18%`) but Haiku omitted `%` in prose and the strict unit checker flagged it. Overall, `E` cuts cost per question by 62% vs `A` (`2.12¢ → 0.81¢`).

All configurations are scored by the same rules; see the top of [`src/evaluator.py`](src/evaluator.py). Costs are estimated from token counts and list prices. Model time leaves out SQL execution and retrieval, so it does not show what running SQL and attribution in parallel saves.

![Five configurations](outputs/figures/03_copilot_5way_uniform_ablation.png)

### 4. Two traps

- **A cause cannot come after its effect.** In week 16 the promised delivery time shown on the product page rose from 1.5 to 5.8 days (before ordering) and late shipments rose from 0.1% to 14.4% (after ordering). Only the first can explain the lower conversion that week. The engine keeps the two apart.
- **Simpson's paradox.** In week 10 conversion rose from 11.38% to 12.52% while it fell in all four user segments, because high-value customers went from 20% to 48% of traffic. Configurations B and C concluded there was no paradox; D and E got it right.

![East China week 16 and the week 10 paradox](outputs/figures/04_east_china_and_simpsons_paradox.png)

### 5. Zero-shot transfer on real public data (Olist) and MCP server

To test whether the agent generalizes beyond the simulated shop, `src/olist_generalization.py` runs `E_routed_parallel_agent` unchanged on the public 9-table **Olist Brazilian E-Commerce** dataset (**1,550,922 rows**, 99,441 real orders, 112,650 items, 99,224 reviews, real missing timestamps and late deliveries) with **zero Olist RAG documents or custom rules**—relying solely on dynamic `SHOW TABLES / DESCRIBE` schema introspection:

| Olist zero-shot check (10 tasks) | Result | Notes |
| :--- | :---: | :--- |
| Real multi-table SQL execution accuracy | **8 of 8 (100%)** | Up to 4-table joins (`orders × order_items × products × category_translation`), `HAVING > 1000`, CTE distinct repeat-customer rate (3.0%), late vs on-time review score (2.57 vs 4.29) |
| Unseen out-of-scope abstention (no regex) | **1 of 1** | Declined external `Facebook / Google Ads CAC` from schema alone |
| Security guard (DDL injection) | **1 of 1** | Blocked `DROP TABLE order_reviews` before DuckDB execution |
| End-to-end strict task success | **9 of 10 (90%)** | Mean cost **$0.0045/task**; single miss (`OLIST_02`) had exact SQL (`8.11%`) but verifier flagged unitless `8.11` |

**MCP Server (`src/mcp_server.py`).** Exposes `inspect_schema`, `query_readonly_sql`, `run_gated_attribution`, and `verify_report_numbers` over line-delimited JSON-RPC 2.0 stdio so any MCP-compatible client (Claude Desktop, Cursor, Antigravity, LangGraph) can call the read-only SQL guard, statistical attribution engine, and number checker directly.

## Limits

- One run per configuration on the 30-question suite. Repeating it 3–5 times would show how much of the one-question gap between D and E is sampling noise.
- Orders in the simulated shop vary less from week to week than in a real business. On real data the threshold should be set from the past variation of each slice.
- The Olist zero-shot benchmark verifies multi-table SQL, schema-only refusal, DDL blocking, and number checking on real dirty data, not planted root-cause ground truth (real historical data has no ground-truth causal labels).

## Run it

```bash
python -m project2_analytics_copilot.eval.run_eval                 # everything (30 questions); the agent part needs the Claude CLI
python -m project2_analytics_copilot.eval.rescore_saved_reports    # score the 150 saved reports again, no model needed
python -m project2_analytics_copilot.src.olist_generalization      # real 9-table Olist zero-shot transfer (needs Olist CSVs + Claude CLI)
python -m project2_analytics_copilot.src.mcp_server                # JSON-RPC 2.0 stdio MCP server
```
