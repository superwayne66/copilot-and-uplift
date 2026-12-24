# CausalGrowth & DataMind

Two data science projects with one question in common: **the model gave an answer, but is it right?**

**Live Interactive Demo:** [copilot-and-uplift-dytmzhw56cyts4hy5sy8zc.streamlit.app](https://copilot-and-uplift-dytmzhw56cyts4hy5sy8zc.streamlit.app/) *(no login or API key needed — includes all results and the live Lagrangian dual budget simulator)*

| Project | Question | What came out |
| :--- | :--- | :--- |
| **[1. Uplift modeling for coupons](project1_uplift_subsidy/README.md)** | When does a model that predicts *who reacts to a coupon* beat a simple rule? | • Alibaba Lazada's voucher logs overstate the effect **12.6 times**: +4.72 points of conversion in the logs, +0.37 in a randomized trial of 181,669 users. For the same users the factor is about 8.<br>• A DR-Learner trained on those logs cuts the error from 4.35 to 0.42 points. Vouchers for its top 30% bring **2.4 to 2.6 times** the extra conversions of random targeting in five training runs (p ≤ 0.002 each). Its lead over a plain conversion model is not significant (p = 0.80).<br>• Grounding that log-trained model on a **5% randomized holdout** (9,083 users) cuts 10-decile calibration error by **46%** (0.91 to 0.49 points over five seeds) while keeping the log ranking (Qini 77.4 vs 26.3 for training on the 5% trial alone); at 10% holdout the average-effect error drops from 0.44 to 0.17 points.<br>• In a 64,000-user email experiment, **a one-line rule does as well as machine learning** (7.81 vs 7.68 extra visits per 100 users, p = 0.44).<br>• With simulated coupons, 16-cell lookup tables earn 92% to 101% of what the uplift model earns. |
| **[2. An analytics agent whose answers can be checked](project2_analytics_copilot/README.md)** | Can a language model explain why a metric moved without inventing causes or numbers? | On a simulated shop with planted problems, so the true cause is known:<br>• A significance gate raises the share of named causes that are right from **27% to 97%** and removes the false alarms on clean weeks (40 of 40 → 0 of 40).<br>• A rewritten number checker lets through **1.8%** of random percentages (first version: 97.1%) and notices 96% of single changed figures in real model output (first version: 45%).<br>• On **30 questions** (no hardcoded refusal regex, no leaked hint document, including 4 near-miss valid questions with **0% false refusal**), cost per question falls from 2.1 to 0.8 US cents while raising accuracy from 22/30 (schema only) to **30/30** (D) and **29/30** (E, routed).<br>• Zero-shot on the real 9-table **Olist** Brazilian e-commerce database (1,550,922 rows, zero Olist docs or rules): **8 of 8** multi-table SQL queries right, **9 of 10** end-to-end (including schema-only refusal and DDL blocking), with tools exposed over a standard **MCP server** (`src/mcp_server.py`). |

**Data.** Hillstrom (included), Criteo Uplift v2.1, Alibaba Lazada, and Olist Brazilian E-Commerce (Project 2 zero-shot transfer) are public datasets of real users. Project 2's 6-table shop and the coupon values in Project 1, Act IV, are simulated.

![Project 1, Act III: biased logs against a randomized trial](project1_uplift_subsidy/outputs/figures/08_lazada_observational_debiasing_rct.png)
![Project 1, Act IIIb: 5% RCT grounding of biased logs](project1_uplift_subsidy/outputs/figures/09_lazada_rct_data_fusion.png)
![Project 2: what the number checker lets through](project2_analytics_copilot/outputs/figures/02_verifier_adversarial_and_retrieval.png)

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest                                                             # about 15 seconds
python -m project1_uplift_subsidy.run_pipeline                     # works on a fresh clone; acts whose data is missing are skipped
python -m project1_uplift_subsidy.src.lazada_data_fusion           # Act IIIb alone: 5-seed 5%-RCT experimental grounding
python -m project2_analytics_copilot.eval.rescore_saved_reports    # score the 150 saved agent runs again, no model needed
python -m project2_analytics_copilot.eval.run_eval                 # full 30-question evaluation, needs the Claude CLI
python -m project2_analytics_copilot.src.olist_generalization      # real 9-table Olist zero-shot transfer, needs Olist CSVs + Claude CLI
python -m project2_analytics_copilot.src.mcp_server                # JSON-RPC 2.0 stdio MCP server for DuckDB + gated attribution + verifier
streamlit run dashboard/app.py                                     # interactive results and budget simulator
```

**Deploy the interactive demo on Streamlit Community Cloud (no API key required for Tabs 1, 2, and 4):**
1. Open [share.streamlit.io](https://share.streamlit.io) and connect `superwayne66/copilot-and-uplift` (`main` branch).
2. Set **Main file path** to `dashboard/app.py` (Streamlit Cloud picks up `dashboard/requirements.txt` and `.streamlit/config.toml` automatically).

`pytest` also checks that the numbers in the README files match the saved results.

## Layout

```text
project1_uplift_subsidy/
  run_pipeline.py            the acts, one after the other
  src/ab_experiment.py       sample ratio, A/A tests, CUPED, power
      hillstrom_audit.py     Act I    six cross-fitted runs, one-line rule
      criteo_scale.py        Act II   13.98M rows, five models
      lazada_debias.py       Act III  biased logs -> randomized trial, seven models, five seeds
      lazada_data_fusion.py  Act IIIb biased logs + 5% RCT experimental grounding, five seeds
      optimizer.py           Act IV   budget allocation: integer program and Lagrangian dual
      lookup_benchmark.py             lookup tables against the uplift model
      uplift_models.py, evaluation.py  S/T/X/DR-Learner; Qini, SNIPS, DR-OPE, paired tests
  docs/                      decision report, methods
project2_analytics_copilot/
  src/warehouse_builder.py   the simulated shop and its planted problems
      attribution_engine.py  GMV decomposition, significance gate
      verifier.py            number checker
      agent.py               LangGraph flow: dynamic schema route, retrieve, query + attribute, report, check, repair
      mcp_server.py          JSON-RPC 2.0 stdio MCP server exposing schema, SQL guard, attribution, and verifier
      olist_generalization.py real 9-table Olist zero-shot transfer benchmark
      sql_guard.py, retriever.py, knowledge_base.py, llm_client.py
      blind_eval.py          blind tests of the engine and the checker
      evaluator.py           scoring rules for the 30 questions
  eval/                      questions, full run, re-scoring
  docs/                      architecture and evaluation
dashboard/app.py             Streamlit app (with lean dashboard/requirements.txt)
.streamlit/config.toml       Streamlit theme and cloud settings
tests/test_core.py
```
