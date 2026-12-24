# CausalGrowth & DataMind

Two data science projects with one question in common: **the model gave an answer, but is it right?**

**[Open the interactive demo](https://copilot-and-uplift-dytmzhw56cyts4hy5sy8zc.streamlit.app/)** (in Chinese, no login or API key) · **[Watch the 75-second HD walkthrough video](https://github.com/superwayne66/copilot-and-uplift/raw/main/dashboard/demo/interactive_demo.mp4)** (`dashboard/demo/interactive_demo.mp4`, offline backup). You can plant a problem in the data and see whether the engine finds it, or change a number in a report and see whether the checker notices.

| Plant a problem | Check every number |
| :---: | :---: |
| ![The engine finds the category whose orders were removed](dashboard/screenshots/lab.png) | ![An altered figure is marked in a model-written report](dashboard/screenshots/checker.png) |

| Project | Question | What came out |
| :--- | :--- | :--- |
| **[1. Uplift modeling for coupons](project1_uplift_subsidy/README.md)** | When does a model that predicts *who reacts to a coupon* beat a simple rule? | • Alibaba Lazada's voucher logs overstate the effect **12.6 times**: +4.72 points of conversion in the logs, +0.37 in a randomized trial of 181,669 users. For the same users the factor is about 8.<br>• A DR-Learner trained on those logs cuts the error from 4.35 to 0.42 points. Vouchers for its top 30% bring **2.4 to 2.6 times** the extra conversions of random targeting in five training runs (p ≤ 0.002 each). Its lead over a plain conversion model is not significant (p = 0.80).<br>• In a 64,000-user email experiment, **a one-line rule does as well as machine learning** (7.81 vs 7.68 extra visits per 100 users, p = 0.44). |
| **[2. An analytics agent whose answers can be checked](project2_analytics_copilot/README.md)** | Can a language model explain why a metric moved without inventing causes or numbers? | On a simulated shop with planted problems, so the true cause is known:<br>• A significance gate raises the share of named causes that are right from **27% to 97%** and removes the false alarms on clean weeks (40 of 40 → 0 of 40).<br>• The number checker lets through **1.8%** of random percentages (first version: 97.1%) and notices 97% of single changed figures in real model output (first version: 45%).<br>• On 30 questions, the full agent answers **30** correctly and a model that sees only the table schema 23, at 0.8 instead of 2.1 US cents per question. Across **3 independent uncached runs** (450 executions), D scores **30–30** and E **29–30** (mean 0.78¢) vs **22–24** for schema-only A and **28–28** for retrieval-only B. |

**Data.** Hillstrom (included), Criteo Uplift v2.1, Alibaba Lazada and Olist are public datasets of real users. Project 2's warehouse and the coupon values in Project 1, Act IV, are simulated.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest                                                             # about 15 seconds
python -m project1_uplift_subsidy.run_pipeline                     # works on a fresh clone; acts whose data is missing are skipped
python -m project1_uplift_subsidy.src.lazada_data_fusion           # Act IIIb alone: how large must a randomized holdout be?
python -m project2_analytics_copilot.eval.rescore_saved_reports    # score the 150 saved agent runs again, no model needed
python -m project2_analytics_copilot.eval.run_eval                 # full 30-question evaluation, needs the Claude CLI
python -m project2_analytics_copilot.eval.run_multi_trial --trials 3 # 3 independent uncached runs (450 executions), needs the Claude CLI
python -m project2_analytics_copilot.src.olist_generalization      # the agent on the Olist database, needs the Olist files and the Claude CLI
python -m project2_analytics_copilot.src.mcp_server                # MCP server: schema, read-only SQL, attribution, number checker
streamlit run dashboard/app.py                                     # the demo, on your own machine
```

`pytest` also checks that the numbers in the README files match the saved results.

## Layout

```text
project1_uplift_subsidy/
  run_pipeline.py            the acts, one after the other
  src/ab_experiment.py       sample ratio, A/A tests, CUPED, power
      hillstrom_audit.py     Act I    six cross-fitted runs, one-line rule
      criteo_scale.py        Act II   13.98M rows, five models
      lazada_debias.py       Act III  biased logs -> randomized trial, seven models, five seeds
      lazada_data_fusion.py  Act IIIb how large a randomized holdout has to be
      optimizer.py           Act IV   budget allocation: integer program and Lagrangian dual
      lookup_benchmark.py             lookup tables against the uplift model
      uplift_models.py, evaluation.py  S/T/X/DR-Learner; Qini, SNIPS, DR-OPE, paired tests
  docs/                      decision report, methods
project2_analytics_copilot/
  src/warehouse_builder.py   the simulated shop and its planted problems
      attribution_engine.py  GMV decomposition, significance gate
      verifier.py            number checker
      agent.py               LangGraph flow: route, retrieve, query + attribute, report, check, repair
      mcp_server.py          the four tools as an MCP server
      olist_generalization.py  the agent on the Olist database
      sql_guard.py, retriever.py, knowledge_base.py, llm_client.py
      blind_eval.py          blind tests of the engine and the checker
      evaluator.py           scoring rules for the 30 questions
  eval/                      questions, full run, re-scoring
  docs/                      architecture and evaluation
dashboard/
  app.py, ui.py, style.css   Streamlit app; requirements.txt is what the hosted demo installs
  views/                     one file per page
tests/test_core.py
```
