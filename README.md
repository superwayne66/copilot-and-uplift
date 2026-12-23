# CausalGrowth & DataMind — Empirical Causal Uplift Optimization & Trustworthy Analytics Agent Evaluation

A fully reproducible, two-part data science & AI engineering portfolio focused on **statistical rigor, adversarial auditing, observational debiasing, and production-scale decision optimization** — emphasizing honest empirical boundaries over inflated metrics.

| Project | Core Problem | Technical Stack | Verified Empirical Highlights |
| :--- | :--- | :--- | :--- |
| **[Project 1: CausalGrowth](project1_uplift_subsidy/README.md)**<br>Causal Uplift Auditing, Observational Debiasing & Subsidy Optimization (`15.15M+` Real Rows) | *When does causal uplift modeling genuinely beat simple rules, naive propensity, and biased production logs — and how do we scale optimization to millions of users?* | DuckDB SQL, SRM/A-A, ML-CUPED, S/T/X/DR-Learner, Honest Causal Forest (`econml`), **Stabilized IPW & Overlap Weighting**, SNIPS & **DR-OPE**, HiGHS MILP, **$O(NK)$ Lagrangian Dual**, Winner's Curse Shrinkage | • **Act I (Real Hillstrom 64k RCT)**: 6-seed × 5-fold audit debunks single-split noise (`iROI = +0.08x`); exact power forensics shows **`~863k` users** needed to verify `$0.029/user` spend lift; **1-line category rule (`+7.81/100`) matches 5-fold ML (`+7.68/100`, `p=0.44`)**.<br>• **Act II (Real Criteo 13.98M / 1.5M)**: Top decile **`+5.94pp`** lift; **DR-OPE shrinks policy SE by `16.6%–17.2%`** vs SNIPS; **Lagrangian Dual solves 1M users in `21.1 ms`**; exposes non-saturated 4.7% boundary where Uplift ties Naive (`p=0.99`).<br>• **Act III (Real Alibaba Lazada 1.11M Voucher Logs → 181.7k True RCT)**: Exposes **`12.6×` observational selection bias** (train `+4.72pp`, Propensity AUC `0.936` vs RCT ATE `+0.374pp`); Overlap Weighting cuts 83-feat Mean `\|SMD\|` `0.418 → 0.087`; **Cross-Fitted DR-Learner (`Qini +79.8`) beats unadjusted Biased T-Learner (`+29.2`) by `2.73×` (`p=0.080`)** and significantly lifts Top-30% DR-OPE by **`+45.3%` (`p=0.035`)** and `2.32×` Random (`p=0.008`).<br>• **Act IV (Multi-Tier 5/10/20 RMB, ¥10M/mo)**: Beats fair simple rules (`Exclude-Champions 5 RMB` DR-OPE `¥5.22M`) at **`¥14.26M` (`2.7x`)**; Lagrangian Dual matches MILP within **`<0.01%`** (`671x` faster); Winner's Curse shrinkage (`γ=0.30`) boosts held-out DR-OPE to **`¥14.64M`**. |
| **[Project 2: DataMind Copilot](project2_analytics_copilot/README.md)**<br>Trustworthy Attribution Agent & Blind Evaluation Framework | *How do we stop LLM analytics agents from hallucinating root causes on noise weeks, rubber-stamping fake numbers, or confusing symptoms with causes?* | LangGraph, DuckDB Read-Only, `sqlglot` AST Guard, 42-Doc Leak-Free Hybrid RAG (`BGE-small-zh` + BM25 + `BGE-Reranker-Base`), LMDI/Exact Shapley, Leave-One-Out `Z>=3` + BH-FDR Gating, Model Routing (Haiku/Sonnet) | • **240 Blind Anomalies + 40 Null Weeks**: Statistical gating lifts root-cause **Precision `26.9% → 96.7%`**, slashes clean null-week **False Positives `40/40 → 0/40`**, and retains `84.2%` recall on `>8%` shocks.<br>• **400-Random-% Verifier Audit**: Unit-typed scoped verification cuts adversarial False Acceptance Rate from **`98.5% → 7.6%`**.<br>• **Strict Uniform 5-Way Ablation (26 Tasks, Zero Exemptions)**: Decoupled parallel execution + Haiku/Sonnet routing + semantic empty-result escalation reaches **`100.0%` (26/26)** strict task success (`SQL 100%`, `RC Precision 100%`, `F1 94.5%`, `Abstention 100%`), cutting **P95 latency `-46.5%` (`19.8s → 10.6s`)** and **Cost/Success `-70.5%` (`$0.0305 → $0.0090`)**. |

---

## Visual Highlights

### Project 1: Forensic RCT Audit, Alibaba Lazada 1.11M Observational Debiasing & Multi-Tier OR
![Act I Hillstrom Forensic Audit](project1_uplift_subsidy/outputs/figures/02_hillstrom_forensic_audit.png)
![Act III Alibaba Lazada 1.11M Observational Debiasing & True RCT](project1_uplift_subsidy/outputs/figures/08_lazada_observational_debiasing_rct.png)
![Act IV Multi-Tier Fair Baselines & Winner's Curse](project1_uplift_subsidy/outputs/figures/05_trackB_fair_baselines_and_winners_curse.png)

### Project 2: Blind 240-Anomaly Gating, Strict 5-Way Ablation & True Simpson's Paradox
![Blind 240-Anomaly & 40-Null Audit](project2_analytics_copilot/outputs/figures/01_blind_240_anomaly_gating_eval.png)
![5-Way Strict Uniform Ablation & Cost Frontier](project2_analytics_copilot/outputs/figures/03_copilot_5way_uniform_ablation.png)
![East China Temporal Causality & True Simpson's Paradox](project2_analytics_copilot/outputs/figures/04_east_china_and_simpsons_paradox.png)

---

## Repository Structure

```text
copilot-and-uplift/
├── project1_uplift_subsidy/            # Project 1: Causal Uplift Auditing, Debiasing & Subsidy OR
│   ├── sql/build_warehouse.sql         # Normalized 4-table DuckDB warehouse & window-function feature SQL
│   ├── src/
│   │   ├── data_loader.py              # Real Hillstrom 64k RCT loader + 6 DQ assertions + Track B calibration
│   │   ├── eda_rfm.py                  # RFM segmentation, lifecycle & price-sensitivity profiling
│   │   ├── ab_experiment.py            # Power/MDE, 1000x A/A, SRM, SMD, Bootstrap, 5-fold ML-CUPED, HTE+FDR
│   │   ├── uplift_models.py            # Naive, S/T/X-Learner, 5-fold DR-Learner, Honest Causal Forest
│   │   ├── evaluation.py               # Paired bootstrap Qini, CATE calibration, SNIPS & DR-OPE, power forensics
│   │   ├── hillstrom_audit.py          # Act I: Full-64k 6-seed x 5-fold audit + 1-line rule benchmark
│   │   ├── criteo_scale.py             # Act II: Real 13.98M Criteo DuckDB audit + 1.5M benchmark + 1M Dual
│   │   ├── lazada_debias.py            # Act III: Real Alibaba Lazada 1.11M observational debiasing -> 181.7k RCT
│   │   ├── optimizer.py                # Act IV: Exact HiGHS MILP, O(NK) Lagrangian Dual, Winner's Curse shrinkage
│   │   └── visualizations.py           # Publication-grade empirical charts
│   ├── docs/
│   │   ├── EXECUTIVE_DECISION_REPORT.md
│   │   └── METHODOLOGY.md
│   └── run_pipeline.py
│
├── project2_analytics_copilot/         # Project 2: Trustworthy Attribution Agent & Blind Evaluation Suite
│   ├── src/
│   │   ├── warehouse_builder.py        # 6-table DuckDB warehouse (pre-order pdp_eta_days + verified Simpson's Paradox)
│   │   ├── knowledge_base.py           # 42-doc leak-free metric glossary, schemas, temporal redlines & SOPs
│   │   ├── retriever.py                # FAISS (BAAI/bge-small-zh-v1.5) + BM25 RRF + BGE-Reranker-Base
│   │   ├── sql_guard.py                # sqlglot AST read-only security guard + DuckDB read-only execution
│   │   ├── attribution_engine.py       # LMDI + Exact Shapley + LOO Z>=3/BH-FDR + Residualized De-Confounding
│   │   ├── blind_eval.py               # 240 blind random anomalies + 40 clean null weeks + 400 random-% audit
│   │   ├── verifier.py                 # Strict unit-typed scoped evidence verifier (FAR = 7.6%)
│   │   ├── llm_client.py               # Multi-model LLM client with exact token, latency & cost telemetry
│   │   ├── agent.py                    # Decoupled parallel LangGraph StateGraph + Haiku/Sonnet routing
│   │   └── evaluator.py                # Strict uniform evaluation harness (zero SQL exemptions, structured RC F1)
│   ├── eval/
│   │   ├── benchmark_tasks.json        # 26 tasks (metric traps, SQL, hidden anomalies, abstention, security)
│   │   └── run_eval.py                 # End-to-end blind eval, adversarial audit & 5-way ablation runner
│   └── docs/ARCHITECTURE_AND_EVAL.md
│
├── dashboard/app.py                    # Unified interactive Streamlit app (Lagrangian Dual simulator + live Copilot)
├── main.py                             # Unified CLI entry point
└── tests/test_core.py                  # Automated pytest suite (LMDI/Shapley, MILP=Dual, Qini, AST, Verifier, Simpson's)
```

---

## Quick Start & Reproducibility

```bash
# 1. Setup virtual environment
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Run automated verification suite (6 unit & invariant tests)
pytest -v

# 3. Reproduce Project 1 (Hillstrom 64k + Criteo 13.98M + Alibaba Lazada 1.11M + Multi-Tier OR)
python -m project1_uplift_subsidy.run_pipeline

# 4. Reproduce Project 2 (240-blind-anomaly eval + 400-random-% verifier audit + 5-way ablation)
python -m project2_analytics_copilot.eval.run_eval

# 5. Launch unified interactive dashboard (live Lagrangian Dual simulator + routed Copilot)
streamlit run dashboard/app.py
```
