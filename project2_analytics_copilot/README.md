# Project 2: Trustworthy Attribution Agent & Blind Evaluation Framework (DataMind Copilot)

## Overview
Most LLM analytics agents fail quietly in production due to four systemic trust gaps: **(1) silent false alarms on normal noise weeks**, **(2) rubber-stamp numerical verifiers that accept fabricated numbers**, **(3) conflating post-order symptoms with pre-order causes**, and **(4) leaky or uneven evaluation harnesses**.

This repository builds a **LangGraph + DuckDB Analytics Copilot** alongside a **zero-loophole, adversarial evaluation suite** that audits every layer of the stack:

1. **Blind 240-Anomaly + 40-Null-Week Attribution Audit** (`src/blind_eval.py`):
   - Evaluates the attribution engine on **240 randomly injected anomalies** (random week, region, 1–2 hidden dimensions, 40%–80% shock) and **40 completely clean null weeks** (zero injected anomalies across Weeks 1–9).
   - Replacing ungated Top-1 ranking with **Leave-One-Out Relative Change Z-Test (`|Z| >= 3.0`) + BH-FDR (`q < 0.05`) + Conditional Residualized De-Confounding**:
     - Root-Cause **Precision**: **`26.9%` → `96.7%`**
     - Clean Null-Week **False Positive Rate**: **`40/40 (100%)` → `0/40 (0.0%)`**
     - Major-Shock Recall (`>8%` order loss): **`84.2%`** (deliberately suppressing `<3%` sub-noise micro-fluctuations; overall F1 **`39.2%` → `49.1%`**)
2. **400-Random-Number Adversarial Verifier Audit** (`src/verifier.py`):
   - Feeds **400 fabricated random percentages** in `[0%, 100%]` per scenario into the numerical grounding verifier.
   - Rebuilding the verifier with **strict unit-type separation** (`percent` claims can only match `percent` evidence), **scoped evidence pools** (executed SQL + gated root causes only), and tight tolerances (`rel_tol = 0.4%`, `abs_tol = 0.055`) slashes the adversarial False Acceptance Rate from **`98.5%` → `7.6%`**.
3. **Temporal Causality Separation & Mathematically Verified Simpson's Paradox** (`src/warehouse_builder.py`, `src/attribution_engine.py`):
   - **Pre-Order vs Post-Order Causality**: Explicitly separates pre-checkout `pdp_eta_days` (jumped `1.51d → 5.81d` on East China W16 `智能家电`, directly driving CVR `-1.20pp` and GMV `-22.00%`) from post-order `shipping_delay_hours` (`0.10% → 14.38%`, a co-occurring fulfillment symptom that drives complaints/refunds rather than same-week pre-checkout conversion).
   - **Mathematically Verified True Simpson's Paradox (Week 10 vs Week 9)**: Overall session CVR rises **`11.38% → 12.52% (+1.14pp)`** due to a high-value traffic mix shift, while **every single user segment strictly drops** (`高价值老客 -1.52pp`, `普通老客 -1.86pp`, `新客 -1.09pp`, `沉睡召回客 -0.35pp`).
4. **Leak-Free 42-Doc Hybrid RAG + Chinese-Native BGE Reranker** (`src/knowledge_base.py`, `src/retriever.py`):
   - Zero benchmark week/region SQL leakage across 42 multi-domain metric glossaries, schemas, temporal-causality redlines, abstention boundaries, and operational SOPs.
   - Upgrading to `BAAI/bge-small-zh-v1.5` + BM25 RRF + **`BAAI/bge-reranker-base`** lifts `MRR@5` from `0.6391` (BM25) / `0.7019` (RRF) → **`0.8314`** (`Recall@5 = 65.38%`).
5. **5-Way Ablation Under ONE Strict Uniform Ruler** (`eval/run_eval.py`, 26 Tasks):
   - Every configuration (`A` through `E`) is graded on the **exact same strict bar** — **zero SQL exemptions**, **hidden structured `(dimension, value)` Root-Cause Precision/Recall/F1** explicitly excluding entities mentioned in the prompt, **4 out-of-scope abstention traps**, and **2 DDL/DML security injection guards**.

---

## Key Empirical Results

### 1. Blind 240-Anomaly + 40-Null-Week Audit
| Attribution Engine | Root-Cause Precision | Recall (`>8%` Shock) | Overall F1 | Clean Null-Week FP (40 Weeks) |
| :--- | :---: | :---: | :---: | :---: |
| `Ungated_Baseline` (Top-1 per dimension) | 26.9% | 98.2% | 39.2% | **40 / 40 (100.0%)** |
| **`Statistically_Gated_FDR` (`LOO Z>=3` + BH-FDR)** | **96.7%** | **84.2%** | **49.1%** | **0 / 40 (0.0%)** |

![Blind 240-Anomaly & 40-Null Audit](outputs/figures/01_blind_240_anomaly_gating_eval.png)

### 2. Verifier Adversarial Audit & Leak-Free 42-Doc Retrieval Ablation
![Verifier Adversarial Audit & Retrieval](outputs/figures/02_verifier_adversarial_and_retrieval.png)

### 3. Strict Uniform 5-Way Agent Ablation (26 Tasks — Zero Exemptions)
| Config | SQL Exec (Uniform) | Metric Acc | Hidden RC Precision | Hidden RC Recall | Hidden RC F1 | Out-of-Scope Abstention | Strict Num Acc (`FAR=7.6%`) | **Strict Task Success** | SQL Retries | P95 Latency | **Cost / Success** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`A_baseline`** (Raw DDL, Sonnet) | 70.0% | 75.0% | 66.7% | 66.7% | 66.7% | 100.0% | 96.4% | **69.2%** (18/26) | 0 | 19.81s | \$0.0305 |
| **`B_hybrid_rag`** (+42-Doc BGE RAG) | 85.0% | **100.0%** | 94.5% | 100.0% | 96.7% | 100.0% | 95.5% | **80.8%** (21/26) | 0 | 22.15s | \$0.0274 |
| **`C_sql_guard_retry`** (+AST Guard & Retry) | 80.0% | **100.0%** | 83.3% | 83.3% | 83.3% | 100.0% | 95.4% | **69.2%** (18/26) | 0 | 20.34s | \$0.0312 |
| **`D_full_gated_agent`** (+Decoupled SQL + Gated Attr + Verifier) | **100.0%** | **100.0%** | **100.0%** | 91.7% | 94.5% | 100.0% | **98.8%** | **96.2%** (25/26) | 0 | **11.99s** | **\$0.0167** |
| **`E_routed_parallel_agent`** (+Haiku/Sonnet Routing + Parallel Fan-Out) | **100.0%** | **100.0%** | **100.0%** | 91.7% | 94.5% | 100.0% | **99.2%** | **100.0%** (26/26) | **1** | **10.60s** | **\$0.0090** |

**Key Engineering Takeaways**:
- **Decoupled Concise SQL + Parallel Execution**: Separating top-level period-comparison verification SQL from the deterministic statistical attribution engine eliminates brittle 40-line multi-CTE queries, pushing uniform SQL execution accuracy from **`80%–85%` → `100.0%`** while halving P95 latency (**`22.15s` → `10.60s`**, `-46.5%` vs baseline).
- **Model Routing + Semantic Empty-Result Escalation**: Routing simple SQL/summary queries to Haiku while reserving Sonnet for deep attribution reports and error recovery cuts **Cost per Successful Task by `-70.5%`** (`$0.0305` → `$0.0090`). When Haiku generated an invalid enum filter on `MET_07`, our semantic empty-result guard automatically triggered `repair_sql` (`sql_retries_triggered = 1`) and escalated to Sonnet for 100% recovery.
- **Calibrated Precision vs Recall**: Under statistical gating (`D` & `E`), hidden root-cause **Precision hits `100.0%`** while Recall is **`91.7%`** (abstaining on a weaker secondary slice in `ANOM_04` rather than overfitting noise).

![5-Way Strict Uniform Ablation](outputs/figures/03_copilot_5way_uniform_ablation.png)
![East China Temporal Causality & True Simpson's Paradox](outputs/figures/04_east_china_and_simpsons_paradox.png)

---

## Reproducibility
```bash
python -m project2_analytics_copilot.eval.run_eval
```
Detailed engineering architecture and statistical methodology: [ARCHITECTURE_AND_EVAL.md](docs/ARCHITECTURE_AND_EVAL.md).
