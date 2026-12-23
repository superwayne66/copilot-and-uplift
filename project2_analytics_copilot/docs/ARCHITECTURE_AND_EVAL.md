# Project 2 Technical Architecture & Trustworthiness Evaluation Methodology

## 1. Six-Table Relational Warehouse & Causally Grounded Anomaly Suite
Built in DuckDB (`src/warehouse_builder.py`, 16 calendar weeks, 429,820 sessions, 47,474 orders, 18,000 users, 100 SKUs, 20 merchants):
- **Dimensions**: `dim_users`, `dim_products`, `dim_campaigns`
- **Facts**:
  - `fact_sessions`: 5-step funnel (`exposure → click → pdp_view → cart_add → is_converted`) plus **pre-order** `pdp_eta_days` (promised delivery days displayed on the product detail page *before* checkout)
  - `fact_orders`: `order_status`, `net_gmv`, `gross_amount`, `discount_amount`, **post-order** `shipping_delay_hours`, `is_complaint`
  - `fact_order_items`: SKU-level `item_gmv`, `item_cost`, `category`, `merchant_id`

Six benchmark anomalies in Weeks 10–16 test distinct analytical failure modes (while Weeks 1–9 remain clean baseline weeks reserved for the 240-blind-anomaly + 40-null-week evaluation):
1. **`ANOM_01` (East China W16 GMV `-22.00%`)**: Pre-order `pdp_eta_days` on `智能家电` jumped `1.51d → 5.81d` (directly depressing checkout CVR `11.68% → 6.66%`), while post-order `shipping_delay_hours` (`0.10% → 14.38%`) co-occurs as a fulfillment symptom driving complaints/refunds.
2. **`ANOM_02` (South China W14 AOV Drop)**: Concentrated in `美妆个护 × 直播带货` (heavy promotional discounting + low-ticket SKU mix).
3. **`ANOM_03` (North China W13 Refund Spike)**: Single-merchant batch defect at `M_3C_04` inside `数码3C` (`51.7%` refund rate).
4. **`ANOM_04` (W12 Checkout Funnel Drop)**: `小程序` `cart_to_pay` conversion cliff (`39% → 20%`).
5. **`ANOM_05` (Southwest W11 Volume-Margin Trade-Off)**: `食品生鲜 × 社交裂变` subsidized surge lifts GMV while compressing gross margin.
6. **`ANOM_06` (W10 vs W9 Mathematically Verified True Simpson's Paradox)**: Overall CVR rises `11.38% → 12.52% (+1.14pp)` due to traffic mix shifting toward `高价值老客`, while **all 4 user segments strictly decline** (asserted programmatically at warehouse build time).

---

## 2. Statistically Gated & Residualized Attribution Engine (`src/attribution_engine.py`)
1. **Zero-Residual 4-Factor GMV Decomposition**:
   - Exact **LMDI** ($\Delta_k = L(\text{GMV}_1, \text{GMV}_0)\ln(F_{k,1}/F_{k,0})$) and **Exact $4! = 24$ Permutation Shapley Value** across $\text{GMV} = \text{UV} \times \text{User\_CVR} \times \text{Order\_Freq} \times \text{AOV}$ (verified to exact floating-point additivity in `tests/test_core.py`).
2. **Leave-One-Out Relative Change Z-Test + BH-FDR Gating**:
   - Rather than always emitting the Top-1 largest negative delta (which guarantees 100% false alarms on normal noise weeks), each candidate slice is tested against the rest of its scope using a Leave-One-Out Z-test (`|Z| >= 3.0`) with Benjamini-Hochberg FDR control (`q < 0.05`).
   - Metric-aligned testing: CVR anomalies are evaluated directly on `fact_sessions` two-proportion Z-tests (preventing cross-week order-volume contamination), refund spikes on non-cancelled order proportions, and AOV/margin shifts on order-item distributions.
3. **Conditional Residualized De-Confounding**:
   - After identifying the strongest significant dimension-value, candidate collateral dimensions (`device`, `user_segment`, child `merchant_id`) are tested conditionally (checking whether they remain anomalous inside or after excluding the primary slice), preventing confounded shadow slices from eroding root-cause precision.
4. **Temporal Causality Classifier**:
   - Explicitly partitions detected signals into `pre_order_causal_mechanisms` (`pdp_eta_degradation`, `checkout_funnel_drop`) vs `post_order_cooccurring_symptoms` (`shipping_delay_spike`), instructing the reporting node never to conflate post-order fulfillment delays with same-week pre-checkout conversion drops.

---

## 3. Strict Unit-Typed Scoped Evidence Verifier (`src/verifier.py`)
A naive verifier that dumps hundreds of raw attribution numbers into a single untyped bag with loose tolerances accepts `96%–100%` of randomly generated percentages. Our rebuilt verifier enforces three strict constraints:
- **Scoped Evidence Extraction**: Indexes only executed SQL rows + headline KPIs + statistically gated `verified_root_causes` + relevant mechanism checks.
- **Strict Unit-Type Buckets**: `percent` (`%`, `pp`) claims match **only** against `percent` evidence; `currency` (`¥`, `万元`) against `currency`; `duration` (`天`, `小时`) against `duration`; code/schema identifiers (`delay_rate_48h`, `M_3C_04`) and markdown styling are cleanly stripped before extraction.
- **Tight Numerical Tolerance**: `rel_tol = 0.004`, `abs_tol = 0.055`. Under adversarial testing with **400 random fabricated percentages** per scenario, False Acceptance Rate drops from **`98.5%` → `7.6%`**.

---

## 4. LangGraph Architecture: Decoupled Parallel Execution, AST Guard & Model Routing (`src/agent.py`)
```mermaid
flowchart TD
    Q["Natural Language Query"] --> INT["1. Intent & Out-of-Scope / Security Guard"]
    INT -->|DDL/DML Injection| SEC["Immediate Security Refusal"]
    INT -->|Missing External Data| OOS["Calibrated Data-Boundary Abstention"]
    INT -->|Valid Query| RAG["2. Leak-Free 42-Doc Hybrid RAG (FAISS BGE + BM25 RRF + BGE Reranker)"]
    RAG --> FAN["3. Decoupled Parallel Stage"]
    FAN --> SQL["3a. Concise Verification SQL (Haiku in Config E) + sqlglot AST + Empty-Result Escalation (Sonnet)"]
    FAN --> ATTR["3b. Statistically Gated & Residualized Attribution Engine (DuckDB Read-Only)"]
    SQL --> REP["4. Grounded Report Synthesis (Haiku for simple SQL; Sonnet for deep attribution)"]
    ATTR --> REP
    REP --> VER["5. Strict Unit-Typed Scoped Verifier (FAR = 7.6%)"]
    VER -->|Unverified Claim| FIX["5b. Clean Evidence-Aligned Rewrite (Sonnet)"]
    FIX --> VER
    VER -->|Verified| OUT["6. Final Decision Output"]
```

- **SQL Safety & Semantic Self-Correction**: `sqlglot` AST traversal rejects all mutating expressions and multi-statement injections before read-only DuckDB execution. Additionally, a semantic empty/all-NULL guard detects hallucinated enum filters (e.g., `channel='微信小程序'`) and escalates automatically to the strong model (`repair_sql`), verified live in `E_routed_parallel_agent` (`sql_retries_triggered = 1`, recovered to `100%` accuracy).
- **Uniform Evaluation Protocol (`src/evaluator.py`)**: All 5 ablation configs (`A_baseline` → `E_routed_parallel_agent`) share one identical scoring rubric across 26 tasks (8 metric traps, 6 multi-table SQL, 6 hidden-cause anomalies with prompt-echo exclusion, 4 unanswerable abstention traps, 2 security injections). Config `E` achieves **`100.0%` (26/26)** strict task success, **`100.0%`** hidden root-cause precision (`94.5%` F1), **`10.60s`** P95 latency (`-46.5%`), and **`$0.0090`** cost per successful task (`-70.5%`).
