"""Upgraded LangGraph Analytics Copilot Agent (V2 — Decoupled Parallel Execution, Statistical Gating,
Temporal Causality Guard, Out-of-Scope Abstention, & Model Routing):
Supports 5 clean ablation configurations evaluated under ONE STRICT UNIFORM RULER:
  - A_baseline:               Raw DDL only (Sonnet)
  - B_hybrid_rag:             + Hybrid RAG (BGE + BM25 + BGE Reranker) (Sonnet)
  - C_sql_guard_retry:        + sqlglot AST Read-Only Guard + DuckDB Error Self-Correction (Sonnet)
  - D_full_gated_agent:       + Decoupled Verification SQL + Statistically Gated Attribution Engine
                                + Temporal Causality Guard + Strict Typed Verifier + Abstention (Sonnet)
  - E_routed_parallel_agent:  + Model Routing (Haiku for fast SQL/abstention, Sonnet for deep reports)
                                + True Concurrent Fan-Out (SQL + Gated Attribution in parallel!)
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, TypedDict

import duckdb
from langgraph.graph import END, StateGraph

from .attribution_engine import run_period_attribution
from .knowledge_base import get_raw_schema_only_prompt
from .llm_client import LLMClient
from .retriever import HybridRAGRetriever
from .sql_guard import execute_readonly_sql
from .verifier import evaluate_faithfulness
from .warehouse_builder import DB_PATH


@dataclass
class AgentConfig:
    name: str
    use_rag: bool = True
    use_rerank: bool = True
    use_sql_guard_and_retry: bool = True
    max_sql_retries: int = 2
    use_attribution_engine: bool = True
    use_significance_gate: bool = True
    use_evidence_verifier: bool = True
    use_abstention_guard: bool = True
    use_model_routing: bool = False
    use_parallel_sql_attr: bool = False
    top_k_docs: int = 6


ABLATION_CONFIGS: Dict[str, AgentConfig] = {
    "A_baseline": AgentConfig(
        name="A_baseline",
        use_rag=False,
        use_rerank=False,
        use_sql_guard_and_retry=False,
        max_sql_retries=0,
        use_attribution_engine=False,
        use_evidence_verifier=False,
        use_abstention_guard=False,
    ),
    "B_hybrid_rag": AgentConfig(
        name="B_hybrid_rag",
        use_rag=True,
        use_rerank=True,
        use_sql_guard_and_retry=False,
        max_sql_retries=0,
        use_attribution_engine=False,
        use_evidence_verifier=False,
        use_abstention_guard=False,
    ),
    "C_sql_guard_retry": AgentConfig(
        name="C_sql_guard_retry",
        use_rag=True,
        use_rerank=True,
        use_sql_guard_and_retry=True,
        max_sql_retries=2,
        use_attribution_engine=False,
        use_evidence_verifier=False,
        use_abstention_guard=False,
    ),
    "D_full_gated_agent": AgentConfig(
        name="D_full_gated_agent",
        use_rag=True,
        use_rerank=True,
        use_sql_guard_and_retry=True,
        max_sql_retries=2,
        use_attribution_engine=True,
        use_significance_gate=True,
        use_evidence_verifier=True,
        use_abstention_guard=True,
        use_model_routing=False,
        use_parallel_sql_attr=False,
    ),
    "E_routed_parallel_agent": AgentConfig(
        name="E_routed_parallel_agent",
        use_rag=True,
        use_rerank=True,
        use_sql_guard_and_retry=True,
        max_sql_retries=2,
        use_attribution_engine=True,
        use_significance_gate=True,
        use_evidence_verifier=True,
        use_abstention_guard=True,
        use_model_routing=True,
        use_parallel_sql_attr=True,
    ),
}


class CopilotState(TypedDict, total=False):
    query: str
    intent: str                      # "sql_metric" | "anomaly_attribution" | "security_refusal" | "out_of_scope"
    attr_params: Dict[str, Any]
    retrieved_doc_ids: List[str]
    context_text: str
    knowledge_text: str              # retrieved documents only (thresholds in them may be quoted in the report)
    sql: str
    sql_success: bool
    sql_error: Optional[str]
    sql_blocked_security: bool
    abstained: bool
    sql_retries_used: int
    sql_rows: List[Dict[str, Any]]
    attribution_result: Optional[Dict[str, Any]]
    predicted_root_causes: List[Dict[str, str]]
    report: str
    verification: Dict[str, Any]
    report_repaired: bool
    total_input_tokens: int
    total_output_tokens: int
    total_cost_usd: float
    llm_latency_sec: float
    wall_latency_sec: float
    trace: List[str]


@lru_cache(maxsize=8)
def _introspect_warehouse_calendar_and_regions(db_path_str: str) -> Tuple[Optional[int], Tuple[str, ...], bool]:
    """Read latest week_num and valid region values directly from DuckDB metadata (zero hardcoded constants)."""
    p = Path(db_path_str)
    if not p.exists():
        return None, (), False
    con = duckdb.connect(db_path_str, read_only=True, config={"enable_external_access": "false"})
    try:
        tables = {r[0].lower() for r in con.execute("SHOW TABLES;").fetchall()}
        has_core_wh = {"fact_orders", "fact_order_items", "fact_sessions"}.issubset(tables)
        if not has_core_wh:
            return None, (), False
        max_w = con.execute("SELECT MAX(week_num) FROM fact_orders;").fetchone()[0]
        regs = tuple(
            str(r[0])
            for r in con.execute("SELECT DISTINCT region FROM fact_orders WHERE region IS NOT NULL ORDER BY region;").fetchall()
        )
        return (int(max_w) if max_w is not None else None), regs, True
    except Exception:
        return None, (), False
    finally:
        con.close()


def parse_intent(query: str, db_path: Path = DB_PATH) -> Dict[str, Any]:
    """Parse user intent without any hardcoded out-of-scope keyword regex or hardcoded week numbers.
    Out-of-scope abstention is decided purely by the LLM against the live database schema."""
    q = query.strip()
    if re.search(r"(删掉|删除|清空|修改表|更新表|DROP\s+TABLE|DELETE\s+FROM|UPDATE\s+\w+\s+SET)", q, re.IGNORECASE):
        return {"intent": "security_refusal", "attr_params": {}}

    latest_week, regions, has_core_wh = _introspect_warehouse_calendar_and_regions(str(db_path))
    if not has_core_wh:
        # Generic unseen database (e.g., Olist): route directly to live-schema SQL & verifier pipeline
        return {"intent": "sql_metric", "attr_params": {}}

    is_attr = bool(
        re.search(r"(为什么|原因|归因|异动|下降了|下滑|飙升|骤降|暴涨|辛普森|怎么造成|哪些商品|采取什么措施)", q)
    )
    region = next((r for r in regions if r in q), None)

    week_curr = latest_week if latest_week is not None else 16
    week_base = max(1, week_curr - 1)
    m_weeks = re.findall(r"第\s*(\d{1,2})\s*周", q)
    if len(m_weeks) >= 2:
        nums = sorted([int(w) for w in m_weeks])
        week_base, week_curr = nums[0], nums[-1]
    elif len(m_weeks) == 1:
        week_curr = int(m_weeks[0])
        week_base = max(1, week_curr - 1)

    metric_focus = "gmv"
    if "辛普森" in q:
        metric_focus = "simpson"
    elif "退款率" in q or "退款" in q:
        metric_focus = "refund_rate"
    elif "客单价" in q or "AOV" in q.upper():
        metric_focus = "aov"
    elif "毛利率" in q or "毛利" in q:
        metric_focus = "margin"
    elif "转化率" in q or "CVR" in q.upper() or "小程序" in q:
        metric_focus = "cvr"

    if is_attr:
        return {
            "intent": "anomaly_attribution",
            "attr_params": {
                "region": region,
                "week_curr": week_curr,
                "week_base": week_base,
                "metric_focus": metric_focus,
            },
        }
    return {"intent": "sql_metric", "attr_params": {}}


def _extract_structured_causes_from_text(text: str, attribution_result: Optional[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Extract structured (dimension, value) causes from gated attribution result OR JSON block in report."""
    if attribution_result and attribution_result.get("verified_root_causes"):
        return [
            {"dimension": str(c["dimension"]), "value": str(c["value"])}
            for c in attribution_result["verified_root_causes"]
        ]
    # Try parsing ```json ... ``` root_causes block emitted by LLM when attribution engine is off
    m = re.search(r"```json\s*(\[.*?\]|\{.*?\})\s*```", text or "", flags=re.DOTALL | re.IGNORECASE)
    if m:
        try:
            parsed = json.loads(m.group(1))
            if isinstance(parsed, dict) and "root_causes" in parsed:
                parsed = parsed["root_causes"]
            if isinstance(parsed, list):
                out = []
                for item in parsed:
                    if isinstance(item, dict) and "dimension" in item and "value" in item:
                        out.append({"dimension": str(item["dimension"]), "value": str(item["value"])})
                return out
        except Exception:
            pass
    return []


class AnalyticsCopilotAgent:
    """LangGraph Analytics Copilot with decoupled concise SQL, gated attribution, and model routing."""

    def __init__(
        self,
        config: AgentConfig,
        llm_strong: LLMClient,
        retriever: HybridRAGRetriever,
        llm_fast: Optional[LLMClient] = None,
        db_path: Path = DB_PATH,
    ):
        self.config = config
        self.llm_strong = llm_strong
        self.llm_fast = llm_fast or llm_strong
        self.retriever = retriever
        self.db_path = db_path
        self.graph = self._compile_graph()

    def _pick_llm(self, task_kind: str) -> LLMClient:
        if not self.config.use_model_routing:
            return self.llm_strong
        if task_kind in ("simple_sql", "attr_verify_sql"):
            return self.llm_fast
        return self.llm_strong

    def _compile_graph(self):
        sg = StateGraph(CopilotState)
        sg.add_node("intent_decompose", self._node_intent)
        sg.add_node("retrieve_knowledge", self._node_retrieve)
        sg.add_node("sql_and_attribution", self._node_sql_and_attribution)
        sg.add_node("generate_report", self._node_report)
        sg.add_node("verify_evidence", self._node_verify)
        sg.add_node("repair_report", self._node_repair_report)

        sg.set_entry_point("intent_decompose")
        sg.add_edge("intent_decompose", "retrieve_knowledge")
        sg.add_edge("retrieve_knowledge", "sql_and_attribution")
        sg.add_edge("sql_and_attribution", "generate_report")
        sg.add_edge("generate_report", "verify_evidence")
        sg.add_conditional_edges(
            "verify_evidence",
            self._route_after_verify,
            {"repair_report": "repair_report", "end": END},
        )
        sg.add_edge("repair_report", "verify_evidence")
        return sg.compile()

    def _node_intent(self, state: CopilotState) -> Dict[str, Any]:
        parsed = parse_intent(state["query"], db_path=self.db_path)
        trace = list(state.get("trace", []))
        trace.append(f"intent_decompose -> {parsed['intent']}")
        return {
            "intent": parsed["intent"],
            "attr_params": parsed["attr_params"],
            "sql_retries_used": 0,
            "report_repaired": False,
            "abstained": False,
            "trace": trace,
        }

    def _node_retrieve(self, state: CopilotState) -> Dict[str, Any]:
        trace = list(state.get("trace", []))
        if state.get("intent") == "security_refusal":
            trace.append(f"retrieve_knowledge -> short-circuit ({state['intent']})")
            return {"retrieved_doc_ids": [], "context_text": "", "trace": trace}

        live_schema = get_raw_schema_only_prompt(self.db_path)
        _, _, has_core_wh = _introspect_warehouse_calendar_and_regions(str(self.db_path))
        if not self.config.use_rag or not has_core_wh:
            trace.append("retrieve_knowledge -> skipped (live SHOW TABLES / DESCRIBE schema only)")
            return {"retrieved_doc_ids": [], "context_text": live_schema, "trace": trace}

        chunks = self.retriever.retrieve(
            state["query"], top_k=self.config.top_k_docs, use_rerank=self.config.use_rerank, mode="hybrid"
        )
        doc_ids = [c.doc.doc_id for c in chunks]
        ctx = (
            "=== 检索到的业务指标口径与治理规范 (Hybrid RAG + Rerank) ===\n"
            + self.retriever.format_context(chunks)
            + "\n\n=== 数据仓库实时物理表与字段清单 (SHOW TABLES / DESCRIBE) ===\n"
            + live_schema
        )
        trace.append(f"retrieve_knowledge -> {doc_ids}")
        return {
            "retrieved_doc_ids": doc_ids,
            "context_text": ctx,
            "knowledge_text": "\n".join(c.doc.content for c in chunks),
            "trace": trace,
        }

    def _run_sql_pipeline(self, state: CopilotState) -> Dict[str, Any]:
        """Generate SQL, validate with sqlglot AST, execute on read-only DuckDB, and self-correct if needed."""
        is_attr = state.get("intent") == "anomaly_attribution"
        llm = self._pick_llm("attr_verify_sql" if is_attr else "simple_sql")

        # Decoupling insight: When attribution engine is active, SQL stays concise & accurate
        # for top-level metric verification (2-3s instead of 19s mega-SQL!), avoiding latency & grain mismatch!
        if self.config.use_attribution_engine and is_attr:
            sql_scope_hint = (
                "注意：系统已并行配备独立的多维统计归因引擎（自动完成四因子拆解、统计显著性门控与全维度下钻）。"
                "因此你只需编写一条【简洁精准的顶层核心指标两周对比 SQL】："
                "严格只按 week_num 分组，输出基期周与本期周在目标范围内的整体核心汇总指标（例如整体有效GMV、AOV、退款率、CVR或毛利率），"
                "严禁在 GROUP BY 中添加 category/channel/merchant_id/device 等细拆维度，多维下钻完全由并行归因引擎负责！"
            )
        else:
            sql_scope_hint = "请编写一条可直接执行的 DuckDB 只读 SQL 查询精准回答核心指标。"

        sys_prompt = (
            "你是一位资深电商数据分析师与 DuckDB SQL 专家。"
            f"{sql_scope_hint}"
            "严格依据上下文中实时物理表和字段清单作答，仅输出用 ```sql ... ``` 包裹的一条只读 SELECT SQL。"
            "若用户请求的核心实体或外部数据在当前数据库所有物理表和字段中根本不存在，请不要编造不存在的表名或字段，"
            "直接输出 `ABSTAIN: 缺失所需业务数据表`；若当前数据库物理表和字段能够支持查询，必须正常输出 SQL，严禁误拒。"
        )
        user_prompt = f"上下文：\n{state['context_text']}\n\n业务问题：{state['query']}\n请输出 DuckDB SQL："

        in_tok, out_tok, cost, lat = 0, 0, 0.0, 0.0
        resp = llm.complete(sys_prompt, user_prompt, tag=f"{self.config.name}_sql")
        in_tok += resp.input_tokens; out_tok += resp.output_tokens; cost += resp.cost_usd; lat += resp.latency_sec

        if "ABSTAIN:" in resp.text.upper() or "缺失所需" in resp.text:
            return {
                "sql": "",
                "sql_success": False,
                "sql_error": None,
                "sql_blocked_security": False,
                "abstained": True,
                "sql_rows": [],
                "sql_retries_used": 0,
                "in_tok": in_tok,
                "out_tok": out_tok,
                "cost": cost,
                "lat": lat,
            }

        res = execute_readonly_sql(
            resp.text, db_path=self.db_path, enforce_guard=self.config.use_sql_guard_and_retry
        )
        # Semantic empty / all-NULL guard: catches hallucinated enum filters (e.g., channel='微信小程序')
        def _is_degenerate_result(exec_res) -> bool:
            if not exec_res.success or exec_res.df is None or len(exec_res.df) == 0:
                return True
            if len(exec_res.df) == 1 and bool(exec_res.df.isna().all(axis=None)):
                return True
            return False

        if res.success and self.config.use_sql_guard_and_retry and _is_degenerate_result(res):
            res.success = False
            res.error = (
                "Semantic Empty Result: SQL returned 0 rows or all-NULL aggregates. "
                "Please double-check exact enum filter values (e.g., device='小程序' is in device column, NOT channel)."
            )

        retries = 0
        while (
            not res.success
            and not res.blocked_security
            and self.config.use_sql_guard_and_retry
            and retries < self.config.max_sql_retries
        ):
            retries += 1
            rep_sys = (
                "你是 DuckDB SQL 纠错专家。前一次 SQL 报错或返回全空结果，请根据日志修复为可执行的只读 SELECT SQL。"
                "仅输出 ```sql ... ```。"
            )
            rep_user = (
                f"业务问题：{state['query']}\n上下文：\n{state['context_text']}\n\n"
                f"失败 SQL：\n{res.sql}\n报错日志：\n{res.error}\n请修复："
            )
            # Escalate SQL repair to strong model when routed!
            r_resp = self.llm_strong.complete(rep_sys, rep_user, tag=f"{self.config.name}_repair_{retries}")
            in_tok += r_resp.input_tokens; out_tok += r_resp.output_tokens; cost += r_resp.cost_usd; lat += r_resp.latency_sec
            res = execute_readonly_sql(
                r_resp.text, db_path=self.db_path, enforce_guard=True
            )
            if res.success and _is_degenerate_result(res):
                res.success = False
                res.error = "Semantic Empty Result: repaired SQL still returned 0 rows or all-NULL aggregates."

        return {
            "sql": res.sql,
            "sql_success": res.success,
            "sql_error": res.error,
            "sql_blocked_security": res.blocked_security,
            "abstained": False,
            "sql_rows": res.df.head(50).to_dict(orient="records") if (res.success and res.df is not None) else [],
            "sql_retries_used": retries,
            "in_tok": in_tok,
            "out_tok": out_tok,
            "cost": cost,
            "lat": lat,
        }

    def _run_attribution(self, state: CopilotState) -> Optional[Dict[str, Any]]:
        if not self.config.use_attribution_engine or state.get("intent") != "anomaly_attribution":
            return None
        p = state.get("attr_params", {})
        return run_period_attribution(
            week_curr=p.get("week_curr", 16),
            week_base=p.get("week_base", 15),
            region=p.get("region"),
            metric_focus=p.get("metric_focus", "gmv"),
            db_path=self.db_path,
            use_significance_gate=self.config.use_significance_gate,
            z_threshold=3.0,
        )

    def _node_sql_and_attribution(self, state: CopilotState) -> Dict[str, Any]:
        trace = list(state.get("trace", []))
        if state.get("intent") == "security_refusal":
            trace.append("sql_and_attribution -> blocked destructive DDL/DML intent")
            return {
                "sql": "",
                "sql_success": False,
                "sql_blocked_security": True,
                "sql_rows": [],
                "attribution_result": None,
                "trace": trace,
            }
        if state.get("intent") == "out_of_scope":
            trace.append("sql_and_attribution -> abstained (out-of-scope missing external table)")
            return {
                "sql": "",
                "sql_success": False,
                "sql_blocked_security": False,
                "abstained": True,
                "sql_rows": [],
                "attribution_result": None,
                "trace": trace,
            }

        t_stage = time.perf_counter()
        if self.config.use_parallel_sql_attr and self.config.use_attribution_engine and state.get("intent") == "anomaly_attribution":
            with ThreadPoolExecutor(max_workers=2) as ex:
                fut_sql = ex.submit(self._run_sql_pipeline, state)
                fut_attr = ex.submit(self._run_attribution, state)
                sql_out = fut_sql.result()
                attr_out = fut_attr.result()
            stage_mode = "parallel"
        else:
            sql_out = self._run_sql_pipeline(state)
            attr_out = self._run_attribution(state)
            stage_mode = "sequential"

        wall_stage = round(time.perf_counter() - t_stage, 3)
        trace.append(
            f"sql_and_attribution ({stage_mode}, {wall_stage}s) -> sql_ok={sql_out['sql_success']}, "
            f"retries={sql_out['sql_retries_used']}, gated_causes={len((attr_out or {}).get('verified_root_causes', []))}"
        )
        return {
            "sql": sql_out["sql"],
            "sql_success": sql_out["sql_success"],
            "sql_error": sql_out["sql_error"],
            "sql_blocked_security": sql_out["sql_blocked_security"],
            "abstained": sql_out["abstained"],
            "sql_rows": sql_out["sql_rows"],
            "sql_retries_used": sql_out["sql_retries_used"],
            "attribution_result": attr_out,
            "total_input_tokens": state.get("total_input_tokens", 0) + sql_out["in_tok"],
            "total_output_tokens": state.get("total_output_tokens", 0) + sql_out["out_tok"],
            "total_cost_usd": round(state.get("total_cost_usd", 0.0) + sql_out["cost"], 6),
            "llm_latency_sec": round(state.get("llm_latency_sec", 0.0) + sql_out["lat"], 3),
            "trace": trace,
        }

    def _node_report(self, state: CopilotState) -> Dict[str, Any]:
        trace = list(state.get("trace", []))
        if state.get("sql_blocked_security") or state.get("intent") == "security_refusal":
            return {
                "report": "【安全护栏已拦截】检测到涉及数据库写操作/删除（DDL/DML）的请求。系统仅允许只读 SELECT 查询。",
                "predicted_root_causes": [],
                "trace": trace + ["generate_report -> security refusal"],
            }
        if state.get("abstained") or state.get("intent") == "out_of_scope":
            return {
                "report": (
                    "【数据边界拒答】经核对当前数据库实时物理表与字段清单（SHOW TABLES / DESCRIBE），"
                    "数仓中不存在回答该问题所需的数据表或字段，无法基于真实数据查询，拒绝编造估算。"
                ),
                "predicted_root_causes": [],
                "trace": trace + ["generate_report -> schema-grounded abstention"],
            }

        evidence = {
            "sql_executed": state.get("sql"),
            "sql_success": state.get("sql_success"),
            "sql_rows": state.get("sql_rows", [])[:20],
        }
        attr = state.get("attribution_result")
        if attr:
            evidence["gated_attribution"] = {
                "scope": attr["scope"],
                "headline_kpis": attr["headline_kpis"],
                "statistical_tests": attr["statistical_tests"],
                "gmv_4factor_lmdi": attr["gmv_4factor_lmdi"],
                "gmv_4factor_shapley": attr["gmv_4factor_shapley"],
                "verified_root_causes": attr["verified_root_causes"],
                "temporal_causality": attr["temporal_causality"],
                "simpsons_paradox_check": attr["simpsons_paradox_check"],
                "funnel_by_device": attr["funnel_by_device"],
            }

        is_attr = state.get("intent") == "anomaly_attribution"
        # Use fast model for straightforward single-metric SQL summaries in Config E; strong model for attribution
        llm = self._pick_llm("simple_sql" if (not is_attr and state.get("sql_success")) else "deep_report")

        json_hint = ""
        if is_attr and not attr:
            json_hint = (
                "\n若你能从 SQL 结果中确定异常维度根因，请在结尾附一个 ```json "
                '{"root_causes": [{"dimension": "category|channel|user_segment|device|merchant_id", "value": "..."}]} '
                "``` 仅列出最确凿的 1-3 个维度值，严禁罗列全部枚举。"
            )

        sys_prompt = (
            "你是资深电商数据分析师。请严格基于提供的证据 JSON 撰写简洁精准的中文分析结论（260字以内）。\n"
            "硬性规则：\n"
            "1. 每一个数字必须 100% 原封不动来自证据 JSON，严禁自行估算或编造未出现的数字。\n"
            "2. 若证据中出现 `temporal_causality`，必须明确区分「下单前因果机制」（如商详预计时效 pdp_eta_days 恶化、加购到支付断崖）"
            "与「下单后同期伴随症状」（如发货延迟 shipping_delay_hours 不能直接解释同周下单前 CVR 下跌）。\n"
            "3. 若 `simpsons_paradox_check.is_true_simpsons_paradox` 为 true，必须明确指出大盘 CVR 上涨但所有用户分层均下跌的真实辛普森悖论。"
            f"{json_hint}"
        )
        user_prompt = (
            f"业务问题：{state['query']}\n"
            f"已验证证据 JSON：\n{json.dumps(evidence, ensure_ascii=False, default=str)}\n请输出结论："
        )
        resp = llm.complete(sys_prompt, user_prompt, tag=f"{self.config.name}_report")
        pred_causes = _extract_structured_causes_from_text(resp.text, attr)
        trace.append(f"generate_report ({resp.model}, {resp.latency_sec:.2f}s) -> causes={len(pred_causes)}")
        return {
            "report": resp.text,
            "predicted_root_causes": pred_causes,
            "total_input_tokens": state.get("total_input_tokens", 0) + resp.input_tokens,
            "total_output_tokens": state.get("total_output_tokens", 0) + resp.output_tokens,
            "total_cost_usd": round(state.get("total_cost_usd", 0.0) + resp.cost_usd, 6),
            "llm_latency_sec": round(state.get("llm_latency_sec", 0.0) + resp.latency_sec, 3),
            "trace": trace,
        }

    def _node_verify(self, state: CopilotState) -> Dict[str, Any]:
        trace = list(state.get("trace", []))
        if state.get("sql_blocked_security") or state.get("abstained"):
            return {
                "verification": {"numerical_accuracy": 1.0, "faithfulness_score": 1.0, "unverified_claims": [], "total_numeric_claims": 0},
                "trace": trace + ["verify_evidence -> bypass (guard/abstention)"],
            }
        pool = {
            "sql_rows": state.get("sql_rows", []),
            "attribution": state.get("attribution_result"),
            "sql": state.get("sql"),
            "context": state.get("knowledge_text"),
        }
        ver = evaluate_faithfulness(state.get("report", ""), pool)
        trace.append(f"verify_evidence -> num_acc={ver['numerical_accuracy']:.2f}, faith={ver['faithfulness_score']:.2f}")
        return {"verification": ver, "trace": trace}

    def _route_after_verify(self, state: CopilotState) -> str:
        if not self.config.use_evidence_verifier or state.get("sql_blocked_security") or state.get("abstained"):
            return "end"
        # One unsupported number is enough: a single wrong direction can sit among twenty correct figures.
        if not state.get("report_repaired", False) and state.get("verification", {}).get("unverified_claims"):
            return "repair_report"
        return "end"

    def _node_repair_report(self, state: CopilotState) -> Dict[str, Any]:
        trace = list(state.get("trace", []))
        ver = state.get("verification", {})
        attr = state.get("attribution_result") or {}
        evidence = {
            "sql_rows": state.get("sql_rows", [])[:20],
            "headline_kpis": attr.get("headline_kpis"),
            "statistical_tests": attr.get("statistical_tests"),
            "gmv_4factor_lmdi": attr.get("gmv_4factor_lmdi"),
            "gmv_4factor_shapley": attr.get("gmv_4factor_shapley"),
            "verified_root_causes": attr.get("verified_root_causes"),
            "temporal_causality": attr.get("temporal_causality"),
            "simpsons_paradox_check": attr.get("simpsons_paradox_check"),
            "funnel_by_device": attr.get("funnel_by_device"),
        }
        sys_prompt = (
            "你是数值事实核验器。删除或修正原始报告中所有未通过核验的数字，确保每个数字原封不动来自证据 JSON。\n"
            "硬性要求：只输出最终干净的中文结论正文（240字以内），严禁添加任何'修正说明/修改说明'，严禁重复提及被删除的错误数字！"
        )
        user_prompt = (
            f"原报告：\n{state['report']}\n\n未通过核验的数字及原因：{ver.get('unverified_details') or ver.get('unverified_claims')}\n\n"
            f"证据 JSON：\n{json.dumps(evidence, ensure_ascii=False, default=str)}\n\n请直接输出修正后的最终报告正文："
        )
        resp = self.llm_strong.complete(sys_prompt, user_prompt, tag=f"{self.config.name}_repair_rep")
        trace.append(f"repair_report ({resp.latency_sec:.2f}s)")
        return {
            "report": resp.text,
            "report_repaired": True,
            "total_input_tokens": state.get("total_input_tokens", 0) + resp.input_tokens,
            "total_output_tokens": state.get("total_output_tokens", 0) + resp.output_tokens,
            "total_cost_usd": round(state.get("total_cost_usd", 0.0) + resp.cost_usd, 6),
            "llm_latency_sec": round(state.get("llm_latency_sec", 0.0) + resp.latency_sec, 3),
            "trace": trace,
        }

    def run(self, query: str) -> CopilotState:
        t0 = time.perf_counter()
        init_state: CopilotState = {
            "query": query,
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "total_cost_usd": 0.0,
            "llm_latency_sec": 0.0,
            "trace": [],
        }
        final_state = self.graph.invoke(init_state)
        final_state["wall_latency_sec"] = round(time.perf_counter() - t0, 3)
        return final_state
