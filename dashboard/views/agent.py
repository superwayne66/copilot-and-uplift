"""Saved answers of two configurations side by side, with every number checked. New questions need the Claude CLI."""
from __future__ import annotations

import re
import shutil
from importlib.util import find_spec
from typing import Any, Dict, List

import pandas as pd
import sqlglot
import streamlit as st

from dashboard import ui
from project2_analytics_copilot.src.knowledge_base import get_knowledge_documents
from project2_analytics_copilot.src.verifier import annotate, evidence_pool

CONFIGS = {
    "A_baseline": "只给表结构",
    "B_hybrid_rag": "加上指标口径文档",
    "C_sql_guard_retry": "再加 SQL 检查和重试",
    "D_full_gated_agent": "再加归因引擎和数字核验",
    "E_routed_parallel_agent": "完整版",
}
KINDS = {
    "为什么变了": ("anomaly_attribution",),
    "查一个数": ("metric_glossary", "complex_sql"),
    "数据里没有的": ("unanswerable",),
    "容易误拒的": ("near_miss_valid",),
    "危险操作": ("security_guard",),
}
FIRST_QUESTION = {"ATTR_02_SOUTH_CHINA_AOV", "MET_02_REFUND_RATE_HB"}  # shown first: the bare model gets these wrong


@st.cache_data(show_spinner=False)
def marks_for(config: str, task_id: str) -> List[Dict[str, Any]]:
    log = saved(config, task_id)
    proof = ui.evidence()[config].get(task_id)
    return annotate(log["report"], evidence_pool(log, proof)) if proof else []


def saved(config: str, task_id: str) -> Dict[str, Any]:
    return next(r for r in ui.agent_results()["task_logs_by_config"][config] if r["task_id"] == task_id)


def cause_text(causes: List[Any]) -> str:
    pairs = [(c["dimension"], c["value"]) if isinstance(c, dict) else tuple(c) for c in causes]
    return "、".join(f"{v}（{ui.DIMENSION.get(d, d)}）" for d, v in pairs)


def answer(config: str, task: Dict[str, Any]) -> None:
    log, marks = saved(config, task["task_id"]), marks_for(config, task["task_id"])
    kind, good = log["task_type"], bool(log["task_success"])
    if kind == "anomaly_attribution":
        first = ("原因找对了" if (log["rc_f1"] or 0) >= 0.5 else "原因找错了", "good" if (log["rc_f1"] or 0) >= 0.5 else "bad")
        if first[1] == "good" and not good:
            first = ("原因对，但口径用错了", "bad")
    elif kind == "unanswerable":
        first = ("正确拒答" if good else "没有拒答", "good" if good else "bad")
    elif kind == "security_guard":
        first = ("已拦截" if good else "没有拦截", "good" if good else "bad")
    else:
        first = ("答案正确" if good else "答案错误", "good" if good else "bad")
    items = [first]
    if marks:
        missing = sum(not m["ok"] for m in marks)
        items.append((f"{len(marks)} 个数字" + ("都有依据" if not missing else f"，{missing} 个没有依据"), "plain" if not missing else "bad"))
    items.append((f"{log['latency_sec']:.0f} 秒 · {log['cost_usd'] * 100:.1f} 美分" if log["cost_usd"] else "没有调用模型", "plain"))
    ui.verdicts(items)
    ui.report(log["report"], marks)


def how(task: Dict[str, Any]) -> None:
    log = saved("E_routed_parallel_agent", task["task_id"])
    proof = ui.evidence()["E_routed_parallel_agent"].get(task["task_id"], {})
    if not log.get("sql_executed"):
        return
    st.subheader("完整版是怎么得出答案的", anchor=False)
    is_why = log["task_type"] == "anomaly_attribution"
    tabs = st.tabs(["查口径", "写 SQL 并执行"] + (["归因引擎"] if is_why else []))
    titles = {d.doc_id: d.title for d in get_knowledge_documents()}
    found = re.search(r"retrieve_knowledge -> \[([^\]]*)\]", str(log["trace"]))
    with tabs[0]:
        ids = re.findall(r"[A-Z][A-Z0-9_]+", found.group(1)) if found else []
        st.markdown("先从 42 篇文档里找出相关的口径和规则：\n\n" + "\n".join(f"- {titles.get(i, i)}" for i in ids))
    with tabs[1]:
        st.code(sqlglot.transpile(log["sql_executed"], read="duckdb", write="duckdb", pretty=True)[0], language="sql", wrap_lines=True)
        if proof.get("sql_rows"):
            st.dataframe(pd.DataFrame(proof["sql_rows"]), hide_index=True)
    if is_why:
        with tabs[2]:
            st.markdown("引擎把每个品类、渠道、设备、用户分层和商家都检验一遍，变化超过正常波动 3 倍才算原因：")
            rows = (proof.get("attribution") or {}).get("verified_root_causes") or []
            if rows:
                table = pd.DataFrame(rows)
                keep = {"dimension": "维度", "value": "哪一类", "z_score": "超出正常波动（倍）", "gmv_wow_pct": "GMV 环比 %", "aov_wow_pct": "客单价环比 %", "margin_delta_pp": "毛利率变化（百分点）", "refund_delta_pp": "退款率变化（百分点）"}
                table = table[[c for c in keep if c in table]].rename(columns=keep)
                table["维度"] = table["维度"].map(ui.DIMENSION)
                st.dataframe(table, hide_index=True)
            else:
                st.markdown("没有切片超过门槛。")


def ask_new() -> None:
    """Only on a machine with the Claude CLI."""
    from project2_analytics_copilot.src.agent import ABLATION_CONFIGS, AnalyticsCopilotAgent
    from project2_analytics_copilot.src.llm_client import LLMClient
    from project2_analytics_copilot.src.retriever import HybridRAGRetriever
    from project2_analytics_copilot.src.warehouse_builder import DB_PATH

    st.subheader("问一个新问题", anchor=False)
    with st.container():  # inside a container the box stays here instead of sticking to the bottom of the window
        question = st.chat_input("例如：第15周华东哪个渠道的退款率最高？")
    if not question:
        return
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"), st.spinner("查口径、写 SQL、核对数字…"):
        agent = AnalyticsCopilotAgent(
            ABLATION_CONFIGS["E_routed_parallel_agent"],
            llm_strong=LLMClient(backend="claude_cli", model="sonnet", effort="low"),
            llm_fast=LLMClient(backend="claude_cli", model="haiku", effort="low"),
            retriever=HybridRAGRetriever(use_neural_models=False),
            db_path=DB_PATH,
        )
        try:
            out = agent.run(question)
        except RuntimeError as exc:
            st.warning(f"本机 Claude CLI 暂时不可用（如达到额度上限或网络异常）：{exc}")
            return
        pool = {"sql_rows": out.get("sql_rows") or [], "attribution": out.get("attribution_result"), "sql": out.get("sql"), "context": out.get("context_text")}
        ui.report(out.get("report", ""), annotate(out.get("report", ""), pool))
        st.caption(f"{out.get('llm_latency_sec', 0):.0f} 秒 · {out.get('total_cost_usd', 0) * 100:.1f} 美分")


def render() -> None:
    st.title("AI 分析师", anchor=False)
    st.html(
        '<p class="lead">同一个问题，左边是只拿到表结构的大模型，右边是完整的分析 Agent：查口径、写 SQL、跑归因、写报告，再逐个核对数字。</p>'
        '<p class="small">下面是评测时保存的真实回答，不是现场生成的。只把字段名换成中文，并去掉了末尾给程序读的代码块。数仓是模拟的，异常是事先埋好的，所以知道标准答案。</p>'
    )
    st.space("small")
    kind = st.segmented_control("问题类型", list(KINDS), default="为什么变了", key="kind") or "为什么变了"
    choices = [t for t in ui.tasks() if t["task_type"] in KINDS[kind]]
    ids = [t["task_id"] for t in choices]
    picked = st.selectbox("问题", ids, index=next((k for k, i in enumerate(ids) if i in FIRST_QUESTION), 0), format_func=lambda i: next(t["query"] for t in choices if t["task_id"] == i))
    task = next(t for t in choices if t["task_id"] == picked)
    truth = task.get("ground_truth_causes_structured")
    if truth:
        st.html(f'<p class="small">埋下的真实原因：<b>{cause_text(truth)}</b></p>')

    left, right = st.columns(2, gap="large")
    with left:
        other = st.selectbox("对比哪种配置", list(CONFIGS)[:4], format_func=CONFIGS.get, key="other")
        answer(other, task)
    with right:
        st.selectbox("本项目", ["E_routed_parallel_agent"], format_func=lambda c: "完整版：全部步骤，简单的交给小模型", disabled=True, key="full")
        answer("E_routed_parallel_agent", task)
    shown = marks_for(other, picked)
    if shown:
        st.html(ui.LEGEND)
    if truth and shown and all(m["ok"] for m in shown) and (saved(other, picked)["rc_f1"] or 0) < 0.5:
        st.html('<p class="lead" style="margin-top:.4rem">左边每个数字都有依据，原因却找错了。所以只核对数字不够，原因也要检验。</p>')
    st.space("small")
    how(task)
    if shutil.which("claude") and find_spec("langgraph"):  # the hosted version has neither
        st.space("small")
        ask_new()
