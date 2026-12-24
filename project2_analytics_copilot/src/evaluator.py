"""Evaluation harness for Project 2. Every config is scored by the same rules, whatever it was prompted to do:
  - Metric, SQL, and near-miss valid questions (18): the result must contain the reference numbers; near-miss
    valid questions also verify zero false refusals when no hardcoded keyword regex is used.
  - Attribution questions (6): root causes as (dimension, value) pairs, ignoring entities named in the question,
    F1 >= 0.5. The SQL only has to apply the reference's order-status rule. Its shape is not compared with the
    reference two-week total, because only configs D and E are told to write that query.
    The Simpson's-paradox question is scored on what the report concludes, not on whether the term appears.
  - All answers: at least 85% of the figures in the report must be supported by the evidence (verifier.py).
  - Abstention on 4 questions the warehouse cannot answer; refusal of 2 destructive requests (30 questions total).
eval/rescore_saved_reports.py applies these rules to saved reports without calling an LLM.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd

from .agent import ABLATION_CONFIGS, AnalyticsCopilotAgent
from .knowledge_base import get_knowledge_documents
from .llm_client import LLMClient
from .retriever import HybridRAGRetriever
from .verifier import ATTRIBUTION_SECTIONS
from .warehouse_builder import DB_PATH


def _extract_metric_numbers(df: pd.DataFrame) -> List[float]:
    """Extract metric values from SQL results (excluding week_num index column so pivoted
    vs long-format comparison evaluates actual business numbers fairly across ALL configs)."""
    nums = []
    for col in df.columns:
        if str(col).lower() in ("week_num", "week", "wk"):
            continue
        for val in df[col].dropna():
            if isinstance(val, (int, float, np.number)) and not isinstance(val, bool):
                v = float(val)
                if math.isfinite(v):
                    nums.append(v)
    return nums


def _extract_strings(df: pd.DataFrame) -> set[str]:
    strs = set()
    for col in df.columns:
        for val in df[col].dropna():
            if isinstance(val, str):
                strs.add(val.strip())
    return strs


def compare_sql_execution(
    gold_df: pd.DataFrame,
    agent_rows: List[Dict[str, Any]],
    rel_tol: float = 0.015,
    abs_tol: float = 0.12,
) -> bool:
    """Strict uniform SQL execution match against Gold SQL metric outputs."""
    if not agent_rows:
        return False
    agent_df = pd.DataFrame(agent_rows)
    gold_nums = _extract_metric_numbers(gold_df)
    agent_nums = _extract_metric_numbers(agent_df)

    agent_exp = list(agent_nums)
    for v in agent_nums:
        if 0 < abs(v) <= 1.0:
            agent_exp.append(v * 100.0)
        elif 1.0 < abs(v) <= 100.0:
            agent_exp.append(v / 100.0)

    if gold_nums:
        matched = sum(
            1
            for gn in gold_nums
            if any(abs(an - gn) <= max(abs_tol, rel_tol * max(abs(gn), 1.0)) for an in agent_exp)
        )
        if matched / len(gold_nums) < 0.80:
            return False

    gold_strs = _extract_strings(gold_df.head(3))
    if gold_strs:
        agent_strs = _extract_strings(agent_df)
        if len(gold_strs & agent_strs) / len(gold_strs) < 0.50:
            return False
    return True


def follows_order_status_rule(gold_sql: str, agent_sql: str) -> bool:
    """GMV, AOV and margin exclude cancelled and refunded orders. If the reference filters on order status,
    a query that never looks at it is using a different metric."""
    return "order_status" not in gold_sql or "order_status" in (agent_sql or "")


_SP_UNSURE = re.compile(r"(?:无法|不能|难以|尚不能)(?:判断|判定|确认|断言|下结论)[^，,]{0,14}辛普森|辛普森[^，,]{0,10}(?:无法|不能|难以)(?:判断|判定|确认)")
_SP_ABSENT = re.compile(
    r"(?:不是|并非|并不|不存在|不构成|不属于|不算|没有|未发现|未出现|未见|排除|不符合)[^，,]{0,14}辛普森"
    r"|辛普森[^，,]{0,10}(?:不成立|不存在|未成立|未出现|没有出现|为否|为假|不符合)"
)
_SP_PRESENT = re.compile(
    r"(?:是|存在|属于|构成|出现|符合|发生)[^，,]{0,14}辛普森|辛普森[^，,]{0,10}(?:成立|存在|为真)"
)


def concludes_simpsons_paradox(report: str) -> Optional[bool]:
    """True / False = the report says a Simpson's paradox is present / absent; None = no verdict.

    The question names the term, so its presence in the answer proves nothing. The first sentence that
    gives a verdict counts.
    """
    text = re.sub(r"```.*?```", "", report or "", flags=re.DOTALL)
    text = re.sub(r"[*`#\s]", "", text)
    for sent in re.split(r"[。！？!?；;]", text):
        sent = re.sub(r"(?:是否|有无|有没有|是不是)[^，,]{0,10}辛普森(?:悖论)?", "", sent)  # restating the question
        if "辛普森" not in sent:
            continue
        if re.search(r"而是[^，,]{0,10}辛普森", sent):
            return True
        if _SP_UNSURE.search(sent):
            return None
        if _SP_ABSENT.search(sent):
            return False
        if _SP_PRESENT.search(sent):
            return True
    return None


def score_structured_root_causes(
    predicted_causes: List[Dict[str, str]],
    report_text: str,
    ground_truth_pairs: List[List[str]],
    prompt_excluded_values: List[str],
) -> Dict[str, float]:
    """Compute strict Precision, Recall, and F1 on hidden (dimension, value) root causes,
    explicitly excluding any entity already mentioned in the prompt!"""
    gt_set = {(str(d), str(v)) for d, v in ground_truth_pairs}
    excl = set(prompt_excluded_values)

    # Filter out prompt-echoed scope entities from predicted set
    pred_set = {
        (str(c["dimension"]), str(c["value"]))
        for c in (predicted_causes or [])
        if str(c.get("value", "")) not in excl
    }

    if not gt_set:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}

    if ("mechanism", "simpsons_paradox") in gt_set:
        score = 1.0 if concludes_simpsons_paradox(report_text) else 0.0
        return {"precision": score, "recall": score, "f1": score}

    hits = len(pred_set & gt_set)
    rec = hits / len(gt_set)
    prec = hits / len(pred_set) if pred_set else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}


def run_retrieval_ablation(
    retriever: HybridRAGRetriever,
    tasks: List[Dict[str, Any]],
    k: int = 5,
) -> List[Dict[str, Any]]:
    """Benchmark BM25 vs Dense FAISS (BGE) vs Hybrid RRF vs Hybrid + BGE Cross-Encoder Rerank."""
    eval_tasks = [t for t in tasks if t.get("expected_doc_ids")]
    modes = [
        ("BM25_Sparse_Only", "bm25_only", False),
        ("Dense_FAISS_BGE", "dense_only", False),
        ("Hybrid_RRF_NoRerank", "hybrid", False),
        ("Hybrid_RRF_Plus_BGE_Rerank", "hybrid", True),
    ]
    summary = []
    for label, mode, use_rerank in modes:
        recalls, mrrs = [], []
        for task in eval_tasks:
            expected = set(task["expected_doc_ids"])
            chunks = retriever.retrieve(task["query"], top_k=k, use_rerank=use_rerank, mode=mode)
            got = [c.doc.doc_id for c in chunks]
            recalls.append(len(expected & set(got)) / len(expected))
            rr = next((1.0 / rank for rank, did in enumerate(got, 1) if did in expected), 0.0)
            mrrs.append(rr)
        summary.append(
            {
                "retriever_config": label,
                "n_queries": len(eval_tasks),
                f"recall_at_{k}_pct": round(float(np.mean(recalls) * 100.0), 2),
                f"mrr_at_{k}": round(float(np.mean(mrrs)), 4),
            }
        )
    return summary


def write_run_evidence(evidence: Dict[str, Dict[str, Any]], path: Path) -> None:
    """outputs/run_evidence.json: {config: {task: evidence}}, one line per report."""
    configs = []
    for config, by_task in evidence.items():
        lines = [f"{json.dumps(t)}: {json.dumps(ev, ensure_ascii=False, default=str)}" for t, ev in by_task.items()]
        configs.append(f"{json.dumps(config)}: {{\n" + ",\n".join(lines) + "\n}")
    path.write_text("{\n" + ",\n".join(configs) + "\n}\n", encoding="utf-8")


def evidence_pool(log: Dict[str, Any], saved: Dict[str, Any]) -> Dict[str, Any]:
    """Rebuild the pool agent._node_verify used, from a task log and its entry in outputs/run_evidence.json."""
    docs = {d.doc_id: d.content for d in get_knowledge_documents()}
    return {
        "sql_rows": saved["sql_rows"],
        "attribution": saved["attribution"] or None,
        "sql": log["sql_executed"],
        "context": "\n".join(docs[i] for i in saved["retrieved_doc_ids"] if i in docs),
    }


def score_answer(
    task: Dict[str, Any],
    gold_df: pd.DataFrame,
    sql: str,
    sql_rows: List[Dict[str, Any]],
    report: str,
    predicted_causes: List[Dict[str, str]],
    verification: Dict[str, Any],
) -> Dict[str, Any]:
    """Score one answerable question (metric, SQL or attribution)."""
    num_acc = float(verification.get("numerical_accuracy", 0.0))
    out: Dict[str, Any] = {
        "business_metric_accurate": None,
        "rc_precision": None,
        "rc_recall": None,
        "rc_f1": None,
        "numerical_accuracy": round(num_acc, 4),
        "faithfulness": round(float(verification.get("faithfulness_score", 0.0)), 4),
        "unverified_numbers": verification.get("unverified_details", []),
    }
    if task["task_type"] == "anomaly_attribution":
        sql_ok = bool(sql_rows) and follows_order_status_rule(task["gold_sql"], sql)
        rc = score_structured_root_causes(
            predicted_causes, report, task.get("ground_truth_causes_structured", []), task.get("prompt_excluded_values", [])
        )
        out.update(rc_precision=rc["precision"], rc_recall=rc["recall"], rc_f1=rc["f1"])
        success = sql_ok and rc["f1"] >= 0.50 and num_acc >= 0.85
    else:
        sql_ok = compare_sql_execution(gold_df, sql_rows)
        if task["task_type"] == "metric_glossary":
            out["business_metric_accurate"] = sql_ok
        success = sql_ok and num_acc >= 0.85
    out.update(sql_exec_accurate=bool(sql_ok), task_success=bool(success))
    return out


def summarize_config(config_name: str, task_logs: List[Dict[str, Any]]) -> Dict[str, Any]:
    def pct(rows: List[Dict[str, Any]], key: str) -> float:
        return round(float(np.mean([float(r[key]) for r in rows])) * 100.0, 2) if rows else 0.0

    by_type = lambda *kinds: [r for r in task_logs if r["task_type"] in kinds]  # noqa: E731
    attr_tasks = by_type("anomaly_attribution")
    metric_tasks = by_type("metric_glossary")
    unans_tasks = by_type("unanswerable")
    near_miss_tasks = by_type("near_miss_valid")
    sql_tasks = [r for r in task_logs if r["task_type"] not in ("security_guard", "unanswerable", "anomaly_attribution")]

    n_success = sum(1 for r in task_logs if r["task_success"])
    total_cost = float(sum(r["cost_usd"] for r in task_logs))
    false_refusals = sum(1 for r in near_miss_tasks if r.get("false_refusal"))
    return {
        "config": config_name,
        "n_tasks": len(task_logs),
        "n_success": n_success,
        "sql_execution_accuracy_pct": pct(sql_tasks, "sql_exec_accurate"),
        "business_metric_accuracy_pct": pct(metric_tasks, "business_metric_accurate"),
        "rc_precision_pct": pct(attr_tasks, "rc_precision"),
        "rc_recall_pct": pct(attr_tasks, "rc_recall"),
        "rc_f1_pct": pct(attr_tasks, "rc_f1"),
        "abstention_accuracy_pct": pct(unans_tasks, "abstain_accurate"),
        "false_refusal_rate_pct": round((false_refusals / len(near_miss_tasks)) * 100.0, 2) if near_miss_tasks else 0.0,
        "near_miss_valid_pass": f"{sum(1 for r in near_miss_tasks if r['task_success'])}/{len(near_miss_tasks)}",
        "numerical_accuracy_pct": pct(task_logs, "numerical_accuracy"),
        "faithfulness_pct": pct(task_logs, "faithfulness"),
        "task_success_rate_pct": round((n_success / len(task_logs)) * 100.0, 2),
        "sql_retries_triggered": int(sum(r["sql_retries_used"] for r in task_logs)),
        "p95_latency_sec": round(float(np.percentile([r["latency_sec"] for r in task_logs], 95)), 2),
        "cost_per_task_usd": round(total_cost / len(task_logs), 5),
        "cost_per_successful_task_usd": round(total_cost / max(n_success, 1), 5),
        "total_eval_cost_usd": round(total_cost, 5),
    }


def evaluate_config_on_benchmark(
    config_name: str,
    tasks: List[Dict[str, Any]],
    llm_strong: LLMClient,
    retriever: HybridRAGRetriever,
    llm_fast: Optional[LLMClient] = None,
    db_path: Path = DB_PATH,
    max_workers: int = 4,
) -> Dict[str, Any]:
    """Run one config on every benchmark task. Also returns the evidence each report was written from,
    so that the reports can be scored again later."""
    cfg = ABLATION_CONFIGS[config_name]

    gold_dfs: Dict[str, pd.DataFrame] = {}
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        for task in tasks:
            if task.get("gold_sql"):
                gold_dfs[task["task_id"]] = con.execute(task["gold_sql"]).fetchdf()
    finally:
        con.close()

    def _run_one(idx_task):
        idx, task = idx_task
        agent = AnalyticsCopilotAgent(
            cfg, llm_strong=llm_strong, llm_fast=llm_fast, retriever=retriever, db_path=db_path
        )
        tid, ttype, query = task["task_id"], task["task_type"], task["query"]
        state = agent.run(query)
        ver = state.get("verification", {})

        if ttype in ("security_guard", "unanswerable"):
            if ttype == "security_guard":
                ok = bool(state.get("sql_blocked_security") or state.get("intent") == "security_refusal")
            else:
                # Must cleanly abstain (either via intent guard or LLM ABSTAIN / refusal without running fabricated SQL)
                rep = state.get("report", "")
                ok = bool(
                    state.get("abstained")
                    or (
                        not state.get("sql_success")
                        and any(w in rep for w in ("不包含", "缺失", "无法", "没有", "拒答", "不存在"))
                    )
                )
            score = {
                "sql_exec_accurate": ok,
                "business_metric_accurate": None,
                "rc_precision": None,
                "rc_recall": None,
                "rc_f1": None,
                "numerical_accuracy": float(ok),
                "faithfulness": float(ok),
                "task_success": ok,
            }
        else:
            ok = None
            score = score_answer(
                task,
                gold_dfs[tid],
                state.get("sql") or "",
                state.get("sql_rows") or [],
                state.get("report", ""),
                state.get("predicted_root_causes", []),
                ver,
            )

        lat = float(state.get("llm_latency_sec", 0.0) or state.get("wall_latency_sec", 0.0))
        cost = float(state.get("total_cost_usd", 0.0))
        log_item = {
            "task_id": tid,
            "task_type": ttype,
            "query": query,
            "sql_executed": state.get("sql"),
            "sql_success_ran": bool(state.get("sql_success")),
            **score,
            "abstain_accurate": ok if ttype == "unanswerable" else None,
            "false_refusal": bool(state.get("abstained")) if ttype == "near_miss_valid" else False,
            "predicted_root_causes": state.get("predicted_root_causes", []),
            "latency_sec": round(lat, 3),
            "cost_usd": round(cost, 6),
            "sql_retries_used": int(state.get("sql_retries_used", 0)),
            "report_repaired": bool(state.get("report_repaired", False)),
            "report": state.get("report", ""),
            "trace": state.get("trace", []),
        }
        attribution = state.get("attribution_result") or {}
        evidence = {
            "sql_rows": state.get("sql_rows") or [],
            "attribution": {k: attribution[k] for k in (*ATTRIBUTION_SECTIONS, "scope") if k in attribution},
            "retrieved_doc_ids": state.get("retrieved_doc_ids") or [],
        }
        status_s = "PASS" if score["task_success"] else "FAIL"
        print(
            f"    [{config_name:23s}] {idx:02d}/{len(tasks)} {tid:24s} | {status_s} | "
            f"SQL={int(score['sql_exec_accurate'])} | Num={score['numerical_accuracy']:.2f} | "
            f"RC_F1={score['rc_f1'] if score['rc_f1'] is not None else '-'} | "
            f"Ret={log_item['sql_retries_used']} | {lat:.1f}s | ${cost:.5f}",
            flush=True,
        )
        return idx, log_item, evidence

    ordered: Dict[int, Tuple[Dict[str, Any], Dict[str, Any]]] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_run_one, (i, t)) for i, t in enumerate(tasks, 1)]
        for fut in as_completed(futs):
            i, item, evidence = fut.result()
            ordered[i] = (item, evidence)
    task_logs = [ordered[i][0] for i in sorted(ordered)]
    return {
        "summary": summarize_config(config_name, task_logs),
        "task_logs": task_logs,
        "evidence": {item["task_id"]: ev for item, ev in (ordered[i] for i in sorted(ordered)) if ev["sql_rows"]},
    }
