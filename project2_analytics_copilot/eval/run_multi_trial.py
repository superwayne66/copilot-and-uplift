"""Run Project 2's 30-question benchmark across multiple independent uncached trials (e.g. 3–5 runs)
to measure run-to-run LLM variance instead of relying on a single run per configuration.

Usage:
    python -m project2_analytics_copilot.eval.run_multi_trial --trials 3

Design:
  - Trial 1 reuses the saved live run from outputs/project2_eval_results.json (already rescored under
    current rules) unless --fresh-all is passed.
  - Trials 2..T run completely uncached (`use_cache=False`) against the local Claude CLI.
  - Checkpoints incrementally to outputs/multi_trial_eval_results.json after every (trial, config)
    so interrupted runs can resume cleanly without repeating completed trials.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from project2_analytics_copilot.src.evaluator import evaluate_config_on_benchmark
from project2_analytics_copilot.src.llm_client import LLMClient
from project2_analytics_copilot.src.retriever import HybridRAGRetriever
from project2_analytics_copilot.src.warehouse_builder import DB_PATH, PROJECT2_DIR

CONFIG_ORDER = [
    "A_baseline",
    "B_hybrid_rag",
    "C_sql_guard_retry",
    "D_full_gated_agent",
    "E_routed_parallel_agent",
]
OUTPUTS = PROJECT2_DIR / "outputs"
MULTI_PATH = OUTPUTS / "multi_trial_eval_results.json"
MULTI_CSV = OUTPUTS / "multi_trial_summary.csv"


def _aggregate(trials_data: List[Dict[str, Any]], tasks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute mean/min/max/std across independent trials for each config, plus per-task stability."""
    n_trials = len(trials_data)
    summary_rows: List[Dict[str, Any]] = []
    per_task_pass: Dict[str, Dict[str, int]] = {}

    for cfg in CONFIG_ORDER:
        cfg_summaries = [t["summaries"][cfg] for t in trials_data if cfg in t["summaries"]]
        if not cfg_summaries:
            continue
        succ = [s["n_success"] for s in cfg_summaries]
        sr = [s["task_success_rate_pct"] for s in cfg_summaries]
        sql = [s["sql_execution_accuracy_pct"] for s in cfg_summaries]
        met = [s["business_metric_accuracy_pct"] for s in cfg_summaries]
        rcf1 = [s["rc_f1_pct"] for s in cfg_summaries]
        cost_c = [s["cost_per_task_usd"] * 100.0 for s in cfg_summaries]
        p95 = [s["p95_latency_sec"] for s in cfg_summaries]
        fr = [s["false_refusal_rate_pct"] for s in cfg_summaries]
        ab = [s["abstention_accuracy_pct"] for s in cfg_summaries]
        retries = [s["sql_retries_triggered"] for s in cfg_summaries]

        summary_rows.append(
            {
                "config": cfg,
                "n_trials": len(cfg_summaries),
                "n_tasks": int(cfg_summaries[0]["n_tasks"]),
                "n_success_per_trial": succ,
                "n_success_mean": round(float(np.mean(succ)), 2),
                "n_success_std": round(float(np.std(succ, ddof=1)) if len(succ) > 1 else 0.0, 2),
                "n_success_min": int(min(succ)),
                "n_success_max": int(max(succ)),
                "task_success_rate_mean_pct": round(float(np.mean(sr)), 2),
                "task_success_rate_min_pct": round(float(min(sr)), 2),
                "task_success_rate_max_pct": round(float(max(sr)), 2),
                "sql_accuracy_mean_pct": round(float(np.mean(sql)), 2),
                "metric_accuracy_mean_pct": round(float(np.mean(met)), 2),
                "rc_f1_mean_pct": round(float(np.mean(rcf1)), 2),
                "rc_f1_min_pct": round(float(min(rcf1)), 2),
                "rc_f1_max_pct": round(float(max(rcf1)), 2),
                "abstention_mean_pct": round(float(np.mean(ab)), 2),
                "false_refusal_mean_pct": round(float(np.mean(fr)), 2),
                "cost_per_task_mean_cents": round(float(np.mean(cost_c)), 2),
                "p95_latency_mean_sec": round(float(np.mean(p95)), 2),
                "total_sql_retries": int(sum(retries)),
            }
        )

        # Count how many trials each task passed
        counts = {t["task_id"]: 0 for t in tasks}
        for tr in trials_data:
            for tid, ok in tr.get("task_pass", {}).get(cfg, {}).items():
                if ok:
                    counts[tid] = counts.get(tid, 0) + 1
        per_task_pass[cfg] = counts

    return {
        "n_trials": n_trials,
        "n_tasks": len(tasks),
        "summary_by_config": summary_rows,
        "per_task_pass_counts": per_task_pass,
        "trials": trials_data,
    }


def _save(payload: Dict[str, Any]) -> None:
    MULTI_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if payload["summary_by_config"]:
        pd.DataFrame(payload["summary_by_config"]).to_csv(MULTI_CSV, index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=3, help="Total number of independent runs per config (default: 3)")
    ap.add_argument("--strong-model", default="sonnet")
    ap.add_argument("--fast-model", default="haiku")
    ap.add_argument("--max-workers", type=int, default=4)
    ap.add_argument("--fresh-all", action="store_true", help="Do not seed Trial 1 from saved project2_eval_results.json")
    ap.add_argument("--no-neural-rag", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    tasks = json.loads((PROJECT2_DIR / "eval" / "benchmark_tasks.json").read_text(encoding="utf-8"))

    # Load existing checkpoint or initialize
    if MULTI_PATH.exists() and not args.fresh_all:
        existing = json.loads(MULTI_PATH.read_text(encoding="utf-8"))
        trials_data: List[Dict[str, Any]] = existing.get("trials", [])
    else:
        trials_data = []

    # Seed Trial 1 from the committed live run (already verified under current scoring rules)
    if not trials_data and not args.fresh_all:
        saved_path = OUTPUTS / "project2_eval_results.json"
        if saved_path.exists():
            saved = json.loads(saved_path.read_text(encoding="utf-8"))
            t1_summaries = {r["config"]: r for r in saved["agent_ablation_uniform_5way"]}
            t1_pass = {
                cfg: {log["task_id"]: bool(log["task_success"]) for log in logs}
                for cfg, logs in saved["task_logs_by_config"].items()
            }
            trials_data.append(
                {
                    "trial": 1,
                    "source": "saved_run_1_rescored",
                    "summaries": t1_summaries,
                    "task_pass": t1_pass,
                }
            )
            _save(_aggregate(trials_data, tasks))
            print("[Trial 1] Seeded from verified live run in outputs/project2_eval_results.json", flush=True)

    # Ensure we have trial slots 1..args.trials
    while len(trials_data) < args.trials:
        trials_data.append(
            {
                "trial": len(trials_data) + 1,
                "source": "live_uncached",
                "summaries": {},
                "task_pass": {},
            }
        )

    need_live = any(len(tr["summaries"]) < len(CONFIG_ORDER) for tr in trials_data[: args.trials])
    if need_live:
        print(f"Initializing retriever (neural={not args.no_neural_rag})...", flush=True)
        retriever = HybridRAGRetriever(use_neural_models=not args.no_neural_rag)
        # Completely uncached clients so every trial is an independent LLM draw
        llm_strong = LLMClient(backend="claude_cli", model=args.strong_model, effort="low", use_cache=False)
        llm_fast = LLMClient(backend="claude_cli", model=args.fast_model, effort="low", use_cache=False)

        for tr in trials_data[: args.trials]:
            tnum = tr["trial"]
            for cfg in CONFIG_ORDER:
                if cfg in tr["summaries"]:
                    print(f"[Trial {tnum}/{args.trials}] {cfg:24s} already completed, skipping.", flush=True)
                    continue
                print(f"\n=== [Trial {tnum}/{args.trials}] Running {cfg} (uncached, {len(tasks)} tasks) ===", flush=True)
                res = evaluate_config_on_benchmark(
                    cfg,
                    tasks,
                    llm_strong=llm_strong,
                    llm_fast=llm_fast,
                    retriever=retriever,
                    db_path=DB_PATH,
                    max_workers=args.max_workers,
                )
                tr["summaries"][cfg] = res["summary"]
                tr["task_pass"][cfg] = {log["task_id"]: bool(log["task_success"]) for log in res["task_logs"]}
                # Checkpoint immediately after every config!
                payload = _aggregate(trials_data[: args.trials], tasks)
                _save(payload)
                s = res["summary"]
                print(
                    f"  >>> Saved [Trial {tnum}] {cfg}: {s['n_success']}/{s['n_tasks']} "
                    f"(RC_F1={s['rc_f1_pct']:.1f}%, Cost={s['cost_per_task_usd']*100:.2f}c, P95={s['p95_latency_sec']:.1f}s)",
                    flush=True,
                )

    final_payload = _aggregate(trials_data[: args.trials], tasks)
    final_payload["runtime_sec"] = round(time.perf_counter() - t0, 2)
    _save(final_payload)

    print("\n" + "=" * 86)
    print(f"MULTI-TRIAL BENCHMARK COMPLETE ({args.trials} independent runs x {len(tasks)} questions)")
    print("=" * 86)
    for r in final_payload["summary_by_config"]:
        print(
            f"  {r['config']:24s} | {r['n_success_mean']:5.2f}/{r['n_tasks']} "
            f"(runs={r['n_success_per_trial']}, range {r['n_success_min']}–{r['n_success_max']}) | "
            f"RC_F1={r['rc_f1_mean_pct']:5.1f}% | Cost={r['cost_per_task_mean_cents']:.2f}c | P95={r['p95_latency_mean_sec']:.1f}s"
        )
    print("=" * 86)


if __name__ == "__main__":
    main()
