"""Score the saved reports again with the current rules. No LLM calls, about 10 seconds.

    python -m project2_analytics_copilot.eval.rescore_saved_reports

Reads   outputs/project2_eval_results.json   reports, SQL, latency and cost of the last run
        outputs/run_evidence.json            what each report was written from
Updates the scores in project2_eval_results.json, ablation_8metrics_summary.csv and
headline_east_china_case.json, the corrupted-report check of the number checker, and figures 02 and 03.

The evidence is read from file instead of being recomputed because some reports quote z-scores of the
attribution engine as it was when they were written. Texts, latencies and costs are left untouched, so this
shows what the scoring rules change. It does not show how the agent would behave after code changes.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List

import duckdb
import pandas as pd

from project2_analytics_copilot.eval.run_eval import plot_ablation, plot_verifier_and_retrieval
from project2_analytics_copilot.src.blind_eval import run_corrupted_report_check
from project2_analytics_copilot.src.evaluator import score_answer, summarize_config
from project2_analytics_copilot.src.verifier import evaluate_faithfulness, evidence_pool
from project2_analytics_copilot.src.warehouse_builder import DB_PATH, PROJECT2_DIR

OUTPUTS = PROJECT2_DIR / "outputs"


def rescore(results: Dict[str, Any], evidence: Dict[str, Any], tasks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Update results in place and return it."""
    by_id = {t["task_id"]: t for t in tasks}
    con = duckdb.connect(str(DB_PATH), read_only=True, config={"enable_external_access": "false"})
    try:
        gold = {t["task_id"]: con.execute(t["gold_sql"]).fetchdf() for t in tasks if t.get("gold_sql")}
    finally:
        con.close()

    reports = []
    for config, logs in results["task_logs_by_config"].items():
        for log in logs:
            if log["task_type"] in ("security_guard", "unanswerable"):
                continue  # refused or abstained; these rules did not change
            saved = evidence[config].get(log["task_id"], {"sql_rows": [], "attribution": {}, "retrieved_doc_ids": []})
            pool = evidence_pool(log, saved)
            if saved["sql_rows"]:
                reports.append((log["report"], pool))
            log.update(
                score_answer(
                    by_id[log["task_id"]],
                    gold[log["task_id"]],
                    log["sql_executed"] or "",
                    saved["sql_rows"],
                    log["report"],
                    log["predicted_root_causes"],
                    evaluate_faithfulness(log["report"], pool),
                )
            )
    results["agent_ablation_uniform_5way"] = [summarize_config(c, logs) for c, logs in results["task_logs_by_config"].items()]
    results["verifier_adversarial_audit"]["corrupted_real_reports"] = run_corrupted_report_check(reports)
    return results


def main() -> None:
    path = OUTPUTS / "project2_eval_results.json"
    results = json.loads(path.read_text(encoding="utf-8"))
    evidence = json.loads((OUTPUTS / "run_evidence.json").read_text(encoding="utf-8"))
    tasks = json.loads((PROJECT2_DIR / "eval" / "benchmark_tasks.json").read_text(encoding="utf-8"))
    before = {r["config"]: r["n_success"] for r in results["agent_ablation_uniform_5way"]}

    rescore(results, evidence, tasks)
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    ab_df = pd.DataFrame(results["agent_ablation_uniform_5way"])
    ab_df.to_csv(OUTPUTS / "ablation_8metrics_summary.csv", index=False)

    case_path = OUTPUTS / "headline_east_china_case.json"
    case = json.loads(case_path.read_text(encoding="utf-8"))
    case["agent_trace"] = next(
        r for r in results["task_logs_by_config"]["D_full_gated_agent"] if r["task_id"] == "ATTR_01_EAST_CHINA_GMV"
    )
    case_path.write_text(json.dumps(case, ensure_ascii=False, indent=2), encoding="utf-8")

    plot_verifier_and_retrieval(results["verifier_adversarial_audit"], pd.DataFrame(results["retrieval_ablation"]), OUTPUTS / "figures")
    plot_ablation(ab_df, OUTPUTS / "figures")

    for config, logs in results["task_logs_by_config"].items():
        wrong = [r["task_id"] for r in logs if not r["task_success"]]
        n = len(logs) - len(wrong)
        print(f"{config:26s} {before[config]}/{len(logs)} -> {n}/{len(logs)}  {', '.join(wrong) or 'all correct'}")


if __name__ == "__main__":
    main()
