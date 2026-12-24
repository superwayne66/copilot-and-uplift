"""Run the full Project 2 evaluation:
  1. Build the simulated 6-table e-commerce warehouse.
  2. Blind test of the attribution gate: 240 injected drops, 40 clean region-weeks, with and without the gate;
     then the engine itself on all five metrics.
  3. Test the number checker on invented, reversed and misattributed figures.
  4. Retrieval ablation on the 42-document knowledge base.
  5. Five agent configurations (A-E) on 26 questions, all scored by the same rules. Needs the Claude CLI.
  6. Save results, the evidence behind each report, and 4 charts.

To score the saved reports again without an LLM: python -m project2_analytics_copilot.eval.rescore_saved_reports
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from project2_analytics_copilot.src.attribution_engine import run_period_attribution
from project2_analytics_copilot.src.blind_eval import (
    run_blind_240_anomaly_and_40_null_eval,
    run_corrupted_report_check,
    run_engine_check_by_metric,
    run_verifier_adversarial_audit,
)
from project2_analytics_copilot.src.evaluator import (
    evaluate_config_on_benchmark,
    run_retrieval_ablation,
    write_run_evidence,
)
from project2_analytics_copilot.src.llm_client import LLMClient
from project2_analytics_copilot.src.retriever import HybridRAGRetriever
from project2_analytics_copilot.src.verifier import evidence_pool
from project2_analytics_copilot.src.warehouse_builder import (
    DB_PATH,
    PROJECT2_DIR,
    build_ecommerce_warehouse,
)

plt.rcParams["figure.dpi"] = 180
plt.rcParams["savefig.dpi"] = 200
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang SC", "Noto Sans CJK SC", "Liberation Sans", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def plot_project2_charts_v2(
    blind_res: dict,
    ver_audit: dict,
    ret_df: pd.DataFrame,
    ab_df: pd.DataFrame,
    ec_attr: dict,
    simp_attr: dict,
    figures_dir: Path,
) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    for old_f in figures_dir.glob("*.png"):
        old_f.unlink()
    plot_gate(blind_res, figures_dir)
    plot_verifier_and_retrieval(ver_audit, ret_df, figures_dir)
    plot_ablation(ab_df, figures_dir)
    plot_cases(ec_attr, simp_attr, figures_dir)


def plot_gate(blind_res: dict, figures_dir: Path) -> None:
    """Figure 1. 240 injected drops and 40 clean region-weeks, with and without the significance gate."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.0))
    comp = blind_res["comparison"]
    u, g = comp["Ungated_Baseline"], comp["Statistically_Gated_FDR"]

    m_lbls = ["Root-Cause\nPrecision", "Recall\n(>8% Shock)", "Overall\nF1 Score", "Null-Week\nFalse Positive Rate"]
    u_vals = [u["overall_precision_pct"], u["recall_by_shock_size"][">8%"]["recall_pct"], u["overall_f1_pct"], u["null_week_fpr_pct"]]
    g_vals = [g["overall_precision_pct"], g["recall_by_shock_size"][">8%"]["recall_pct"], g["overall_f1_pct"], g["null_week_fpr_pct"]]
    x = np.arange(len(m_lbls)); w = 0.34
    b1 = axes[0].bar(x - w / 2, u_vals, width=w, color="#94A3B8", label="Ungated Top-1 Engine")
    b2 = axes[0].bar(x + w / 2, g_vals, width=w, color="#0D9488", label="Statistically Gated (LOO Z≥3 + BH-FDR)")
    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
    axes[0].set_xticks(x); axes[0].set_xticklabels(m_lbls); axes[0].set_ylim(0, 118)
    axes[0].set_ylabel("Percentage (%)")
    axes[0].set_title(
        f"Blind Audit (240 Random Anomalies + 40 Null Weeks)\n"
        f"Precision {u['overall_precision_pct']:.0f}%→{g['overall_precision_pct']:.0f}% | Null FPR {u['null_week_false_positives']}→{g['null_week_false_positives']}",
        fontsize=10.2, fontweight="bold",
    )
    axes[0].legend(frameon=True, facecolor="white", fontsize=8.4)
    axes[0].grid(axis="y", alpha=0.22)

    bins = ["<3%", "3%-8%", ">8%"]
    u_rec = [u["recall_by_shock_size"][b]["recall_pct"] for b in bins]
    g_rec = [g["recall_by_shock_size"][b]["recall_pct"] for b in bins]
    g_prec = [g["recall_by_shock_size"][b]["precision_pct"] for b in bins]
    xb = np.arange(len(bins))
    axes[1].plot(xb, u_rec, marker="s", linestyle="--", color="#94A3B8", lw=2.0, label="Ungated Recall (%)")
    axes[1].plot(xb, g_rec, marker="o", color="#2563EB", lw=2.5, label="Gated Recall (%)")
    axes[1].plot(xb, g_prec, marker="^", color="#0D9488", lw=2.5, label="Gated Precision (%)")
    for i in range(len(bins)):
        y_off = 5.0 if g_rec[i] < 18 else -7.0
        axes[1].text(i, g_rec[i] + y_off, f"{g_rec[i]:.0f}%", ha="center", fontsize=8.5, color="#1D4ED8", fontweight="bold")
        axes[1].text(i, g_prec[i] + 3.0, f"{g_prec[i]:.0f}%", ha="center", fontsize=8.5, color="#0F766E", fontweight="bold")
    axes[1].set_xticks(xb); axes[1].set_xticklabels(["Small (<3% Orders)", "Medium (3%–8%)", "Major (>8% Orders)"])
    axes[1].set_ylim(0, 112); axes[1].set_ylabel("Score (%)")
    axes[1].set_title("Operating Characteristic by Shock Magnitude\n(Suppresses Micro-Noise While Preserving High Recall on Real Shocks)", fontsize=10.2, fontweight="bold")
    axes[1].legend(frameon=True, facecolor="white", fontsize=8.5)
    axes[1].grid(alpha=0.22)
    plt.tight_layout()
    fig.savefig(figures_dir / "01_blind_240_anomaly_gating_eval.png", bbox_inches="tight")
    plt.close(fig)


def _bar_labels(ax, bars, fmt: str, pad: float) -> None:
    for b in bars:
        ax.text(b.get_width() + pad, b.get_y() + b.get_height() / 2, fmt.format(b.get_width()), va="center", fontsize=8.5, color="#334155")


def plot_verifier_and_retrieval(ver_audit: dict, ret_df: pd.DataFrame, figures_dir: Path) -> None:
    """Figure 2. What the number checker lets through, and the retrieval ablation."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2), gridspec_kw={"width_ratios": [1.15, 1]})

    def share(frac: str) -> float:
        a, b = map(int, frac.split("/"))
        return 100.0 * a / b

    rand, said, real = ver_audit["random_pct_accepted_pct"], ver_audit["statements_accepted"], ver_audit.get("corrupted_real_reports")
    rows = [
        ("Random %, two decimals", *(rand[k]["two_decimals"] for k in ("flat_bag", "current"))),
        ("Random %, one decimal", *(rand[k]["one_decimal"] for k in ("flat_bag", "current"))),
        ("Random %, whole number", *(rand[k]["integer"] for k in ("flat_bag", "current"))),
        ("True figure, direction reversed", *(share(said[k]["reversed_direction"]) for k in ("flat_bag", "current"))),
        ("True figure, attributed to another metric", *(share(said[k]["other_metric"]) for k in ("flat_bag", "current"))),
    ]
    if real:
        rows += [
            ("Saved report, one figure changed", *(100.0 - share(real["noticed"][k]["changed_figure"]) for k in ("flat_bag", "current"))),
            ("Saved report, one direction reversed", *(100.0 - share(real["noticed"][k]["reversed_direction"]) for k in ("flat_bag", "current"))),
        ]
    y = np.arange(len(rows))[::-1]
    h = 0.34
    ax = axes[0]
    b_old = ax.barh(y + h / 2 + 0.02, [r[1] for r in rows], height=h, color="#94A3B8", label="First version: any number in the evidence within 2.5%")
    b_new = ax.barh(y - h / 2 - 0.02, [r[2] for r in rows], height=h, color="#0F766E", label="Now: unit, written precision, direction and metric")
    _bar_labels(ax, b_old, "{:.0f}%", 1.0)
    _bar_labels(ax, b_new, "{:.0f}%", 1.0)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=9)
    ax.set_xlim(0, 112)
    ax.set_xlabel("Wrong numbers let through (%), lower is better")
    ax.set_title("What the number checker lets through", fontsize=10.8, fontweight="bold", loc="left", pad=40)
    ax.legend(frameon=False, fontsize=8.6, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1, borderaxespad=0.2)
    ax.grid(axis="x", alpha=0.22)
    ax.set_axisbelow(True)

    xr = np.arange(len(ret_df)); wr = 0.34
    names = {
        "BM25_Sparse_Only": "Keywords (BM25)",
        "Dense_FAISS_BGE": "Embeddings (BGE)",
        "Hybrid_RRF_NoRerank": "Both, fused",
        "Hybrid_RRF_Plus_BGE_Rerank": "Both, fused,\nthen reranked",
    }
    br1 = axes[1].bar(xr - wr / 2 - 0.02, ret_df["recall_at_5_pct"], width=wr, color="#2563EB", label="Share of the relevant documents in the top 5 (Recall@5, %)")
    br2 = axes[1].bar(xr + wr / 2 + 0.02, ret_df["mrr_at_5"] * 100.0, width=wr, color="#D97706", label="How high the first relevant document ranks (MRR@5 × 100)")
    for bars in [br1, br2]:
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", fontsize=8.3)
    axes[1].set_xticks(xr); axes[1].set_xticklabels([names.get(c, c) for c in ret_df["retriever_config"]], fontsize=9)
    axes[1].set_ylim(0, 100)
    axes[1].set_title(f"Finding the right documents ({int(ret_df['n_queries'].iloc[0])} questions, 42 documents)", fontsize=10.8, fontweight="bold", loc="left", pad=40)
    axes[1].legend(frameon=False, fontsize=8.6, loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.2)
    axes[1].grid(axis="y", alpha=0.22)
    axes[1].set_axisbelow(True)
    plt.tight_layout()
    fig.savefig(figures_dir / "02_verifier_adversarial_and_retrieval.png", bbox_inches="tight")
    plt.close(fig)


def plot_ablation(ab_df: pd.DataFrame, figures_dir: Path) -> None:
    """Figure 3. Five configurations on the same questions: correct answers, cost and model time."""
    names = {
        "A_baseline": "A  table schema only",
        "B_hybrid_rag": "B  + retrieval",
        "C_sql_guard_retry": "C  + SQL guard and retry",
        "D_full_gated_agent": "D  + attribution engine, number checker",
        "E_routed_parallel_agent": "E  + small model for simple steps, parallel",
    }
    n = int(ab_df["n_tasks"].iloc[0])
    y = np.arange(len(ab_df))[::-1]
    colors = ["#0F766E" if c[0] in "DE" else "#94A3B8" for c in ab_df["config"]]
    panels = [
        (ab_df["n_success"], "{:.0f}", f"Correct answers out of {n}", n * 1.12),
        (ab_df["cost_per_task_usd"] * 100, "{:.2f}", "Cost per question (US cents, estimated from tokens)", None),
        (ab_df["p95_latency_sec"], "{:.1f}", "95th percentile of model time per question (s)", None),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 3.6), sharey=True)
    for ax, (vals, fmt, label, xmax) in zip(axes, panels):
        bars = ax.barh(y, vals, height=0.5, color=colors)
        xmax = xmax or float(vals.max()) * 1.15
        _bar_labels(ax, bars, fmt, xmax * 0.012)
        ax.set_xlim(0, xmax)
        ax.set_title(label, fontsize=9.8, fontweight="bold", loc="left")
        ax.grid(axis="x", alpha=0.22)
        ax.set_axisbelow(True)
    axes[0].set_yticks(y, [names.get(c, c) for c in ab_df["config"]], fontsize=9.2)
    fig.suptitle(f"Same {n} questions, one run per configuration", x=0.01, ha="left", fontsize=10)
    plt.tight_layout()
    fig.savefig(figures_dir / "03_copilot_5way_uniform_ablation.png", bbox_inches="tight")
    plt.close(fig)


def plot_cases(ec_attr: dict, simp_attr: dict, figures_dir: Path) -> None:
    """Figure 4. The East China GMV drop, and the Simpson's paradox in week 10."""
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.0))
    lmdi = ec_attr["gmv_4factor_lmdi"]
    factors = ["UV", "User_CVR", "Order_Freq", "AOV"]
    contribs = [lmdi[f]["lmdi_contribution"] / 1e4 for f in factors]
    shares = [lmdi[f]["contribution_share_pct"] for f in factors]
    f_cols = ["#DC2626" if c < 0 else "#0D9488" for c in contribs]
    bw = axes[0].bar(factors, contribs, color=f_cols, alpha=0.88)
    axes[0].axhline(0, color="black", lw=0.9)
    axes[0].set_ylim(min(contribs) * 1.32, max(max(contribs) * 2.8, 1.8))
    for bar, val, sh in zip(bw, contribs, shares):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + (0.25 if val >= 0 else -0.95), f"¥{val:+.2f}万\n({sh:+.1f}%)", ha="center", fontsize=8.4, fontweight="bold")
    kpis = ec_attr["headline_kpis"]
    axes[0].set_ylabel("LMDI GMV Contribution (¥ 万元)")
    axes[0].set_title(
        f"East China W16 GMV ({kpis['gmv_wow_pct']:+.2f}%): Pre-Order ETA vs Post-Order Delay\n"
        f"Pre-Order PDP ETA Jumped 1.5d→5.8d (Causal); Shipping Delay Is Co-Occurring Symptom",
        fontsize=9.8, fontweight="bold",
    )

    simp = simp_attr["simpsons_paradox_check"]
    s_df = pd.DataFrame(simp["segments"])
    labels_s = ["OVERALL\n(Aggregate)"] + s_df["user_segment"].tolist()
    deltas_s = [simp["overall_cvr_delta_pp"]] + s_df["cvr_delta_pp"].tolist()
    cols_s = ["#0D9488" if d > 0 else "#DC2626" for d in deltas_s]
    bs = axes[1].bar(labels_s, deltas_s, color=cols_s, alpha=0.9)
    axes[1].axhline(0, color="black", lw=0.9)
    axes[1].set_ylim(min(deltas_s) * 1.35, max(deltas_s) * 1.45)
    for bar, val in zip(bs, deltas_s):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + (0.08 if val >= 0 else -0.20), f"{val:+.2f}pp", ha="center", fontsize=8.8, fontweight="bold")
    axes[1].set_ylabel("Week 10 vs Week 9 Session CVR Delta (pp)")
    axes[1].set_title(
        f"Mathematically Verified TRUE Simpson's Paradox (Week 10 vs Week 9)\n"
        f"Overall CVR Rises ({simp['overall_cvr_delta_pp']:+.2f}pp) While ALL 4 User Segments Drop!",
        fontsize=9.8, fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(figures_dir / "04_east_china_and_simpsons_paradox.png", bbox_inches="tight")
    plt.close(fig)


def main(strong_model: str = "sonnet", fast_model: str = "haiku", use_neural_rag: bool = True) -> None:
    t0 = time.perf_counter()
    outputs_dir = PROJECT2_DIR / "outputs"
    figures_dir = outputs_dir / "figures"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 82)
    print("PROJECT 2 (AUDITED V2): BLIND 240-ANOMALY EVAL, STRICT VERIFIER & 5-WAY ABLATION")
    print("=" * 82)

    # 1. Build causally sound warehouse (with hard Simpson's Paradox assertion!)
    print("[1/6] Building 6-table e-commerce warehouse (pdp_eta_days + verified TRUE Simpson's Paradox)...")
    wh_info = build_ecommerce_warehouse(DB_PATH)
    print(f"      East China W16 GMV: {wh_info['headline_east_china_w16_vs_w15']['wow_change_pct']:+.2f}%")
    print(f"      TRUE Simpson's Paradox Verified: {wh_info['verified_simpsons_paradox_w10_vs_w9']['overall_cvr_w9_pct']}% -> {wh_info['verified_simpsons_paradox_w10_vs_w9']['overall_cvr_w10_pct']}% (all 4 segments dropped!)")

    # 2. Blind 240-Anomaly + 40-Null Evaluation
    print("[2/6] Running Blind 240-Anomaly + 40-Null-Week Audit (Ungated vs Statistically Gated FDR)...")
    blind_res = run_blind_240_anomaly_and_40_null_eval(DB_PATH, n_anomalies=240, z_threshold=3.0)
    for eng, vals in blind_res["comparison"].items():
        print(
            f"      {eng:24s} | Precision={vals['overall_precision_pct']:5.1f}% | "
            f"Recall(>8%)={vals['recall_by_shock_size']['>8%']['recall_pct']:5.1f}% | "
            f"Overall F1={vals['overall_f1_pct']:5.1f}% | Null FP={vals['null_week_false_positives']}"
        )

    print("      The engine itself, one metric at a time (240 injections each, about 3 minutes)...")
    engine_check = run_engine_check_by_metric(DB_PATH)
    print(pd.DataFrame(engine_check).T.to_string())

    # 3. What the number checker lets through
    print("[3/6] Testing the number checker on invented, reversed and misattributed figures...")
    ver_audit = run_verifier_adversarial_audit(DB_PATH, n_random_claims=400)
    print(f"      Random percentages accepted: {ver_audit['random_pct_accepted_pct']}")
    print(f"      Statements accepted:         {ver_audit['statements_accepted']}")

    # 4. Retrieval on the 42 documents, four ways
    tasks = json.loads((PROJECT2_DIR / "eval" / "benchmark_tasks.json").read_text(encoding="utf-8"))
    print("[4/6] Initializing Hybrid RAG (BGE + BM25 + BGE-Reranker-Base) on 42 docs...")
    retriever = HybridRAGRetriever(use_neural_models=use_neural_rag)
    print(f"      Retriever backend: {retriever.backend_mode}")
    ret_ab = run_retrieval_ablation(retriever, tasks, k=5)
    ret_df = pd.DataFrame(ret_ab)
    ret_df.to_csv(outputs_dir / "retrieval_ablation.csv", index=False)
    print(ret_df.to_string(index=False))

    # 5. Run 5-Config Agent Ablation under ONE STRICT UNIFORM RULER
    print(f"[5/6] Running 5-Way Strict Uniform Ablation across {len(tasks)} tasks (Strong={strong_model}, Fast={fast_model})...")
    llm_strong = LLMClient(backend="claude_cli", model=strong_model, effort="low", use_cache=True)
    llm_fast = LLMClient(backend="claude_cli", model=fast_model, effort="low", use_cache=True)

    all_cfg_res = {}
    summary_rows = []
    for cname in ["A_baseline", "B_hybrid_rag", "C_sql_guard_retry", "D_full_gated_agent", "E_routed_parallel_agent"]:
        print(f"\n  >>> Evaluating {cname} (Strict Uniform Ruler) ...")
        res = evaluate_config_on_benchmark(
            cname, tasks, llm_strong=llm_strong, llm_fast=llm_fast, retriever=retriever, db_path=DB_PATH, max_workers=4
        )
        all_cfg_res[cname] = res
        summary_rows.append(res["summary"])

    ab_df = pd.DataFrame(summary_rows)
    ab_df.to_csv(outputs_dir / "ablation_8metrics_summary.csv", index=False)
    print("\n=== STRICT UNIFORM 5-WAY ABLATION SUMMARY ===")
    print(ab_df.to_string(index=False))

    # 6. Export Headline East China & Simpson's Paradox Diagnostics + Generate Charts
    print("\n[6/6] Saving results and drawing 4 charts...")
    ec_attr = run_period_attribution(16, 15, region="华东", metric_focus="gmv", db_path=DB_PATH, use_significance_gate=True)
    simp_attr = run_period_attribution(10, 9, region=None, metric_focus="simpson", db_path=DB_PATH, use_significance_gate=True)
    ec_log = next(r for r in all_cfg_res["D_full_gated_agent"]["task_logs"] if r["task_id"] == "ATTR_01_EAST_CHINA_GMV")
    (outputs_dir / "headline_east_china_case.json").write_text(
        json.dumps({"attribution": ec_attr, "simpsons_paradox": simp_attr, "agent_trace": ec_log}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    logs_by_config = {k: v["task_logs"] for k, v in all_cfg_res.items()}
    evidence = {k: v["evidence"] for k, v in all_cfg_res.items()}
    write_run_evidence(evidence, outputs_dir / "run_evidence.json")
    ver_audit["corrupted_real_reports"] = run_corrupted_report_check(
        [(log["report"], evidence_pool(log, evidence[c][log["task_id"]])) for c, logs in logs_by_config.items() for log in logs if log["task_id"] in evidence[c]]
    )

    plot_project2_charts_v2(blind_res, ver_audit, ret_df, ab_df, ec_attr, simp_attr, figures_dir)

    master_out = {
        "warehouse": wh_info,
        "blind_240_anomaly_40_null_eval": blind_res,
        "engine_check_by_metric": engine_check,
        "verifier_adversarial_audit": ver_audit,
        "retriever_backend": retriever.backend_mode,
        "retrieval_ablation": ret_ab,
        "agent_ablation_uniform_5way": summary_rows,
        "task_logs_by_config": logs_by_config,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    (outputs_dir / "project2_eval_results.json").write_text(
        json.dumps(master_out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nPROJECT 2 V2 COMPLETE in {master_out['runtime_seconds']:.1f}s!")


if __name__ == "__main__":
    main()
