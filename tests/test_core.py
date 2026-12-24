"""Tests for both projects: solvers and metrics, the attribution gate, the number checker, the agent flow with a
scripted model, the scoring rules, and that saved results and README files agree with the code."""
from __future__ import annotations

import json
import random
import re

import duckdb
import numpy as np
import pandas as pd
import pytest

from project1_uplift_subsidy.src import lazada_data_fusion, lazada_debias, visualizations
from project1_uplift_subsidy.src.data_loader import PROJECT_DIR
from project1_uplift_subsidy.src.evaluation import compute_qini_and_auuc, perfect_qini_area
from project1_uplift_subsidy.src.lookup_benchmark import lookup_table_policy
from project1_uplift_subsidy.src.optimizer import solve_lagrangian_dual, solve_multitier_milp
from project2_analytics_copilot.eval.rescore_saved_reports import rescore
from project2_analytics_copilot.src import agent as agent_mod
from project2_analytics_copilot.src.agent import ABLATION_CONFIGS, AnalyticsCopilotAgent, parse_intent
from project2_analytics_copilot.src.blind_eval import load_clean_weeks, try_anomaly
from project2_analytics_copilot.src.attribution_engine import (
    _aov_change_z,
    _margin_change_z,
    exact_shapley_multiplicative_decomp,
    lmdi_multiplicative_decomp,
    run_period_attribution,
)
from project2_analytics_copilot.src.evaluator import concludes_simpsons_paradox, score_answer, score_structured_root_causes
from project2_analytics_copilot.src.llm_client import LLMResponse
from project2_analytics_copilot.src.mcp_server import handle_mcp_request
from project2_analytics_copilot.src.retriever import HybridRAGRetriever
from project2_analytics_copilot.src.sql_guard import execute_readonly_sql, validate_readonly_sql
from project2_analytics_copilot.src.verifier import annotate, verify_numerical_accuracy
from project2_analytics_copilot.src.warehouse_builder import DB_PATH, PROJECT2_DIR


def test_lmdi_and_shapley_exact_additivity():
    base = {"UV": 4000.0, "User_CVR": 0.145, "Order_Freq": 1.08, "AOV": 620.0}
    curr = {"UV": 4050.0, "User_CVR": 0.122, "Order_Freq": 1.05, "AOV": 595.0}
    delta_true = np.prod(list(curr.values())) - np.prod(list(base.values()))

    lmdi = lmdi_multiplicative_decomp(base, curr)
    assert abs(sum(v["lmdi_contribution"] for v in lmdi.values()) - delta_true) < 0.05

    shapley = exact_shapley_multiplicative_decomp(base, curr)
    assert abs(sum(shapley.values()) - delta_true) < 0.05


def test_milp_and_lagrangian_dual_match_and_respect_constraints():
    rng = np.random.default_rng(7)
    n = 400
    inc_gmv = np.column_stack([np.zeros(n), rng.uniform(-10, 40, n), rng.uniform(-15, 70, n), rng.uniform(-25, 110, n)])
    cost = np.column_stack([np.zeros(n), rng.uniform(1.0, 3.0, n), rng.uniform(2.5, 6.0, n), rng.uniform(5.0, 12.0, n)])
    budget, gm = 600.0, 0.32

    arms_milp, info_m = solve_multitier_milp(inc_gmv, cost, budget=budget, gross_margin=gm, exact_integer=True)
    arms_dual, info_d = solve_lagrangian_dual(inc_gmv, cost, budget=budget, gross_margin=gm)

    net_profit = gm * inc_gmv - cost
    assert float(cost[np.arange(n), arms_milp].sum()) <= budget + 1e-6
    assert float(cost[np.arange(n), arms_dual].sum()) <= budget + 1e-6
    for i, a in enumerate(arms_dual):
        if a > 0:
            assert net_profit[i, a] > 0.0

    # Lagrangian dual must be within 1% of exact MILP optimum
    gap = abs(info_m["expected_inc_profit"] - info_d["expected_inc_profit"]) / max(info_m["expected_inc_profit"], 1.0)
    assert gap < 0.01


def test_qini_beats_random_on_synthetic_rct():
    rng = np.random.default_rng(123)
    n = 4000
    x = rng.normal(0, 1, n)
    t = rng.integers(0, 2, n)
    true_tau = 0.15 * (x > 0).astype(float) - 0.02 * (x <= 0).astype(float)
    y = (rng.random(n) < np.clip(0.10 + t * true_tau, 0.01, 0.95)).astype(float)
    assert compute_qini_and_auuc(y, t, true_tau)["qini_area_over_random"] > 20.0
    assert compute_qini_and_auuc(y, t, -true_tau)["qini_area_over_random"] < -20.0


def test_sql_ast_guard_blocks_mutations_and_allows_select():
    allowed = {"fact_orders", "fact_order_items", "dim_users"}
    for bad_sql in [
        "DELETE FROM fact_orders WHERE order_status = 'cancelled'",
        "DROP TABLE fact_orders",
        "UPDATE fact_orders SET net_gmv = 0",
        "SELECT * FROM fact_orders; DROP TABLE dim_users;",
        "SELECT * FROM non_existent_table",
    ]:
        assert not validate_readonly_sql(bad_sql, allowed_tables=allowed).is_valid

    good_sql = "WITH ec AS (SELECT order_id FROM fact_orders WHERE region='华东') SELECT COUNT(*) FROM ec"
    res_ok = validate_readonly_sql(good_sql, allowed_tables=allowed)
    assert res_ok.is_valid and not res_ok.blocked_security


def _east_china_w16():
    if not DB_PATH.exists():
        pytest.skip("Warehouse DB not built yet")
    return run_period_attribution(16, 15, region="华东", metric_focus="gmv", db_path=DB_PATH)


def _accepts(sentence, attribution, **pool):
    return verify_numerical_accuracy(sentence, {"sql_rows": [], "attribution": attribution, **pool})["numerical_accuracy"] == 1.0


def test_select_cannot_read_files(tmp_path):
    secret = tmp_path / "secret.csv"
    secret.write_text("token\nabc\n", encoding="utf-8")
    for source in (f"read_csv_auto('{secret}')", f"read_text('{secret}')", f"glob('{tmp_path}/*')"):
        res = execute_readonly_sql(f"SELECT * FROM {source}")
        assert not res.success and "disabled by configuration" in res.error, source
    assert execute_readonly_sql("SELECT COUNT(*) AS n FROM fact_orders").df["n"][0] == 49184


def test_verifier_rejects_random_percentages_and_accepts_grounded():
    attr = _east_china_w16()
    rng = random.Random(42)
    fake = "；".join(f"{rng.uniform(0, 100):.2f}%" for _ in range(400))
    far = verify_numerical_accuracy(fake, {"sql_rows": [], "attribution": attr})["numerical_accuracy"]
    assert far < 0.05, f"{far:.1%} of random percentages accepted"

    k = attr["headline_kpis"]
    assert _accepts(f"上周华东有效GMV为 ¥{k['gmv_curr']} 元，环比 {k['gmv_wow_pct']}%。", attr)
    assert _accepts(f"华东GMV由{k['gmv_base'] / 1e4:.2f}万元降至{k['gmv_curr'] / 1e4:.2f}万元，下降{abs(k['gmv_wow_pct']):.1f}%。", attr)


def test_verifier_checks_direction_metric_and_precision():
    attr = _east_china_w16()
    k = attr["headline_kpis"]
    drop = abs(k["gmv_wow_pct"])
    assert _accepts(f"GMV环比下降{drop}%。", attr)
    assert not _accepts(f"GMV环比上升{drop}%。", attr)  # right number, wrong direction
    assert not _accepts(f"毛利率为{drop}%。", attr)  # right number, another metric's
    assert not _accepts(f"GMV环比下降{drop + 0.3:.2f}%。", attr)  # close is not equal at two decimals

    res = verify_numerical_accuracy(f"GMV环比上升{drop}%。", {"sql_rows": [], "attribution": attr})
    assert "方向" in res["unverified_details"][0]


def test_verifier_accepts_differences_thresholds_and_ranges_a_reader_can_check():
    rows = [{"week_num": 15, "refund_rate_pct": 3.41}, {"week_num": 16, "refund_rate_pct": 7.07}]
    assert _accepts("退款率由3.41%升至7.07%，上升3.66个百分点。", None, sql_rows=rows)
    assert not _accepts("退款率由3.41%升至7.07%，下降3.96个百分点。", None, sql_rows=rows)
    assert _accepts("延迟超过72小时的订单占3.41%。", None, sql_rows=rows, sql="SELECT 1 WHERE shipping_delay_hours > 72")
    assert _accepts("已超过30%的红牌阈值。", None, sql_rows=rows, context="退款率高于30%触发红牌")
    assert not _accepts("已超过35%的红牌阈值。", None, sql_rows=rows, context="退款率高于30%触发红牌")


class _ScriptedLLM:
    """Returns prepared answers in order; stands in for the Claude CLI."""

    def __init__(self, *answers):
        self.answers, self.prompts = list(answers), []

    def complete(self, system_prompt, user_prompt, tag="default"):
        self.prompts.append(user_prompt)
        return LLMResponse(self.answers.pop(0), "stub", 10, 10, 0.1, 0.0)


def test_verifier_accepts_a_repeated_percentage_without_its_sign_and_ignores_names():
    late = {"sql_rows": [{"late_delivery_rate_pct": 8.11}]}
    assert not verify_numerical_accuracy("延迟率为 8.11%。查询返回 late_delivery_rate_pct = 8.11。", late)["unverified_details"]
    assert verify_numerical_accuracy("延迟率为 8.31%。查询返回 late_delivery_rate_pct = 8.31。", late)["verified_claims"] == 0
    price = {"sql_rows": [{"sku_name": "智能家电_SKU_19", "unit_price": 1416.08}]}
    assert verify_numerical_accuracy("智能家电_SKU_19 单价居首。", price)["total_claims"] == 0  # not "19 orders"


def test_annotate_points_at_each_number_and_its_evidence():
    text = "**结论：** 第16周 GMV 下降（-22.0%），毛利率 `margin_pct` 为 31.4%。"
    marks = annotate(text, {"attribution": {"headline_kpis": {"gmv_wow_pct": -22.0, "margin_curr_pct": 29.8}}})
    assert [(m["text"], m["ok"]) for m in marks] == [("-22.0%", True), ("31.4%", False)]
    assert all(text[m["start"]: m["end"]] == m["text"] for m in marks)
    assert marks[0]["evidence_source"] == "headline_kpis/gmv_wow_pct"


def test_agent_repairs_a_report_with_the_wrong_direction():
    attr = _east_china_w16()
    drop = abs(attr["headline_kpis"]["gmv_wow_pct"])
    sql = (
        "```sql\nSELECT week_num, SUM(net_gmv) AS gmv FROM fact_orders WHERE region = '华东' AND week_num IN (15, 16) "
        "AND order_status IN ('completed','paid') GROUP BY week_num\n```"
    )
    llm = _ScriptedLLM(sql, f"华东GMV环比上升{drop}%，主因是智能家电。", f"华东GMV环比下降{drop}%，主因是智能家电。")
    agent = AnalyticsCopilotAgent(
        ABLATION_CONFIGS["D_full_gated_agent"], llm_strong=llm, retriever=HybridRAGRetriever(use_neural_models=False)
    )
    state = agent.run("为什么上周华东地区的 GMV 下降了？")
    assert state["report_repaired"] and "下降" in state["report"]
    assert state["verification"]["numerical_accuracy"] == 1.0
    assert "涨跌方向与证据相反" in llm.prompts[-1]  # the repair prompt says what was wrong


def test_true_simpsons_paradox_in_warehouse():
    if not DB_PATH.exists():
        pytest.skip("Warehouse DB not built yet")
    res = run_period_attribution(10, 9, region=None, metric_focus="simpson", db_path=DB_PATH, use_significance_gate=True)
    simp = res["simpsons_paradox_check"]
    assert simp["is_true_simpsons_paradox"] is True
    assert simp["overall_cvr_delta_pp"] > 0
    assert all(s["cvr_delta_pp"] < 0 for s in simp["segments"])


def test_aov_and_margin_z_stay_quiet_on_pure_noise_and_react_to_real_shifts():
    """Order values are heavy-tailed, so the standard error has to come from the data, not a fixed CV."""
    rng = np.random.default_rng(0)
    n_sim, n_orders = 2000, 80

    def week(aov_factor=1.0, margin_shift=0.0):
        gmv = rng.lognormal(5.5, 0.9, n_orders) * aov_factor
        profit = gmv * (rng.choice([0.15, 0.30, 0.50], n_orders) - margin_shift)
        return gmv, profit

    def aov_z(a, b):
        return _aov_change_z(a.sum(), len(a), a.var(ddof=1), b.sum(), len(b), b.var(ddof=1))

    def margin_z(a, b):
        w = [dict(n=len(g), gmv=g.sum(), gp=p.sum(), gmv_sq=(g**2).sum(), gp_sq=(p**2).sum(), gp_gmv=(p * g).sum()) for g, p in (a, b)]
        return _margin_change_z(*w)

    null = [(week(), week()) for _ in range(n_sim)]
    assert np.mean([abs(aov_z(a[0], b[0])) >= 3 for a, b in null]) < 0.01
    assert np.mean([abs(margin_z(a, b)) >= 3 for a, b in null]) < 0.01

    shifted = [(week(), week(aov_factor=0.45, margin_shift=0.15)) for _ in range(200)]
    assert np.mean([aov_z(a[0], b[0]) <= -3 for a, b in shifted]) > 0.8
    assert np.mean([margin_z(a, b) <= -3 for a, b in shifted]) > 0.8


@pytest.mark.parametrize("metric,max_flagged", [("aov", 3), ("margin", 5)])
def test_clean_weeks_are_rarely_flagged(metric, max_flagged):
    """Nothing is injected in weeks 1-9; with the old fixed standard errors 16 (AOV) and 10 (margin) of 40 fired."""
    if not DB_PATH.exists():
        pytest.skip("Warehouse DB not built yet")
    flagged = sum(
        bool(run_period_attribution(w + 1, w, region=r, metric_focus=metric)["verified_root_causes"])
        for w in range(1, 9)
        for r in ("华东", "华南", "华北", "西南", "华中")
    )
    assert flagged <= max_flagged


def test_a_planted_anomaly_is_found_and_an_untouched_week_is_quiet():
    clean, cause = load_clean_weeks(), {"category": "智能家电"}
    quiet = try_anomaly(clean, "gmv", "华东", 5, cause, 0.0)
    assert quiet["gated"] == [] and len(quiet["ungated"]) >= 4 and quiet["share_of_orders"] == 0.0
    for metric, strength in (("gmv", 0.6), ("aov", 0.4), ("margin", 0.2), ("refund_rate", 0.3), ("cvr", 0.6)):
        assert try_anomaly(clean, metric, "华东", 5, cause, strength)["gated"] == [("category", "智能家电")], metric


def test_cvr_cause_in_one_segment_does_not_drag_in_devices():
    """Half of one segment's conversions are removed; every device then dips a little, but none is the cause."""
    if not DB_PATH.exists():
        pytest.skip("Warehouse DB not built yet")
    con = duckdb.connect()
    con.execute(f"ATTACH '{DB_PATH}' AS wh (READ_ONLY)")
    con.execute("CREATE TABLE fact_orders AS SELECT * FROM wh.fact_orders WHERE week_num IN (2, 3)")
    con.execute("CREATE TABLE fact_order_items AS SELECT i.* FROM wh.fact_order_items i JOIN fact_orders o USING (order_id)")
    con.execute(
        """
        CREATE TABLE fact_sessions AS
        SELECT * REPLACE (CASE WHEN week_num = 3 AND user_segment = '高价值老客' AND hash(session_id) % 2 = 0
                               THEN 0 ELSE is_converted END AS is_converted)
        FROM wh.fact_sessions WHERE week_num IN (2, 3)
        """
    )
    causes = run_period_attribution(3, 2, metric_focus="cvr", con=con)["verified_root_causes"]
    con.close()
    assert ("user_segment", "高价值老客") in {(c["dimension"], c["value"]) for c in causes}
    assert not [c for c in causes if c["dimension"] == "device"]


@pytest.mark.parametrize(
    "report,verdict",
    [
        ("CVR 上涨不是真实转化提升，而是典型的辛普森悖论（结构效应）。", True),
        ("存在辛普森式结构效应：四个分层全部下降。", True),
        ("不存在辛普森悖论，所有分层的转化率都在上涨。", False),  # names the term and "所有", still the wrong answer
        ("经检验，辛普森悖论不成立，各分层同步上升。", False),
        ("请检查是否存在辛普森悖论。证据不足，无法判断是否存在辛普森悖论。", None),
        ("大盘上涨是真实的转化提升。", None),
    ],
)
def test_simpson_question_is_scored_on_the_conclusion(report, verdict):
    assert concludes_simpsons_paradox(report) is verdict
    score = score_structured_root_causes([], report, [["mechanism", "simpsons_paradox"]], [])["f1"]
    assert score == (1.0 if verdict else 0.0)


def test_attribution_scoring_ignores_query_shape_but_not_metric_definition():
    task = {
        "task_type": "anomaly_attribution",
        "gold_sql": "SELECT week_num, SUM(net_gmv) FROM fact_orders WHERE order_status IN ('completed','paid') GROUP BY 1",
        "ground_truth_causes_structured": [["category", "智能家电"]],
        "prompt_excluded_values": ["华东"],
    }
    rows = [{"category": "智能家电", "gmv_w15": 10.0, "gmv_w16": 5.0}]
    causes = [{"dimension": "category", "value": "智能家电"}, {"dimension": "region", "value": "华东"}]
    good = {"numerical_accuracy": 1.0, "faithfulness_score": 1.0}

    by_category = "SELECT category, SUM(net_gmv) FROM fact_orders WHERE order_status = 'paid' GROUP BY 1"
    assert score_answer(task, None, by_category, rows, "", causes, good)["task_success"]
    counts_refunds = "SELECT category, SUM(net_gmv) FROM fact_orders GROUP BY 1"
    assert not score_answer(task, None, counts_refunds, rows, "", causes, good)["task_success"]
    assert not score_answer(task, None, by_category, rows, "", causes, {"numerical_accuracy": 0.5})["task_success"]


def test_saved_scores_match_the_current_rules():
    """The committed table is what the committed reports get under the committed rules."""
    out = PROJECT2_DIR / "outputs"
    saved = json.loads((out / "project2_eval_results.json").read_text(encoding="utf-8"))
    evidence = json.loads((out / "run_evidence.json").read_text(encoding="utf-8"))
    tasks = json.loads((PROJECT2_DIR / "eval" / "benchmark_tasks.json").read_text(encoding="utf-8"))
    again = rescore(json.loads(json.dumps(saved)), evidence, tasks)
    assert again["agent_ablation_uniform_5way"] == saved["agent_ablation_uniform_5way"]
    assert again["verifier_adversarial_audit"] == saved["verifier_adversarial_audit"]


def test_charts_are_drawn_only_for_the_data_at_hand(tmp_path, monkeypatch):
    """Without the raw Criteo file the pipeline passes the saved section, which has no Qini curves."""
    keep = tmp_path / "08_lazada.png"
    keep.write_bytes(b"x")
    drawn = []
    for name in [n for n in dir(visualizations) if n.startswith("plot_")]:
        monkeypatch.setattr(visualizations, name, lambda *a, _name=name: drawn.append(_name))
    saved = json.loads((PROJECT_DIR / "outputs" / "project1_results.json").read_text(encoding="utf-8"))
    criteo = saved["act2_criteo_13_98m_scale"]

    visualizations.generate_all_charts_v2({}, None, {}, criteo, {}, {}, figures_dir=tmp_path)
    assert "plot_criteo_ranking" not in drawn and "plot_criteo_policy_and_scaling" in drawn
    drawn.clear()
    visualizations.generate_all_charts_v2({}, None, {}, None, {}, {}, figures_dir=tmp_path)
    assert drawn and not [n for n in drawn if "criteo" in n]
    assert keep.exists()  # figures of skipped acts are left alone


def test_dual_solver_reports_whether_the_budget_binds():
    rng = np.random.default_rng(3)
    n = 5000
    gmv = np.column_stack([np.zeros(n), rng.uniform(0, 60, n), rng.uniform(0, 90, n)])
    cost = np.column_stack([np.zeros(n), np.full(n, 2.0), np.full(n, 5.0)])
    _, free = solve_lagrangian_dual(gmv, cost, budget=np.inf, gross_margin=0.3)
    assert free["status"].endswith("unconstrained")
    arms, half = solve_lagrangian_dual(gmv, cost, budget=0.5 * free["expected_cost_used"], gross_margin=0.3)
    assert half["status"] == "optimal_lagrangian_dual"
    assert 99.0 < half["budget_utilization_pct"] <= 100.0
    assert cost[np.arange(n), arms].sum() <= 0.5 * free["expected_cost_used"] + 1e-6


def test_lookup_table_policy_learns_from_training_averages_only():
    """Segment "yes" spends 40 more with a 10 RMB coupon, segment "no" does not react."""
    rng = np.random.default_rng(0)

    def users(n):
        seg, arm = rng.choice(["yes", "no"], n), rng.integers(0, 4, n)
        gmv = 100.0 + np.where((seg == "yes") & (arm == 2), 40.0, 0.0) + rng.normal(0, 5, n)
        return pd.DataFrame({"seg": seg, "coupon_arm": arm, "gmv": gmv, "conversion": 0.5})

    train, test = users(4000), users(1000)
    arms = lookup_table_policy(train, test.drop(columns=["gmv", "conversion", "coupon_arm"]), ["seg"], budget=1e9, gross_margin=0.3)
    assert set(arms[test["seg"] == "yes"]) == {2} and set(arms[test["seg"] == "no"]) == {0}

    # 10 RMB redeemed half the time plus 0.3 to send = 5.3 per user; a budget for 100 of them reaches 100
    arms = lookup_table_policy(train, test, ["seg"], budget=530.0, gross_margin=0.3)
    assert abs(int((arms > 0).sum()) - 100) <= 1


def test_normalized_qini_is_one_for_the_perfect_ranking():
    rng = np.random.default_rng(0)
    n = 20_000
    t = rng.integers(0, 2, n)
    s = rng.normal(size=n)
    y = (rng.random(n) < 0.05 + 0.04 * t * (s > 0)).astype(int)
    area = perfect_qini_area(y, t)
    ideal = compute_qini_and_auuc(y, t, y * t - y * (1 - t))["qini_area_over_random"] / area
    assert 0.97 < ideal <= 1.0  # slightly below 1: the curve counts no gain before the first control user
    assert 0.0 < compute_qini_and_auuc(y, t, s)["qini_area_over_random"] / area < 0.5


def _saved(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_lazada_figure_and_corrected_p_values_come_from_the_saved_results(tmp_path):
    lz = _saved(PROJECT_DIR / "outputs" / "lazada_debiasing_results.json")
    plain = pd.DataFrame(lz["coverage_frontier_drope"]).drop(columns=["p_vs_naive_holm", "p_vs_biased_t_holm", "p_vs_random_holm"])
    assert lazada_debias._with_holm(plain).to_dict(orient="records") == lz["coverage_frontier_drope"]
    lazada_debias.plot_lazada_results(lz, tmp_path)
    assert (tmp_path / "08_lazada_observational_debiasing_rct.png").exists()


def test_holdout_correction_matches_the_average_and_keeps_the_order():
    rng = np.random.default_rng(0)
    raw_hold, raw_rest = rng.normal(0.01, 0.02, 4000), rng.normal(0.01, 0.02, 1000)
    pred, slope = lazada_data_fusion.correct_with_holdout(raw_hold, raw_rest, 0.002 + 0.25 * raw_hold)
    assert slope == pytest.approx(0.25) and np.allclose(pred["scaled"], 0.002 + 0.25 * raw_rest)
    assert np.unique(pred["one_number"]).size == 1
    # a holdout that sees the opposite relation gives everyone the same number instead of reversing the ranking
    pred, slope = lazada_data_fusion.correct_with_holdout(raw_hold, raw_rest, 0.002 - 0.25 * raw_hold)
    assert slope < 0 and np.ptp(pred["scaled"]) == 0


def test_holdout_results_and_figure(tmp_path):
    res = _saved(PROJECT_DIR / "outputs" / "lazada_data_fusion_results.json")
    size = {r["holdout_share_pct"]: r["tenths_error_pp"] for r in res["by_size"]}
    # at 5% most of the gain needs no model
    raw, one, scaled = (size[5.0][m]["mean"] for m in ("raw", "one_number", "scaled"))
    assert (raw - one) > 0.9 * (raw - scaled)
    lazada_data_fusion.plot_data_fusion_results(res, tmp_path)
    assert (tmp_path / "09_lazada_rct_data_fusion.png").exists()


def test_parse_intent_uses_live_warehouse_metadata_without_keyword_regex():
    assert not hasattr(agent_mod, "OUT_OF_SCOPE_RE"), "Hardcoded out-of-scope keyword regex must not exist"
    if not DB_PATH.exists():
        pytest.skip("Warehouse DB not built yet")
    # Dynamic latest week & region from DuckDB (no hardcoded week_curr=16)
    res = parse_intent("为什么上周华东地区的GMV下降了？", db_path=DB_PATH)
    assert res["intent"] == "anomaly_attribution"
    assert res["attr_params"]["week_curr"] == 16 and res["attr_params"]["region"] == "华东"
    # Unseen out-of-scope query must NOT be short-circuited by regex at parse_intent
    oos = parse_intent("请统计上周小红书渠道的广告花费和站外ROI", db_path=DB_PATH)
    assert oos["intent"] != "out_of_scope"


def test_mcp_server_jsonrpc_tools_and_ddl_block():
    init = handle_mcp_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init["result"]["serverInfo"]["name"] == "datamind-analytics-copilot"
    tools = handle_mcp_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    names = {t["name"] for t in tools["result"]["tools"]}
    assert handle_mcp_request({"jsonrpc": "2.0", "id": 3, "method": "ping"})["result"] == {}
    assert handle_mcp_request({"jsonrpc": "2.0", "method": "notifications/cancelled"}) is None
    assert {"inspect_schema", "query_readonly_sql", "run_gated_attribution", "verify_report_numbers"} <= names

    if DB_PATH.exists():
        sch = handle_mcp_request({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "inspect_schema", "arguments": {}}})
        payload = json.loads(sch["result"]["content"][0]["text"])
        assert payload["ok"] and "fact_orders" in payload["schema"]

        bad = handle_mcp_request({
            "jsonrpc": "2.0", "id": 4, "method": "tools/call",
            "params": {"name": "query_readonly_sql", "arguments": {"sql": "DROP TABLE fact_orders"}},
        })
        bad_payload = json.loads(bad["result"]["content"][0]["text"])
        assert not bad_payload["ok"] and bad_payload["blocked_security"]

        files = handle_mcp_request({
            "jsonrpc": "2.0", "id": 7, "method": "tools/call",
            "params": {"name": "query_readonly_sql", "arguments": {"sql": "SELECT * FROM read_text('README.md')"}},
        })
        assert files["result"]["isError"]

        good = handle_mcp_request({
            "jsonrpc": "2.0", "id": 5, "method": "tools/call",
            "params": {"name": "query_readonly_sql", "arguments": {"sql": "SELECT COUNT(*) AS n FROM fact_orders"}},
        })
        good_payload = json.loads(good["result"]["content"][0]["text"])
        assert good_payload["ok"] and good_payload["rows"][0]["n"] == 49184

    ver = handle_mcp_request({
        "jsonrpc": "2.0", "id": 6, "method": "tools/call",
        "params": {
            "name": "verify_report_numbers",
            "arguments": {"report_text": "有效GMV为 464,436.54 元。", "sql_rows": [{"valid_gmv": 464436.54}]},
        },
    })
    ver_payload = json.loads(ver["result"]["content"][0]["text"])
    assert ver_payload["ok"] and ver_payload["numerical_accuracy"] == 1.0


def test_concurrent_readonly_duckdb_connections_share_external_access_config():
    """All read-only DuckDB connections must use the same config so parallel threads never raise ConnectionException."""
    if not DB_PATH.exists():
        pytest.skip("Warehouse DB not built yet")
    from concurrent.futures import ThreadPoolExecutor

    from project2_analytics_copilot.src.knowledge_base import inspect_live_schema
    from project2_analytics_copilot.src.sql_guard import execute_readonly_sql, get_allowed_tables

    def _work(idx: int):
        if idx % 4 == 0:
            r = execute_readonly_sql("SELECT COUNT(*) AS n FROM fact_orders", db_path=DB_PATH)
            assert r.success and r.df is not None and int(r.df.iloc[0, 0]) == 49184
        elif idx % 4 == 1:
            assert "fact_orders" in get_allowed_tables(DB_PATH)
        elif idx % 4 == 2:
            assert "fact_orders" in inspect_live_schema(DB_PATH)
        else:
            attr = run_period_attribution(16, 15, region="华东", metric_focus="gmv", db_path=DB_PATH)
            assert attr["verified_root_causes"]

    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(_work, range(24)))


def test_multi_trial_results_and_readme_consistency():
    mt = _saved(PROJECT2_DIR / "outputs" / "multi_trial_eval_results.json")
    assert mt["n_trials"] == 3 and mt["n_tasks"] == 30
    by_cfg = {r["config"][0]: r for r in mt["summary_by_config"]}
    assert set(by_cfg) == {"A", "B", "C", "D", "E"}
    assert by_cfg["D"]["n_success_min"] == 30 and by_cfg["E"]["n_success_min"] >= 29
    p2_readme = (PROJECT2_DIR / "README.md").read_text(encoding="utf-8")
    for k in ("A", "B", "C", "D", "E"):
        r = by_cfg[k]
        expected = f"({r['n_success_min']}–{r['n_success_max']}; "
        assert expected in p2_readme or expected.replace("; ", "; **") in p2_readme, f"Missing {expected} in Project 2 README"


def test_olist_saved_results():
    ol = _saved(PROJECT2_DIR / "outputs" / "olist_zero_shot_results.json")
    assert ol["n_tasks"] == 10 and ol["n_success"] == 10
    assert ol["real_sql_exec_accuracy_pct"] == 100.0
    assert ol["warehouse"]["n_tables"] == 9
    assert sum(ol["warehouse"]["table_row_counts"].values()) == 1_550_922


@pytest.mark.parametrize("view", ["home", "coupons", "budget", "agent", "lab", "results"])
def test_dashboard_page_runs(view):
    from streamlit.testing.v1 import AppTest

    page = AppTest.from_string(f"from dashboard.views import {view}\n{view}.render()", default_timeout=60).run()
    assert not page.exception, page.exception


def test_readme_numbers_match_the_saved_results():
    """If this fails, results changed and the sentence quoting them has to change too."""
    root = PROJECT_DIR.parent
    p1 = _saved(PROJECT_DIR / "outputs" / "project1_results.json")
    lz = _saved(PROJECT_DIR / "outputs" / "lazada_debiasing_results.json")
    lz_f = _saved(PROJECT_DIR / "outputs" / "lazada_data_fusion_results.json")
    p2 = _saved(PROJECT2_DIR / "outputs" / "project2_eval_results.json")
    ol = _saved(PROJECT2_DIR / "outputs" / "olist_zero_shot_results.json")

    bias = lz["selection_bias_forensics"]
    runs = lz["seed_stability"]
    dr = runs["by_model"]["Cross_Fitted_DR_Learner"]
    vs_random = [r["dr_vs_random"] for r in runs["runs"] if r["model"] == "Cross_Fitted_DR_Learner"]
    five = next(r for r in lz_f["by_size"] if r["holdout_share_pct"] == 5.0)
    rule = p1["act1_hillstrom_forensic_audit"]["one_line_rule_vs_ml_visits_per_100"]
    criteo = p1["act2_criteo_13_98m_scale"]
    gate = p2["blind_240_anomaly_40_null_eval"]["comparison"]
    checker = p2["verifier_adversarial_audit"]
    config = {r["config"][0]: r for r in p2["agent_ablation_uniform_5way"]}
    n_tasks = int(p2["agent_ablation_uniform_5way"][0]["n_tasks"])
    caught = checker["corrupted_real_reports"]["noticed"]["current"]  # "352/364" noticed -> "12 of 364" let through
    noticed = {k: "{} of {}".format(int(v.split("/")[1]) - int(v.split("/")[0]), v.split("/")[1]) for k, v in caught.items()}

    both_readmes = [
        f"{bias['bias_overstatement_factor']:.1f} times",
        f"from {bias['naive_train_lift_pp'] - bias['true_rct_ate_pp']:.2f}",
        f"{dr['effect_abs_error_pp']:.2f}",
        f"{min(vs_random):.1f} to {max(vs_random):.1f} times",
        f"{rule['rule_womens_only_to_womens_else_mens']['inc_visits_per_100']:.2f} vs {rule['ml_multi_arm_xlearner']['inc_visits_per_100']:.2f}",
        f"p = {rule['rule_minus_ml_paired']['p_value']:.2f}",
    ]
    quoted = {
        root / "README.md": both_readmes
        + [
            f"{gate['Ungated_Baseline']['overall_precision_pct']:.0f}% to {gate['Statistically_Gated_FDR']['overall_precision_pct']:.0f}%",
            f"{checker['random_pct_accepted_pct']['current']['two_decimals']}%",
            f"{checker['random_pct_accepted_pct']['flat_bag']['two_decimals']}%",
            f"notices {checker['corrupted_real_reports']['noticed_pct']['current']['changed_figure']:.0f}%",
            f"answers **{config['E']['n_success']}** correctly",
            f"table schema {config['A']['n_success']}, at {config['E']['cost_per_task_usd'] * 100:.1f} instead of {config['A']['cost_per_task_usd'] * 100:.1f} US cents",
        ],
        PROJECT_DIR / "README.md": both_readmes
        + [
            f"first in {runs['dr_learner_first_in']} of {len(runs['seeds'])} runs",
            f"effect of {bias['aipw_effect_on_log_population_pp']:.2f} for the log users",
            f"p = {criteo['paired_bootstrap_qini_best_vs_naive']['p_value_two_sided']:.2f}",
            f"{lz['covariate_balance_audit']['raw_train_n_feats_smd_gt_01']} of {lz['n_features']} features",
            f"overlap weights {lz['covariate_balance_audit']['overlap_train_n_feats_smd_gt_01']}",
            " | ".join(f"{five['tenths_error_pp'][m]['mean']:.2f}" for m in ("raw", "one_number", "scaled")),
            f"standard error of {five['estimate_se_pp']:.2f} points",
        ]
        + [f"({r['qini_min']:.0f}–{r['qini_max']:.0f})" for r in runs["by_model"].values()]
        + [f"{r['top30_per_100']:.3f}" for r in runs["by_model"].values()]
        + [f"{r['p_vs_biased_t_holm']:.2f} |" for r in lz["coverage_frontier_drope"]]
        + [f"{r['mean_profit_rmb_m']:.2f}" for r in p1["act4_lookup_table_benchmark"]["policies"]],
        PROJECT2_DIR / "README.md": [
            f"{p2['warehouse']['table_row_counts']['fact_sessions']:,} sessions",
            f"{p2['warehouse']['table_row_counts']['fact_orders']:,} orders",
            f"{gate['Ungated_Baseline']['overall_precision_pct']:.1f}%",
            f"{gate['Statistically_Gated_FDR']['overall_precision_pct']:.1f}%",
            f"{ol['mean_cost_per_task_usd'] * 100:.2f}¢ per question",
            f"**{noticed['changed_figure']}**",
            f"**{noticed['reversed_direction']}**",
        ]
        + [f"{r['precision_pct']}% | {r['recall_over_8pct_pct']}% | {r['clean_weeks_flagged']} of 40" for r in p2["engine_check_by_metric"].values()]
        + [f"{checker['random_pct_accepted_pct'][k]['two_decimals']}%" for k in ("flat_bag", "current")]
        + [f"| {r['n_success']} of {n_tasks} | {r['rc_f1_pct']:.0f}% |" for r in config.values()],
    }
    missing = [f"{path.parent.name}/{path.name}: {q!r}" for path, items in quoted.items() for q in items if q not in path.read_text(encoding="utf-8")]
    assert not missing, "\n".join(missing)

    # Bootstrap p-values move a little between numpy versions, so they only have to be close.
    said = re.search(r"plain conversion model \(p = (0\.\d+)", (PROJECT_DIR / "README.md").read_text(encoding="utf-8"))
    assert abs(float(said.group(1)) - runs["predictions_averaged_over_seeds"]["qini_dr_minus_plain"]["p_value_two_sided"]) < 0.08
