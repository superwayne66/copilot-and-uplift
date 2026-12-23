"""Automated pytest verification suite covering mathematical exactness, statistical gating,
OR optimality & scalability, SQL AST security, true Simpson's Paradox, and strict adversarial verification."""
from __future__ import annotations

import random

import duckdb
import numpy as np
import pytest

from project1_uplift_subsidy.src.evaluation import compute_qini_and_auuc
from project1_uplift_subsidy.src.optimizer import solve_lagrangian_dual, solve_multitier_milp
from project2_analytics_copilot.src.attribution_engine import (
    _aov_change_z,
    _margin_change_z,
    exact_shapley_multiplicative_decomp,
    lmdi_multiplicative_decomp,
    run_period_attribution,
)
from project2_analytics_copilot.src.sql_guard import validate_readonly_sql
from project2_analytics_copilot.src.verifier import verify_numerical_accuracy
from project2_analytics_copilot.src.warehouse_builder import DB_PATH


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


def test_strict_verifier_rejects_random_percentages_and_accepts_grounded():
    if not DB_PATH.exists():
        pytest.skip("Warehouse DB not built yet")
    attr = run_period_attribution(16, 15, region="华东", metric_focus="gmv", db_path=DB_PATH, use_significance_gate=True)

    # Adversarial check: 400 random fabricated percentages MUST have < 15% false acceptance!
    rng = random.Random(42)
    fake = "；".join(f"{rng.uniform(0, 100):.2f}%" for _ in range(400))
    far = verify_numerical_accuracy(fake, {"sql_rows": [], "attribution": attr})["numerical_accuracy"]
    assert far < 0.15, f"Verifier too loose! Random FAR={far:.2%}"

    # Grounded check: true headline numbers must pass at 100%
    kpis = attr["headline_kpis"]
    grounded = f"上周华东有效GMV为 ¥{kpis['gmv_curr']} 元，环比 {kpis['gmv_wow_pct']}%。"
    assert verify_numerical_accuracy(grounded, {"sql_rows": [], "attribution": attr})["numerical_accuracy"] == 1.0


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
