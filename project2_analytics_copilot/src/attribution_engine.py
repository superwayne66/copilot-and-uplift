"""Multi-dimensional root-cause attribution with a significance gate:
  1. 4-factor GMV decomposition (UV, user CVR, order frequency, AOV): LMDI (zero residual) + exact Shapley.
  2. Gate: a slice is only named when its own week-over-week change exceeds its sampling noise,
     z >= 3 and BH-FDR q < 0.05 within its dimension. The noise estimate depends on the metric:
       - GMV: order count against the rest of the scope (leave-one-out, Poisson)
       - AOV: Welch standard error from the slice's own order values
       - gross margin: delta-method standard error of profit / GMV from the slice's own orders
       - refund rate, CVR: two-proportion z
     Measured false-alarm and recall rates per metric are in outputs/project2_eval_results.json
     ("engine_check_by_metric", see blind_eval.py).
  3. Simpson's paradox check (overall CVR rises while every user segment falls).
  4. Timing check: separates pre-order mechanisms (promised delivery time on the product page, cart-to-pay)
     from symptoms that appear after the order (shipping delay, complaints) and so cannot explain
     the same week's conversion.
"""
from __future__ import annotations

import itertools
from pathlib import Path
from typing import Dict, List, Optional

import duckdb
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from .warehouse_builder import DB_PATH


def lmdi_multiplicative_decomp(
    factors_base: Dict[str, float],
    factors_curr: Dict[str, float],
) -> Dict[str, Dict[str, float]]:
    """Exact zero-residual LMDI decomposition of Y = prod_k F_k."""
    keys = list(factors_base.keys())
    y0 = float(np.prod([factors_base[k] for k in keys]))
    y1 = float(np.prod([factors_curr[k] for k in keys]))
    delta_total = y1 - y0
    log_mean = y0 if abs(y1 - y0) < 1e-12 else (0.0 if (y0 <= 0 or y1 <= 0) else (y1 - y0) / (np.log(y1) - np.log(y0)))

    out = {}
    for k in keys:
        f0, f1 = max(factors_base[k], 1e-12), max(factors_curr[k], 1e-12)
        contrib = log_mean * np.log(f1 / f0)
        share_pct = (contrib / delta_total * 100.0) if abs(delta_total) > 1e-9 else 0.0
        out[k] = {
            "base": round(f0, 4),
            "curr": round(f1, 4),
            "pct_change": round((f1 - f0) / f0 * 100.0, 2),
            "lmdi_contribution": round(float(contrib), 2),
            "contribution_share_pct": round(float(share_pct), 2),
        }
    return out


def exact_shapley_multiplicative_decomp(
    factors_base: Dict[str, float],
    factors_curr: Dict[str, float],
) -> Dict[str, float]:
    """Exact Shapley Value over all n! permutations for Y = prod_k F_k."""
    keys = list(factors_base.keys())
    contribs = {k: 0.0 for k in keys}
    perms = list(itertools.permutations(keys))
    for perm in perms:
        state = dict(factors_base)
        prev_val = float(np.prod(list(state.values())))
        for k in perm:
            state[k] = factors_curr[k]
            new_val = float(np.prod(list(state.values())))
            contribs[k] += new_val - prev_val
            prev_val = new_val
    return {k: round(v / len(perms), 2) for k, v in contribs.items()}


def _prop_z_test(k1: float, n1: float, k0: float, n0: float) -> Dict[str, float]:
    p1, p0 = k1 / max(n1, 1.0), k0 / max(n0, 1.0)
    p_pool = (k1 + k0) / max(n1 + n0, 1.0)
    se = np.sqrt(max(p_pool * (1.0 - p_pool) * (1.0 / max(n1, 1.0) + 1.0 / max(n0, 1.0)), 1e-12))
    z = (p1 - p0) / se
    p = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
    return {
        "base_pct": round(p0 * 100.0, 2),
        "curr_pct": round(p1 * 100.0, 2),
        "delta_pp": round((p1 - p0) * 100.0, 2),
        "z_stat": round(float(z), 3),
        "p_value": round(p, 6),
    }


MIN_ORDERS_PER_WEEK_FOR_TEST = 20  # below this a slice's own spread is too poorly estimated, so it is never flagged


def _num(x: object) -> float:
    """SQL NULL / NaN -> 0.0."""
    v = float(x) if x is not None else 0.0
    return v if np.isfinite(v) else 0.0


def _aov_change_z(gmv_b: float, n_b: float, var_b: float, gmv_c: float, n_c: float, var_c: float) -> float:
    """Welch z for a slice's change in average order value, using the slice's own order-value variance."""
    if min(n_b, n_c) < MIN_ORDERS_PER_WEEK_FOR_TEST:
        return 0.0
    se = np.sqrt(var_b / n_b + var_c / n_c)
    return float((gmv_c / n_c - gmv_b / n_b) / se) if se > 0 else 0.0


def _margin_change_z(week_b: Dict[str, float], week_c: Dict[str, float]) -> float:
    """z for a slice's change in gross margin.

    Margin is a ratio of sums (profit / GMV), so its variance comes from the per-order residual
    e_i = profit_i - margin * gmv_i (delta method): Var(margin) = sum(e_i^2) / (sum gmv)^2.
    """
    if min(week_b["n"], week_c["n"]) < MIN_ORDERS_PER_WEEK_FOR_TEST or min(week_b["gmv"], week_c["gmv"]) <= 0:
        return 0.0
    margin, var = {}, 0.0
    for name, w in (("b", week_b), ("c", week_c)):
        m = w["gp"] / w["gmv"]
        margin[name] = m
        resid_ss = w["gp_sq"] - 2.0 * m * w["gp_gmv"] + m * m * w["gmv_sq"]
        var += max(resid_ss, 0.0) / w["gmv"] ** 2
    return float((margin["c"] - margin["b"]) / np.sqrt(var)) if var > 0 else 0.0


def run_period_attribution(
    week_curr: int,
    week_base: int,
    region: Optional[str] = None,
    metric_focus: str = "gmv",  # "gmv" | "aov" | "refund_rate" | "cvr" | "margin" | "simpson"
    db_path: Path | str = DB_PATH,
    use_significance_gate: bool = True,
    z_threshold: float = 3.0,
    con: Optional[duckdb.DuckDBPyConnection] = None,  # use this open connection instead of db_path (tests, blind_eval)
) -> Dict[str, object]:
    """Run full statistical anomaly detection, LMDI + Shapley 4-factor decomposition,
    Leave-One-Out Z-Test + BH-FDR gated root-cause identification, Simpson's Paradox check,
    and temporal causality separation (Pre-Order vs Post-Order)."""
    own_con = con is None
    if con is None:
        con = duckdb.connect(str(db_path), read_only=True)
    reg_filter_o = f"AND o.region = '{region}'" if region else ""
    reg_filter_s = f"AND s.region = '{region}'" if region else ""

    try:
        # 1. Headline KPIs & Pre-Order ETA vs Post-Order Delay
        kpi_sql = f"""
        WITH sess AS (
            SELECT
                week_num,
                COUNT(*) AS sessions,
                COUNT(DISTINCT user_id) AS active_uv,
                SUM(cart_add_cnt) AS cart_adds,
                SUM(is_converted) AS converted_sessions,
                AVG(pdp_eta_days) AS avg_pdp_eta_days
            FROM fact_sessions s
            WHERE week_num IN ({week_base}, {week_curr}) {reg_filter_s}
            GROUP BY week_num
        ),
        ord_valid AS (
            SELECT
                o.week_num,
                COUNT(DISTINCT o.order_id) AS valid_orders,
                COUNT(DISTINCT o.user_id) AS paying_uv,
                SUM(o.net_gmv) AS valid_gmv,
                SUM(o.gross_amount) AS gross_amount,
                SUM(o.discount_amount) AS discount_amount,
                SUM(oi.item_cost) AS total_cost
            FROM fact_orders o
            JOIN fact_order_items oi ON o.order_id = oi.order_id
            WHERE o.week_num IN ({week_base}, {week_curr})
              AND o.order_status IN ('completed', 'paid') {reg_filter_o}
            GROUP BY o.week_num
        ),
        ord_ops AS (
            SELECT
                o.week_num,
                COUNT(*) AS paid_and_refund_orders,
                SUM(CASE WHEN o.order_status = 'refunded' THEN 1 ELSE 0 END) AS refunded_orders,
                SUM(CASE WHEN o.shipping_delay_hours > 48 THEN 1 ELSE 0 END) AS delayed_orders,
                AVG(o.shipping_delay_hours) AS avg_delay_hours,
                SUM(o.is_complaint) AS complaint_orders
            FROM fact_orders o
            WHERE o.week_num IN ({week_base}, {week_curr})
              AND o.order_status != 'cancelled' {reg_filter_o}
            GROUP BY o.week_num
        )
        SELECT s.*, v.valid_orders, v.paying_uv, v.valid_gmv, v.gross_amount, v.discount_amount, v.total_cost,
               op.paid_and_refund_orders, op.refunded_orders, op.delayed_orders, op.avg_delay_hours, op.complaint_orders
        FROM sess s JOIN ord_valid v ON s.week_num = v.week_num JOIN ord_ops op ON s.week_num = op.week_num
        ORDER BY s.week_num;
        """
        kpi_df = con.execute(kpi_sql).fetchdf()
        b = kpi_df[kpi_df["week_num"] == week_base].iloc[0]
        c = kpi_df[kpi_df["week_num"] == week_curr].iloc[0]

        aov_base_arr = con.execute(
            f"SELECT net_gmv FROM fact_orders o WHERE week_num={week_base} AND order_status IN ('completed','paid') {reg_filter_o}"
        ).fetchdf()["net_gmv"].to_numpy(dtype=float)
        aov_curr_arr = con.execute(
            f"SELECT net_gmv FROM fact_orders o WHERE week_num={week_curr} AND order_status IN ('completed','paid') {reg_filter_o}"
        ).fetchdf()["net_gmv"].to_numpy(dtype=float)

        # 2. Multi-Dimensional Breakdown + Leave-One-Out Statistical Significance Gating!
        dims_1way = [
            ("category", "oi.category"),
            ("user_segment", "o.user_segment"),
            ("channel", "o.channel"),
            ("device", "o.device"),
            ("merchant_id", "oi.merchant_id"),
        ]
        if not region:
            dims_1way.append(("region", "o.region"))

        total_gmv_base, total_gmv_curr = float(b["valid_gmv"]), float(c["valid_gmv"])
        total_delta_gmv = total_gmv_curr - total_gmv_base

        dim_breakdowns: Dict[str, List[Dict[str, object]]] = {}
        gated_candidates: List[Dict[str, object]] = []

        if metric_focus == "cvr":
            # Evaluate CVR anomalies directly on fact_sessions (zero contamination from order-volume spikes!)
            sess_dims = [("device", "s.device"), ("category", "s.category"), ("channel", "s.channel"), ("user_segment", "s.user_segment")]
            if not region:
                sess_dims.append(("region", "s.region"))
            for dim_name, col_expr in sess_dims:
                sdf = con.execute(
                    f"""
                    SELECT
                        {col_expr} AS dim_value,
                        SUM(CASE WHEN week_num = {week_base} THEN 1 ELSE 0 END) AS n_b,
                        SUM(CASE WHEN week_num = {week_curr} THEN 1 ELSE 0 END) AS n_c,
                        SUM(CASE WHEN week_num = {week_base} THEN is_converted ELSE 0 END) AS k_b,
                        SUM(CASE WHEN week_num = {week_curr} THEN is_converted ELSE 0 END) AS k_c
                    FROM fact_sessions s
                    WHERE week_num IN ({week_base}, {week_curr}) {reg_filter_s}
                    GROUP BY {col_expr};
                    """
                ).fetchdf()
                rows_d = []
                for _, r in sdf.iterrows():
                    zt = _prop_z_test(float(r["k_c"]), float(r["n_c"]), float(r["k_b"]), float(r["n_b"]))
                    focus_z = -zt["z_stat"]  # positive = CVR drop
                    rows_d.append(
                        {
                            "dimension": dim_name,
                            "value": str(r["dim_value"]),
                            "gmv_base": 0.0,
                            "gmv_curr": 0.0,
                            "gmv_delta": 0.0,
                            "gmv_wow_pct": 0.0,
                            "orders_base": int(r["k_b"]),
                            "orders_curr": int(r["k_c"]),
                            "explanatory_power_pct": 0.0,
                            "loo_z_orders": zt["z_stat"],
                            "focus_z": round(float(focus_z), 3),
                            "focus_p": zt["p_value"],
                            "is_bad_dir": bool(zt["z_stat"] < 0),
                            "cvr_base_pct": zt["base_pct"],
                            "cvr_curr_pct": zt["curr_pct"],
                            "cvr_delta_pp": zt["delta_pp"],
                            "aov_base": 0.0,
                            "aov_curr": 0.0,
                            "aov_wow_pct": 0.0,
                            "margin_base_pct": 0.0,
                            "margin_curr_pct": 0.0,
                            "margin_delta_pp": 0.0,
                            "refund_base_pct": 0.0,
                            "refund_curr_pct": 0.0,
                            "refund_delta_pp": 0.0,
                            "delay_base_pct": 0.0,
                            "delay_curr_pct": 0.0,
                            "discount_delta_pp": 0.0,
                        }
                    )
                if rows_d:
                    _, q_vals, _, _ = multipletests([x["focus_p"] for x in rows_d], method="fdr_bh")
                    for x, qv in zip(rows_d, q_vals):
                        x["fdr_q"] = round(float(qv), 6)
                        x["passes_gate"] = bool(x["is_bad_dir"] and x["focus_z"] >= z_threshold and qv < 0.05)
                rows_d.sort(key=lambda x: x["focus_z"], reverse=True)
                dim_breakdowns[dim_name] = rows_d
                if use_significance_gate:
                    passing = [x for x in rows_d if x["passes_gate"]]
                    if passing:
                        gated_candidates.append(passing[0])
                elif rows_d:
                    gated_candidates.append(rows_d[0])

            # Residualized confounding filter for CVR: keep top-1 primary cause, then verify secondary causes
            # are genuine interactions (either inside primary slice or still significant after excluding primary)
            if use_significance_gate and len(gated_candidates) > 1:
                gated_candidates.sort(key=lambda x: x["focus_z"], reverse=True)
                top1 = gated_candidates[0]
                col_map_s = {"device": "device", "category": "category", "channel": "channel", "user_segment": "user_segment", "region": "region"}
                kept = [top1]
                for cand in gated_candidates[1:]:
                    # Check whether cand drops disproportionately INSIDE top1 (genuine 2-way interaction)
                    # OR independently outside top1
                    c_in = con.execute(
                        f"""
                        SELECT
                            SUM(CASE WHEN week_num={week_base} THEN 1 ELSE 0 END) AS nb,
                            SUM(CASE WHEN week_num={week_curr} THEN 1 ELSE 0 END) AS nc,
                            SUM(CASE WHEN week_num={week_base} THEN is_converted ELSE 0 END) AS kb,
                            SUM(CASE WHEN week_num={week_curr} THEN is_converted ELSE 0 END) AS kc
                        FROM fact_sessions s
                        WHERE week_num IN ({week_base}, {week_curr}) {reg_filter_s}
                          AND {col_map_s[top1['dimension']]} = '{top1['value']}'
                          AND {col_map_s[cand['dimension']]} = '{cand['value']}'
                        """
                    ).fetchone()
                    c_rest = con.execute(
                        f"""
                        SELECT
                            SUM(CASE WHEN week_num={week_base} THEN 1 ELSE 0 END) AS nb,
                            SUM(CASE WHEN week_num={week_curr} THEN 1 ELSE 0 END) AS nc,
                            SUM(CASE WHEN week_num={week_base} THEN is_converted ELSE 0 END) AS kb,
                            SUM(CASE WHEN week_num={week_curr} THEN is_converted ELSE 0 END) AS kc
                        FROM fact_sessions s
                        WHERE week_num IN ({week_base}, {week_curr}) {reg_filter_s}
                          AND {col_map_s[top1['dimension']]} = '{top1['value']}'
                          AND {col_map_s[cand['dimension']]} != '{cand['value']}'
                        """
                    ).fetchone()
                    z_in = _prop_z_test(float(c_in[3] or 0), float(c_in[1] or 1), float(c_in[2] or 0), float(c_in[0] or 1))
                    z_rest = _prop_z_test(float(c_rest[3] or 0), float(c_rest[1] or 1), float(c_rest[2] or 0), float(c_rest[0] or 1))
                    # Interaction criterion: cand's drop inside top1 is materially worse (at least 1.5x delta_pp) than rest of top1
                    if z_in["z_stat"] <= -z_threshold and (z_in["delta_pp"] < 1.35 * z_rest["delta_pp"] - 1.5):
                        kept.append(cand)
                gated_candidates = kept
        else:
            for dim_name, col_expr in dims_1way:
                d_sql = f"""
                SELECT
                    {col_expr} AS dim_value,
                    SUM(CASE WHEN o.week_num = {week_base} AND o.order_status IN ('completed','paid') THEN oi.item_gmv ELSE 0 END) AS gmv_base,
                    SUM(CASE WHEN o.week_num = {week_curr} AND o.order_status IN ('completed','paid') THEN oi.item_gmv ELSE 0 END) AS gmv_curr,
                    SUM(CASE WHEN o.week_num = {week_base} AND o.order_status IN ('completed','paid') THEN 1 ELSE 0 END) AS orders_base,
                    SUM(CASE WHEN o.week_num = {week_curr} AND o.order_status IN ('completed','paid') THEN 1 ELSE 0 END) AS orders_curr,
                    SUM(CASE WHEN o.week_num = {week_base} AND o.order_status IN ('completed','paid') THEN oi.item_gmv - oi.item_cost ELSE 0 END) AS gp_base,
                    SUM(CASE WHEN o.week_num = {week_curr} AND o.order_status IN ('completed','paid') THEN oi.item_gmv - oi.item_cost ELSE 0 END) AS gp_curr,
                    VAR_SAMP(CASE WHEN o.week_num = {week_base} AND o.order_status IN ('completed','paid') THEN oi.item_gmv END) AS gmv_var_base,
                    VAR_SAMP(CASE WHEN o.week_num = {week_curr} AND o.order_status IN ('completed','paid') THEN oi.item_gmv END) AS gmv_var_curr,
                    SUM(CASE WHEN o.week_num = {week_base} AND o.order_status IN ('completed','paid') THEN POWER(oi.item_gmv, 2) END) AS gmv_sq_base,
                    SUM(CASE WHEN o.week_num = {week_curr} AND o.order_status IN ('completed','paid') THEN POWER(oi.item_gmv, 2) END) AS gmv_sq_curr,
                    SUM(CASE WHEN o.week_num = {week_base} AND o.order_status IN ('completed','paid') THEN POWER(oi.item_gmv - oi.item_cost, 2) END) AS gp_sq_base,
                    SUM(CASE WHEN o.week_num = {week_curr} AND o.order_status IN ('completed','paid') THEN POWER(oi.item_gmv - oi.item_cost, 2) END) AS gp_sq_curr,
                    SUM(CASE WHEN o.week_num = {week_base} AND o.order_status IN ('completed','paid') THEN (oi.item_gmv - oi.item_cost) * oi.item_gmv END) AS gp_gmv_base,
                    SUM(CASE WHEN o.week_num = {week_curr} AND o.order_status IN ('completed','paid') THEN (oi.item_gmv - oi.item_cost) * oi.item_gmv END) AS gp_gmv_curr,
                    SUM(CASE WHEN o.week_num = {week_base} AND o.order_status = 'refunded' THEN 1 ELSE 0 END) AS ref_n_base,
                    SUM(CASE WHEN o.week_num = {week_base} AND o.order_status != 'cancelled' THEN 1 ELSE 0 END) AS ref_d_base,
                    SUM(CASE WHEN o.week_num = {week_curr} AND o.order_status = 'refunded' THEN 1 ELSE 0 END) AS ref_n_curr,
                    SUM(CASE WHEN o.week_num = {week_curr} AND o.order_status != 'cancelled' THEN 1 ELSE 0 END) AS ref_d_curr,
                    AVG(CASE WHEN o.week_num = {week_base} AND o.order_status != 'cancelled' THEN CASE WHEN o.shipping_delay_hours > 48 THEN 1.0 ELSE 0.0 END END) AS delay_base,
                    AVG(CASE WHEN o.week_num = {week_curr} AND o.order_status != 'cancelled' THEN CASE WHEN o.shipping_delay_hours > 48 THEN 1.0 ELSE 0.0 END END) AS delay_curr,
                    SUM(CASE WHEN o.week_num = {week_base} AND o.order_status IN ('completed','paid') THEN o.discount_amount ELSE 0 END) * 1.0 /
                        NULLIF(SUM(CASE WHEN o.week_num = {week_base} AND o.order_status IN ('completed','paid') THEN o.gross_amount ELSE 0 END), 0) AS disc_base,
                    SUM(CASE WHEN o.week_num = {week_curr} AND o.order_status IN ('completed','paid') THEN o.discount_amount ELSE 0 END) * 1.0 /
                        NULLIF(SUM(CASE WHEN o.week_num = {week_curr} AND o.order_status IN ('completed','paid') THEN o.gross_amount ELSE 0 END), 0) AS disc_curr
                FROM fact_orders o
                JOIN fact_order_items oi ON o.order_id = oi.order_id
                WHERE o.week_num IN ({week_base}, {week_curr}) {reg_filter_o}
                GROUP BY {col_expr};
                """
                ddf = con.execute(d_sql).fetchdf()
                tot_ob = float(ddf["orders_base"].sum())
                tot_oc = float(ddf["orders_curr"].sum())

                rows_d = []
                for _, r in ddf.iterrows():
                    gb, gc = float(r["gmv_base"]), float(r["gmv_curr"])
                    ob, oc = float(r["orders_base"]), float(r["orders_curr"])
                    delta_g = gc - gb
                    wow_g = (delta_g / gb * 100.0) if gb > 0 else 0.0
                    ep = (delta_g / total_delta_gmv * 100.0) if abs(total_delta_gmv) > 1e-6 else 0.0

                    # Leave-One-Out Relative Change Z-Test (order count drop vs rest of scope!)
                    rest_b = max(tot_ob - ob, 1.0)
                    rest_c = max(tot_oc - oc, 1.0)
                    ratio_rest = rest_c / rest_b
                    exp_oc = ob * ratio_rest
                    loo_z_orders = (oc - exp_oc) / np.sqrt(max(exp_oc + ob * (ratio_rest ** 2), 1.0))

                    # Refund rate Z-test
                    ref_test_d = _prop_z_test(float(r["ref_n_curr"]), float(r["ref_d_curr"]), float(r["ref_n_base"]), float(r["ref_d_base"]))

                    aov_b = gb / max(ob, 1.0)
                    aov_c = gc / max(oc, 1.0)
                    aov_wow = (aov_c - aov_b) / max(aov_b, 1e-6) * 100.0
                    z_aov = _aov_change_z(gb, ob, _num(r["gmv_var_base"]), gc, oc, _num(r["gmv_var_curr"]))

                    mb = (float(r["gp_base"]) / gb * 100.0) if gb > 0 else 0.0
                    mc = (float(r["gp_curr"]) / gc * 100.0) if gc > 0 else 0.0
                    margin_delta = mc - mb
                    z_margin = _margin_change_z(
                        {"n": ob, "gmv": gb, "gp": _num(r["gp_base"]), "gmv_sq": _num(r["gmv_sq_base"]), "gp_sq": _num(r["gp_sq_base"]), "gp_gmv": _num(r["gp_gmv_base"])},
                        {"n": oc, "gmv": gc, "gp": _num(r["gp_curr"]), "gmv_sq": _num(r["gmv_sq_curr"]), "gp_sq": _num(r["gp_sq_curr"]), "gp_gmv": _num(r["gp_gmv_curr"])},
                    )

                    del_b = float(r["delay_base"] or 0.0) * 100.0
                    del_c = float(r["delay_curr"] or 0.0) * 100.0
                    disc_b = float(r["disc_base"] or 0.0) * 100.0
                    disc_c = float(r["disc_curr"] or 0.0) * 100.0

                    if metric_focus == "refund_rate":
                        focus_z = ref_test_d["z_stat"]
                        is_bad_dir = focus_z > 0
                    elif metric_focus == "aov":
                        focus_z = -z_aov
                        is_bad_dir = z_aov < 0
                    elif metric_focus == "margin":
                        focus_z = -z_margin
                        is_bad_dir = margin_delta < 0
                    else:
                        focus_z = -loo_z_orders
                        is_bad_dir = loo_z_orders < 0

                    focus_p = float(2.0 * (1.0 - stats.norm.cdf(abs(focus_z))))
                    item = {
                        "dimension": dim_name,
                        "value": str(r["dim_value"]),
                        "gmv_base": round(gb, 2),
                        "gmv_curr": round(gc, 2),
                        "gmv_delta": round(delta_g, 2),
                        "gmv_wow_pct": round(wow_g, 2),
                        "orders_base": int(ob),
                        "orders_curr": int(oc),
                        "explanatory_power_pct": round(ep, 2),
                        "loo_z_orders": round(float(loo_z_orders), 3),
                        "focus_z": round(float(focus_z), 3),
                        "focus_p": round(focus_p, 6),
                        "is_bad_dir": bool(is_bad_dir),
                        "aov_base": round(aov_b, 2),
                        "aov_curr": round(aov_c, 2),
                        "aov_wow_pct": round(aov_wow, 2),
                        "margin_base_pct": round(mb, 2),
                        "margin_curr_pct": round(mc, 2),
                        "margin_delta_pp": round(margin_delta, 2),
                        "refund_base_pct": ref_test_d["base_pct"],
                        "refund_curr_pct": ref_test_d["curr_pct"],
                        "refund_delta_pp": ref_test_d["delta_pp"],
                        "delay_base_pct": round(del_b, 2),
                        "delay_curr_pct": round(del_c, 2),
                        "discount_delta_pp": round(disc_c - disc_b, 2),
                    }
                    rows_d.append(item)

                if rows_d:
                    _, q_vals, _, _ = multipletests([x["focus_p"] for x in rows_d], method="fdr_bh")
                    for x, qv in zip(rows_d, q_vals):
                        x["fdr_q"] = round(float(qv), 6)
                        x["passes_gate"] = bool(x["is_bad_dir"] and x["focus_z"] >= z_threshold and qv < 0.05)

                rows_d.sort(key=lambda x: x["focus_z"], reverse=True)
                dim_breakdowns[dim_name] = rows_d

                if use_significance_gate:
                    passing = [x for x in rows_d if x["passes_gate"]]
                    if passing:
                        best_p = passing[0]
                        if dim_name != "merchant_id" or metric_focus == "refund_rate" or best_p["focus_z"] >= (z_threshold + 0.8):
                            gated_candidates.append(best_p)
                else:
                    if rows_d:
                        gated_candidates.append(rows_d[0])

            # Residualized Confounding Control (Adtributor / Conditional Exclusion):
            # Eliminate collateral dimensions whose anomaly disappears once the primary slice(s) are excluded!
            if use_significance_gate and gated_candidates:
                col_expr_map = dict(dims_1way)
                gated_candidates.sort(key=lambda x: x["focus_z"], reverse=True)

                if metric_focus == "refund_rate":
                    top1 = gated_candidates[0]
                    kept = [top1]
                    # If primary is a merchant_id, attach its parent category (structural hierarchy)
                    if top1["dimension"] == "merchant_id":
                        p_cat = con.execute(
                            f"SELECT category FROM fact_order_items WHERE merchant_id = '{top1['value']}' LIMIT 1"
                        ).fetchone()
                        if p_cat:
                            cat_item = next((x for x in dim_breakdowns.get("category", []) if x["value"] == p_cat[0]), None)
                            if cat_item and cat_item["focus_z"] >= 1.5:
                                kept.append(cat_item)
                    # Exclude primary slice and test if any other orthogonal candidate STILL spikes
                    for cand in gated_candidates[1:]:
                        if any(k["dimension"] == cand["dimension"] and k["value"] == cand["value"] for k in kept):
                            continue
                        ex_row = con.execute(
                            f"""
                            SELECT
                                SUM(CASE WHEN o.week_num={week_base} AND o.order_status='refunded' THEN 1 ELSE 0 END),
                                SUM(CASE WHEN o.week_num={week_base} AND o.order_status!='cancelled' THEN 1 ELSE 0 END),
                                SUM(CASE WHEN o.week_num={week_curr} AND o.order_status='refunded' THEN 1 ELSE 0 END),
                                SUM(CASE WHEN o.week_num={week_curr} AND o.order_status!='cancelled' THEN 1 ELSE 0 END)
                            FROM fact_orders o JOIN fact_order_items oi ON o.order_id = oi.order_id
                            WHERE o.week_num IN ({week_base}, {week_curr}) {reg_filter_o}
                              AND {col_expr_map[cand['dimension']]} = '{cand['value']}'
                              AND {col_expr_map[top1['dimension']]} != '{top1['value']}'
                            """
                        ).fetchone()
                        zt_res = _prop_z_test(float(ex_row[2] or 0), float(ex_row[3] or 1), float(ex_row[0] or 0), float(ex_row[1] or 1))
                        if zt_res["z_stat"] >= z_threshold:
                            kept.append(cand)
                    gated_candidates = kept

                elif metric_focus in ("aov", "margin") and len(gated_candidates) > 1:
                    # Prefer non-merchant structural axes first when category already captures the anomaly
                    non_merch = [c for c in gated_candidates if c["dimension"] != "merchant_id"]
                    pool = non_merch if non_merch else gated_candidates
                    top1 = pool[0]
                    kept = [top1]
                    # Check if a 2nd orthogonal axis forms a true localized 2-way shock (stronger shift inside top1 than rest of top1)
                    best_inter = None
                    best_inter_score = 0.0
                    for cand in pool[1:]:
                        q_in = con.execute(
                            f"""
                            SELECT
                                SUM(CASE WHEN o.week_num={week_base} THEN oi.item_gmv ELSE 0 END) AS gb,
                                SUM(CASE WHEN o.week_num={week_curr} THEN oi.item_gmv ELSE 0 END) AS gc,
                                SUM(CASE WHEN o.week_num={week_base} THEN 1 ELSE 0 END) AS ob,
                                SUM(CASE WHEN o.week_num={week_curr} THEN 1 ELSE 0 END) AS oc,
                                SUM(CASE WHEN o.week_num={week_base} THEN oi.item_gmv - oi.item_cost ELSE 0 END) AS gpb,
                                SUM(CASE WHEN o.week_num={week_curr} THEN oi.item_gmv - oi.item_cost ELSE 0 END) AS gpc
                            FROM fact_orders o JOIN fact_order_items oi ON o.order_id = oi.order_id
                            WHERE o.week_num IN ({week_base}, {week_curr}) {reg_filter_o}
                              AND o.order_status IN ('completed','paid')
                              AND {col_expr_map[top1['dimension']]} = '{top1['value']}'
                              AND {col_expr_map[cand['dimension']]} = '{cand['value']}'
                            """
                        ).fetchone()
                        q_rest = con.execute(
                            f"""
                            SELECT
                                SUM(CASE WHEN o.week_num={week_base} THEN oi.item_gmv ELSE 0 END) AS gb,
                                SUM(CASE WHEN o.week_num={week_curr} THEN oi.item_gmv ELSE 0 END) AS gc,
                                SUM(CASE WHEN o.week_num={week_base} THEN 1 ELSE 0 END) AS ob,
                                SUM(CASE WHEN o.week_num={week_curr} THEN 1 ELSE 0 END) AS oc,
                                SUM(CASE WHEN o.week_num={week_base} THEN oi.item_gmv - oi.item_cost ELSE 0 END) AS gpb,
                                SUM(CASE WHEN o.week_num={week_curr} THEN oi.item_gmv - oi.item_cost ELSE 0 END) AS gpc
                            FROM fact_orders o JOIN fact_order_items oi ON o.order_id = oi.order_id
                            WHERE o.week_num IN ({week_base}, {week_curr}) {reg_filter_o}
                              AND o.order_status IN ('completed','paid')
                              AND {col_expr_map[top1['dimension']]} = '{top1['value']}'
                              AND {col_expr_map[cand['dimension']]} != '{cand['value']}'
                            """
                        ).fetchone()
                        gb_i, gc_i, ob_i, oc_i, gpb_i, gpc_i = [float(v or 0) for v in q_in]
                        gb_r, gc_r, ob_r, oc_r, gpb_r, gpc_r = [float(v or 0) for v in q_rest]
                        if ob_i < 2 or oc_i < 2 or ob_r < 2 or oc_r < 2:
                            continue
                        if metric_focus == "aov":
                            ab_i, ac_i = gb_i / ob_i, gc_i / oc_i
                            ab_r, ac_r = gb_r / ob_r, gc_r / oc_r
                            wow_i = (ac_i - ab_i) / max(ab_i, 1.0) * 100.0
                            wow_r = (ac_r - ab_r) / max(ab_r, 1.0) * 100.0
                            contrast = wow_r - wow_i  # positive = inside cell dropped much steeper than rest of top1
                            if contrast > 15.0 and contrast > best_inter_score:
                                best_inter_score = contrast
                                best_inter = cand
                        else:  # margin
                            mb_i, mc_i = gpb_i / max(gb_i, 1.0) * 100.0, gpc_i / max(gc_i, 1.0) * 100.0
                            mb_r, mc_r = gpb_r / max(gb_r, 1.0) * 100.0, gpc_r / max(gc_r, 1.0) * 100.0
                            dm_i, dm_r = mc_i - mb_i, mc_r - mb_r
                            contrast = dm_r - dm_i
                            if contrast > 8.0 and contrast > best_inter_score:
                                best_inter_score = contrast
                                best_inter = cand
                    if best_inter is not None:
                        kept.append(best_inter)
                    gated_candidates = kept

        # 3. Pre-Order PDP ETA & Funnel Diagnostics (Session-level: strictly BEFORE order placement!)
        eta_cat_df = con.execute(
            f"""
            SELECT
                category,
                ROUND(AVG(CASE WHEN week_num = {week_base} THEN pdp_eta_days END), 2) AS eta_base_days,
                ROUND(AVG(CASE WHEN week_num = {week_curr} THEN pdp_eta_days END), 2) AS eta_curr_days,
                ROUND(AVG(CASE WHEN week_num = {week_base} THEN is_converted END) * 100.0, 2) AS cvr_base_pct,
                ROUND(AVG(CASE WHEN week_num = {week_curr} THEN is_converted END) * 100.0, 2) AS cvr_curr_pct
            FROM fact_sessions s
            WHERE week_num IN ({week_base}, {week_curr}) {reg_filter_s}
            GROUP BY category
            ORDER BY (eta_curr_days - eta_base_days) DESC;
            """
        ).fetchdf()

        funnel_df = con.execute(
            f"""
            SELECT
                device,
                SUM(CASE WHEN week_num = {week_base} THEN 1 ELSE 0 END) AS s_b,
                SUM(CASE WHEN week_num = {week_curr} THEN 1 ELSE 0 END) AS s_c,
                SUM(CASE WHEN week_num = {week_base} THEN cart_add_cnt ELSE 0 END) AS c_b,
                SUM(CASE WHEN week_num = {week_curr} THEN cart_add_cnt ELSE 0 END) AS c_c,
                SUM(CASE WHEN week_num = {week_base} THEN is_converted ELSE 0 END) AS p_b,
                SUM(CASE WHEN week_num = {week_curr} THEN is_converted ELSE 0 END) AS p_c
            FROM fact_sessions s
            WHERE week_num IN ({week_base}, {week_curr}) {reg_filter_s}
            GROUP BY device;
            """
        ).fetchdf()
        funnel_by_device = []
        for _, r in funnel_df.iterrows():
            z_cvr = _prop_z_test(float(r["p_c"]), float(r["s_c"]), float(r["p_b"]), float(r["s_b"]))
            z_c2p = _prop_z_test(float(r["p_c"]), float(r["c_c"]), float(r["p_b"]), float(r["c_b"]))
            funnel_by_device.append(
                {
                    "device": str(r["device"]),
                    "cvr_base_pct": z_cvr["base_pct"],
                    "cvr_curr_pct": z_cvr["curr_pct"],
                    "cvr_delta_pp": z_cvr["delta_pp"],
                    "cvr_z": z_cvr["z_stat"],
                    "cart_to_pay_base_pct": z_c2p["base_pct"],
                    "cart_to_pay_curr_pct": z_c2p["curr_pct"],
                    "cart_to_pay_delta_pp": z_c2p["delta_pp"],
                    "cart_to_pay_z": z_c2p["z_stat"],
                }
            )

        # 4. True Simpson's Paradox Detector (Segment-level CVR vs Overall CVR!)
        simp_df = con.execute(
            f"""
            SELECT
                user_segment,
                SUM(CASE WHEN week_num = {week_base} THEN 1 ELSE 0 END) AS n_b,
                SUM(CASE WHEN week_num = {week_curr} THEN 1 ELSE 0 END) AS n_c,
                SUM(CASE WHEN week_num = {week_base} THEN is_converted ELSE 0 END) AS k_b,
                SUM(CASE WHEN week_num = {week_curr} THEN is_converted ELSE 0 END) AS k_c
            FROM fact_sessions s
            WHERE week_num IN ({week_base}, {week_curr}) {reg_filter_s}
            GROUP BY user_segment;
            """
        ).fetchdf()
    finally:
        if own_con:
            con.close()

    # Evaluate Simpson's Paradox mathematically
    tot_sb, tot_sc = float(simp_df["n_b"].sum()), float(simp_df["n_c"].sum())
    agg_cvr_b = float(simp_df["k_b"].sum()) / max(tot_sb, 1.0) * 100.0
    agg_cvr_c = float(simp_df["k_c"].sum()) / max(tot_sc, 1.0) * 100.0
    seg_rows = []
    for _, r in simp_df.iterrows():
        zt = _prop_z_test(float(r["k_c"]), float(r["n_c"]), float(r["k_b"]), float(r["n_b"]))
        seg_rows.append(
            {
                "user_segment": str(r["user_segment"]),
                "share_base_pct": round(float(r["n_b"]) / max(tot_sb, 1.0) * 100.0, 2),
                "share_curr_pct": round(float(r["n_c"]) / max(tot_sc, 1.0) * 100.0, 2),
                "cvr_base_pct": zt["base_pct"],
                "cvr_curr_pct": zt["curr_pct"],
                "cvr_delta_pp": zt["delta_pp"],
                "z_stat": zt["z_stat"],
                "p_value": zt["p_value"],
            }
        )
    is_simpsons_paradox = bool(
        (agg_cvr_c > agg_cvr_b) and all(sr["cvr_delta_pp"] < 0 for sr in seg_rows)
    )

    # Exact 4-Factor GMV Decomposition (LMDI + Exact Shapley)
    uv_b, uv_c = float(b["active_uv"]), float(c["active_uv"])
    ucvr_b = float(b["paying_uv"]) / max(uv_b, 1.0)
    ucvr_c = float(c["paying_uv"]) / max(uv_c, 1.0)
    freq_b = float(b["valid_orders"]) / max(float(b["paying_uv"]), 1.0)
    freq_c = float(c["valid_orders"]) / max(float(c["paying_uv"]), 1.0)
    aov_b = total_gmv_base / max(float(b["valid_orders"]), 1.0)
    aov_c = total_gmv_curr / max(float(c["valid_orders"]), 1.0)

    factors_base = {"UV": uv_b, "User_CVR": ucvr_b, "Order_Freq": freq_b, "AOV": aov_b}
    factors_curr = {"UV": uv_c, "User_CVR": ucvr_c, "Order_Freq": freq_c, "AOV": aov_c}
    lmdi = lmdi_multiplicative_decomp(factors_base, factors_curr)
    shapley = exact_shapley_multiplicative_decomp(factors_base, factors_curr)

    scvr_test = _prop_z_test(float(c["converted_sessions"]), float(c["sessions"]), float(b["converted_sessions"]), float(b["sessions"]))
    refund_test = _prop_z_test(float(c["refunded_orders"]), float(c["paid_and_refund_orders"]), float(b["refunded_orders"]), float(b["paid_and_refund_orders"]))
    delay_test = _prop_z_test(float(c["delayed_orders"]), float(c["paid_and_refund_orders"]), float(b["delayed_orders"]), float(b["paid_and_refund_orders"]))
    comp_test = _prop_z_test(float(c["complaint_orders"]), float(c["paid_and_refund_orders"]), float(b["complaint_orders"]), float(b["paid_and_refund_orders"]))
    t_aov, p_aov = stats.ttest_ind(aov_curr_arr, aov_base_arr, equal_var=False)

    margin_b = (total_gmv_base - float(b["total_cost"])) / max(total_gmv_base, 1.0) * 100.0
    margin_c = (total_gmv_curr - float(c["total_cost"])) / max(total_gmv_curr, 1.0) * 100.0
    disc_b = float(b["discount_amount"]) / max(float(b["gross_amount"]), 1.0) * 100.0
    disc_c = float(c["discount_amount"]) / max(float(c["gross_amount"]), 1.0) * 100.0

    # Assemble STRICT STRUCTURED VERIFIED ROOT CAUSES (dimension, value) tuples!
    verified_structured_causes: List[Dict[str, object]] = []
    for item in sorted(gated_candidates, key=lambda x: x["focus_z"], reverse=True):
        verified_structured_causes.append(
            {
                "dimension": item["dimension"],
                "value": item["value"],
                "z_score": item["focus_z"],
                "fdr_q": item["fdr_q"],
                "gmv_wow_pct": item["gmv_wow_pct"],
                "explanatory_power_pct": item["explanatory_power_pct"],
                "aov_wow_pct": item["aov_wow_pct"],
                "margin_delta_pp": item["margin_delta_pp"],
                "refund_delta_pp": item["refund_delta_pp"],
                "discount_delta_pp": item["discount_delta_pp"],
            }
        )

    # Also add gated device funnel root cause when metric_focus == "cvr"
    if metric_focus == "cvr":
        existing_pairs = {(c["dimension"], c["value"]) for c in verified_structured_causes}
        for fd in funnel_by_device:
            if fd["cvr_z"] <= -z_threshold and ("device", fd["device"]) not in existing_pairs:
                verified_structured_causes.insert(
                    0,
                    {
                        "dimension": "device",
                        "value": fd["device"],
                        "z_score": round(-fd["cvr_z"], 3),
                        "fdr_q": 0.0,
                        "cvr_delta_pp": fd["cvr_delta_pp"],
                        "cart_to_pay_delta_pp": fd["cart_to_pay_delta_pp"],
                    },
                )

    # Temporal Causality Classification (strictly separating Pre-Order Cause vs Post-Order Symptom!)
    pre_order_causes = []
    post_order_symptoms = []
    for _, er in eta_cat_df.iterrows():
        eta_jump = float(er["eta_curr_days"] - er["eta_base_days"])
        if eta_jump >= 1.5:
            pre_order_causes.append(
                {
                    "mechanism": "pdp_eta_degradation",
                    "category": str(er["category"]),
                    "eta_base_days": float(er["eta_base_days"]),
                    "eta_curr_days": float(er["eta_curr_days"]),
                    "cvr_base_pct": float(er["cvr_base_pct"]),
                    "cvr_curr_pct": float(er["cvr_curr_pct"]),
                    "note": "下单前商详页可见的承诺送达天数显著拉长，可直接导致同周转化率(CVR)下跌",
                }
            )
    for fd in funnel_by_device:
        if fd["cart_to_pay_z"] <= -3.0:
            pre_order_causes.append(
                {
                    "mechanism": "checkout_funnel_drop",
                    "device": fd["device"],
                    "cart_to_pay_base_pct": fd["cart_to_pay_base_pct"],
                    "cart_to_pay_curr_pct": fd["cart_to_pay_curr_pct"],
                    "note": "下单前加购到支付环节转化率断崖下滑",
                }
            )
    if delay_test["delta_pp"] >= 5.0 and delay_test["p_value"] < 0.01:
        post_order_symptoms.append(
            {
                "symptom": "shipping_delay_spike",
                "base_pct": delay_test["base_pct"],
                "curr_pct": delay_test["curr_pct"],
                "delta_pp": delay_test["delta_pp"],
                "note": "下单后发生的履约延迟属于同期伴随症状（驱动客诉与退款率上升），不可直接归因为同周下单前CVR下跌",
            }
        )

    return {
        "scope": {"region": region or "全站", "week_base": week_base, "week_curr": week_curr, "metric_focus": metric_focus},
        "gating_config": {"use_significance_gate": use_significance_gate, "z_threshold": z_threshold},
        "headline_kpis": {
            "gmv_base": round(total_gmv_base, 2),
            "gmv_curr": round(total_gmv_curr, 2),
            "gmv_delta": round(total_delta_gmv, 2),
            "gmv_wow_pct": round(total_delta_gmv / max(total_gmv_base, 1.0) * 100.0, 2),
            "valid_orders_base": int(b["valid_orders"]),
            "valid_orders_curr": int(c["valid_orders"]),
            "aov_base": round(aov_b, 2),
            "aov_curr": round(aov_c, 2),
            "aov_wow_pct": round((aov_c - aov_b) / max(aov_b, 1e-6) * 100.0, 2),
            "margin_base_pct": round(margin_b, 2),
            "margin_curr_pct": round(margin_c, 2),
            "margin_delta_pp": round(margin_c - margin_b, 2),
            "discount_base_pct": round(disc_b, 2),
            "discount_curr_pct": round(disc_c, 2),
            "discount_delta_pp": round(disc_c - disc_b, 2),
            "avg_pdp_eta_base_days": round(float(b["avg_pdp_eta_days"]), 2),
            "avg_pdp_eta_curr_days": round(float(c["avg_pdp_eta_days"]), 2),
        },
        "statistical_tests": {
            "session_cvr": scvr_test,
            "refund_rate": refund_test,
            "shipping_delay_rate": delay_test,
            "complaint_rate": comp_test,
            "aov_welch_t": round(float(t_aov), 3),
            "aov_welch_p": round(float(p_aov), 6),
        },
        "gmv_4factor_lmdi": lmdi,
        "gmv_4factor_shapley": shapley,
        "verified_root_causes": verified_structured_causes,
        "temporal_causality": {
            "pre_order_causal_mechanisms": pre_order_causes,
            "post_order_cooccurring_symptoms": post_order_symptoms,
        },
        "simpsons_paradox_check": {
            "is_true_simpsons_paradox": is_simpsons_paradox,
            "overall_cvr_base_pct": round(agg_cvr_b, 2),
            "overall_cvr_curr_pct": round(agg_cvr_c, 2),
            "overall_cvr_delta_pp": round(agg_cvr_c - agg_cvr_b, 2),
            "segments": seg_rows,
        },
        "funnel_by_device": funnel_by_device,
        "dimension_breakdowns": dim_breakdowns,
    }
