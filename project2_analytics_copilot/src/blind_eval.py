"""Blind tests of the attribution engine and the number checker. No LLM calls.

  1. run_blind_240_anomaly_and_40_null_eval: 240 random order-count drops (random week, region, 1-2 hidden
     slices, 40-80% of the slice's orders removed) and 40 untouched region-weeks, with and without the
     significance gate. Uses _fast_slice_attribution_from_df, a pandas copy of the engine's order-count gate:
     same z-test and FDR step, but no merchant dimension and no follow-up step that drops collateral slices.
  2. run_engine_check_by_metric: the engine itself, on all five metrics, on the same 40 clean region-weeks and on
     random injections into each metric.
  3. run_verifier_adversarial_audit: what the number checker lets through - random percentages at different
     precisions, statements with the direction reversed, and statements quoting another metric's number.
  4. run_corrupted_report_check: the same question on real model output - change one figure or one direction
     word in a saved report and see whether the checker notices.
  3 and 4 are also run with the project's first rule ("any number in the evidence within 2.5%") as a baseline.

All data is simulated by warehouse_builder.py, so these numbers describe the engine on that simulator.
"""
from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from .attribution_engine import run_period_attribution
from .verifier import extract_claims, verify_numerical_accuracy
from .warehouse_builder import DB_PATH


def _fast_slice_attribution_from_df(
    merged_orders: pd.DataFrame,
    wb: int,
    wc: int,
    reg: str,
    dims: List[str],
    use_gate: bool,
    z_min: float = 3.0,
) -> Dict[str, str]:
    """Fast equivalent of attribution_engine's Leave-One-Out Z-Test + BH-FDR gating for 280 blind runs."""
    sub = merged_orders[
        (merged_orders["region"] == reg)
        & (merged_orders["week_num"].isin([wb, wc]))
        & (merged_orders["order_status"].isin(["completed", "paid"]))
    ]
    out: Dict[str, str] = {}
    for d in dims:
        t = sub.groupby([d, "week_num"]).size().unstack(fill_value=0).reindex(columns=[wb, wc], fill_value=0)
        tot = t.sum()
        if tot[wb] == 0:
            continue
        vals = list(t.index)
        z_list = []
        p_list = []
        for v in vals:
            ob, oc = float(t.loc[v, wb]), float(t.loc[v, wc])
            ratio = (float(tot[wc]) - oc) / max(float(tot[wb]) - ob, 1.0)
            exp_c = ob * ratio
            z = (oc - exp_c) / np.sqrt(max(exp_c + ob * (ratio ** 2), 1.0))
            z_list.append(z)
            p_list.append(float(2.0 * (1.0 - stats.norm.cdf(abs(z)))))

        if not use_gate:
            # Ungated: always picks most negative delta/z per dimension (causes 40/40 null FPs!)
            best_i = int(np.argmin(z_list))
            out[d] = str(vals[best_i])
        else:
            _, q_vals, _, _ = multipletests(p_list, method="fdr_bh")
            best_i = int(np.argmin(z_list))
            if z_list[best_i] < -z_min and q_vals[best_i] < 0.05:
                out[d] = str(vals[best_i])
    return out


def run_blind_240_anomaly_and_40_null_eval(
    db_path: Path = DB_PATH,
    n_anomalies: int = 240,
    z_threshold: float = 3.0,
    seed: int = 20261222,
) -> Dict[str, object]:
    """Run 240 blind random anomalies + 40 clean null weeks comparing Ungated vs Gated engine."""
    con = duckdb.connect(str(db_path), read_only=True, config={"enable_external_access": "false"})
    try:
        O = con.execute("SELECT * FROM fact_orders WHERE week_num <= 9;").fetchdf()
        I = con.execute(
            "SELECT i.order_id, i.category FROM fact_order_items i "
            "JOIN fact_orders o ON i.order_id = o.order_id WHERE o.week_num <= 9;"
        ).fetchdf()
    finally:
        con.close()

    M = O.merge(I, on="order_id", how="inner")
    dims = ["category", "user_segment", "channel", "device"]
    regions = sorted(M["region"].unique().tolist())
    rng = np.random.default_rng(seed)

    # 1. 240 Blind Random Anomalies
    rows = []
    for _ in range(n_anomalies):
        wb = int(rng.integers(1, 9))
        wc = wb + 1
        reg = str(rng.choice(regions))
        n_causes = int(rng.integers(1, 3))
        chosen_dims = rng.choice(dims, size=n_causes, replace=False)
        true_cause = {str(d): str(rng.choice(sorted(M[d].unique()))) for d in chosen_dims}

        mask = (M["region"] == reg) & (M["week_num"] == wc) & (M["order_status"].isin(["completed", "paid"]))
        total_valid_wc = int(mask.sum())
        for d, v in true_cause.items():
            mask &= M[d] == v
        target_ids = M.loc[mask, "order_id"].to_numpy()
        drop_n = int(len(target_ids) * rng.uniform(0.40, 0.80)) if len(target_ids) > 0 else 0
        drop_set = set(rng.choice(target_ids, size=drop_n, replace=False)) if drop_n > 0 else set()

        m_shocked = M[M["week_num"].isin([wb, wc]) & (~M["order_id"].isin(drop_set))]
        shock_size = drop_n / max(total_valid_wc, 1)

        for tag, use_gate in [("Ungated_Baseline", False), ("Statistically_Gated_FDR", True)]:
            pred = _fast_slice_attribution_from_df(m_shocked, wb, wc, reg, dims, use_gate=use_gate, z_min=z_threshold)
            hits = sum(1 for d, v in true_cause.items() if pred.get(d) == v)
            rows.append(
                {
                    "engine": tag,
                    "shock_size": shock_size,
                    "n_true": len(true_cause),
                    "n_hit": hits,
                    "n_named": len(pred),
                }
            )

    R = pd.DataFrame(rows)
    R["size_bin"] = pd.cut(R["shock_size"], bins=[-1, 0.03, 0.08, 1.0], labels=["<3%", "3%-8%", ">8%"])

    # 2. 40 Clean Null Weeks (8 transitions x 5 regions, ZERO injected anomalies!)
    null_fp = {"Ungated_Baseline": 0, "Statistically_Gated_FDR": 0}
    null_total_named = {"Ungated_Baseline": 0, "Statistically_Gated_FDR": 0}
    n_null_weeks = 0
    for wb in range(1, 9):
        for reg in regions:
            n_null_weeks += 1
            m_clean = M[M["week_num"].isin([wb, wb + 1])]
            for tag, use_gate in [("Ungated_Baseline", False), ("Statistically_Gated_FDR", True)]:
                pred = _fast_slice_attribution_from_df(m_clean, wb, wb + 1, reg, dims, use_gate=use_gate, z_min=z_threshold)
                if len(pred) > 0:
                    null_fp[tag] += 1
                    null_total_named[tag] += len(pred)

    summary = {}
    for tag, grp in R.groupby("engine", sort=False):
        rec = float(grp["n_hit"].sum() / max(grp["n_true"].sum(), 1))
        prec = float(grp["n_hit"].sum() / max(grp["n_named"].sum(), 1))
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        by_bin = {}
        for bname, bg in grp.groupby("size_bin", observed=True):
            by_bin[str(bname)] = {
                "n_cases": int(len(bg)),
                "recall_pct": round(float(bg["n_hit"].sum() / max(bg["n_true"].sum(), 1) * 100.0), 2),
                "precision_pct": round(float(bg["n_hit"].sum() / max(bg["n_named"].sum(), 1) * 100.0), 2),
            }
        summary[tag] = {
            "overall_precision_pct": round(prec * 100.0, 2),
            "overall_recall_pct": round(rec * 100.0, 2),
            "overall_f1_pct": round(f1 * 100.0, 2),
            "recall_by_shock_size": by_bin,
            "null_week_false_positives": f"{null_fp[tag]}/{n_null_weeks}",
            "null_week_fpr_pct": round(null_fp[tag] / n_null_weeks * 100.0, 2),
            "null_week_spurious_causes_named": int(null_total_named[tag]),
        }

    return {
        "n_blind_anomalies": n_anomalies,
        "n_null_weeks": n_null_weeks,
        "z_threshold": z_threshold,
        "comparison": summary,
    }


def _inject_anomaly(
    orders: pd.DataFrame,
    items: pd.DataFrame,
    sessions: pd.DataFrame,
    metric: str,
    region: str,
    week: int,
    cause: Dict[str, str],
    rng: np.random.Generator,
    strength: Optional[float] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, float]:
    """Damage one metric inside one slice for one week. Returns the tables and the share of orders affected.

    strength: share of the slice that is hit (gmv, refund_rate, cvr), price cut (aov) or extra cost as a share of
    GMV (margin). Drawn at random when it is None.
    """
    o, i, s = orders.copy(), items.copy(), sessions.copy()
    draw = lambda lo, hi: rng.uniform(lo, hi) if strength is None else strength  # noqa: E731
    if metric == "cvr":
        m = (s["region"] == region) & (s["week_num"] == week) & (s["is_converted"] == 1)
        total = int(m.sum())
        for d, v in cause.items():
            m &= s[d] == v
        hit = rng.choice(s.index[m], int(m.sum() * draw(0.40, 0.80)), replace=False)
        s.loc[hit, "is_converted"] = 0
        return o, i, s, len(hit) / max(total, 1)

    m = (o["region"] == region) & (o["week_num"] == week) & o["order_status"].isin(["completed", "paid"])
    total = int(m.sum())
    cat = o["order_id"].map(i.drop_duplicates("order_id").set_index("order_id")["category"])
    for d, v in cause.items():
        m &= (cat if d == "category" else o[d]) == v
    ids = o.loc[m, "order_id"].to_numpy()
    share = len(ids) / max(total, 1)
    if metric == "gmv":  # orders disappear
        gone = rng.choice(ids, int(len(ids) * draw(0.40, 0.80)), replace=False)
        o, i, share = o[~o["order_id"].isin(gone)], i[~i["order_id"].isin(gone)], len(gone) / max(total, 1)
    elif metric == "aov":  # same orders, 30-60% cheaper
        f = 1.0 - strength if strength is not None else rng.uniform(0.40, 0.70)
        o.loc[o["order_id"].isin(ids), ["net_gmv", "gross_amount"]] *= f
        i.loc[i["order_id"].isin(ids), ["item_gmv", "item_cost"]] *= f
    elif metric == "margin":  # cost up by 12-28% of GMV
        hit = i["order_id"].isin(ids)
        i.loc[hit, "item_cost"] += draw(0.12, 0.28) * i.loc[hit, "item_gmv"]
    elif metric == "refund_rate":  # 15-40% of orders refunded
        back = rng.choice(ids, int(len(ids) * draw(0.15, 0.40)), replace=False)
        o.loc[o["order_id"].isin(back), "order_status"] = "refunded"
    return o, i, s, share


def load_clean_weeks(db_path: Path = DB_PATH) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Orders, order items and sessions of weeks 1-9, which contain no planted problem."""
    con = duckdb.connect(str(db_path), read_only=True, config={"enable_external_access": "false"})
    try:
        return (
            con.execute("SELECT * FROM fact_orders WHERE week_num <= 9").fetchdf(),
            con.execute("SELECT i.* FROM fact_order_items i JOIN fact_orders o USING (order_id) WHERE o.week_num <= 9").fetchdf(),
            con.execute("SELECT * FROM fact_sessions WHERE week_num <= 9").fetchdf(),
        )
    finally:
        con.close()


def _two_weeks(clean: Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame], week_base: int) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    orders, items, sessions = clean
    o = orders[orders["week_num"].isin([week_base, week_base + 1])]
    return o, items[items["order_id"].isin(o["order_id"])], sessions[sessions["week_num"].isin([week_base, week_base + 1])]


def _fill(mem: duckdb.DuckDBPyConnection, o: pd.DataFrame, i: pd.DataFrame, s: pd.DataFrame) -> None:
    for name, frame in (("fact_orders", o), ("fact_order_items", i), ("fact_sessions", s)):
        mem.register("_frame", frame)
        mem.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM _frame")
        mem.unregister("_frame")


def try_anomaly(
    clean: Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    metric: str,
    region: str,
    week: int,
    cause: Dict[str, str],
    strength: float,
    seed: int = 0,
) -> Dict[str, object]:
    """One anomaly of the reader's choice in a clean week, attributed with and without the gate. strength 0 changes nothing."""
    tables, share = _two_weeks(clean, week - 1), 0.0
    if strength > 0:
        *tables, share = _inject_anomaly(*tables, metric, region, week, cause, np.random.default_rng(seed), strength)
    mem = duckdb.connect()
    try:
        _fill(mem, *tables)
        gated, ungated = (
            run_period_attribution(week, week - 1, region=region, metric_focus=metric, con=mem, use_significance_gate=gate)
            for gate in (True, False)
        )
    finally:
        mem.close()
    return {
        "share_of_orders": float(share),
        "gated": [(c["dimension"], c["value"]) for c in gated["verified_root_causes"]],
        "ungated": [(c["dimension"], c["value"]) for c in ungated["verified_root_causes"]],
        "slices": [x for rows in gated["dimension_breakdowns"].values() for x in rows],
        "kpis": gated["headline_kpis"],
        "tests": gated["statistical_tests"],
    }


def run_engine_check_by_metric(
    db_path: Path = DB_PATH,
    n_anomalies: int = 240,
    seed: int = 7,
    metrics: Tuple[str, ...] = ("gmv", "aov", "margin", "refund_rate", "cvr"),
) -> Dict[str, object]:
    """run_period_attribution itself on clean and injected weeks 1-9, one metric at a time."""
    clean = load_clean_weeks(db_path)
    O, I, _ = clean
    regions = sorted(O["region"].unique())
    dims = ["category", "user_segment", "channel", "device"]
    values = {d: sorted((I if d == "category" else O)[d].unique()) for d in dims}
    parent = dict(I[["merchant_id", "category"]].drop_duplicates().to_numpy())
    mem = duckdb.connect()

    def named(metric: str, wb: int, region: str) -> List[Tuple[str, str]]:
        res = run_period_attribution(wb + 1, wb, region=region, metric_focus=metric, con=mem)
        return [(str(c["dimension"]), str(c["value"])) for c in res["verified_root_causes"]]

    out: Dict[str, Dict[str, object]] = {m: {"clean_weeks_flagged": 0} for m in metrics}
    n_clean = 0
    for wb in range(1, 9):
        _fill(mem, *_two_weeks(clean, wb))
        for reg in regions:
            n_clean += 1
            for m in metrics:
                out[m]["clean_weeks_flagged"] += bool(named(m, wb, reg))

    for m in metrics:
        rng = np.random.default_rng(seed)
        rows = []
        for _ in range(n_anomalies):
            wb, reg = int(rng.integers(1, 9)), str(rng.choice(regions))
            chosen = rng.choice(dims, size=int(rng.integers(1, 3)), replace=False)
            cause = {str(d): str(rng.choice(values[d])) for d in chosen}
            o, i, s, share = _inject_anomaly(*_two_weeks(clean, wb), m, reg, wb + 1, cause, rng)
            _fill(mem, o, i, s)
            pred = named(m, wb, reg)
            hits = sum(cause.get(d) == v for d, v in pred)
            # a merchant inside the damaged category really did drop, so it is neither a hit nor a miss
            inside = sum(d == "merchant_id" and parent.get(v) == cause.get("category") for d, v in pred)
            rows.append((share, len(cause), hits, len(pred) - inside))
        R = pd.DataFrame(rows, columns=["share", "n_true", "n_hit", "n_named"])
        big = R[R["share"] > 0.08]
        out[m].update(
            clean_weeks_total=n_clean,
            n_injected=n_anomalies,
            precision_pct=round(100.0 * R["n_hit"].sum() / max(R["n_named"].sum(), 1), 1),
            recall_pct=round(100.0 * R["n_hit"].sum() / R["n_true"].sum(), 1),
            n_injected_over_8pct=int(len(big)),
            recall_over_8pct_pct=round(100.0 * big["n_hit"].sum() / max(big["n_true"].sum(), 1), 1),
        )
    mem.close()
    return out


def _flat_bag_check(report_text: str, evidence_pool: Dict[str, object]) -> int:
    """The project's first number checker, kept as the baseline: a number passes when any number in the
    evidence, whatever its unit or sign, is within 2.5% (or 0.2). Returns how many numbers fail."""
    bag: List[float] = []

    def walk(obj: object) -> None:
        if isinstance(obj, dict):
            for v in obj.values():
                walk(v)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                walk(v)
        elif isinstance(obj, (int, float)) and not isinstance(obj, bool) and np.isfinite(obj):
            v = abs(float(obj))
            bag.append(v)
            if v >= 1000:
                bag.extend([v / 1e4, v / 1e3])
            if 0 < v < 1:
                bag.append(v * 100.0)

    walk({"sql_rows": evidence_pool.get("sql_rows"), "attribution": evidence_pool.get("attribution")})
    b = np.asarray(bag)
    tol = np.maximum(0.20, 0.025 * np.maximum(b, 1.0))
    return sum(not (np.abs(b - abs(c.value)) <= tol).any() for c in extract_claims(report_text))


def _current_check(report_text: str, evidence_pool: Dict[str, object]) -> int:
    res = verify_numerical_accuracy(report_text, evidence_pool)
    return int(res["total_claims"]) - int(res["verified_claims"])


CHECKERS = {"flat_bag": _flat_bag_check, "current": _current_check}

SCENARIOS = [
    ("ANOM_01_EC_GMV", 16, 15, "华东", "gmv"),
    ("ANOM_02_SC_AOV", 14, 13, "华南", "aov"),
    ("ANOM_03_NC_REFUND", 13, 12, "华北", "refund_rate"),
    ("ANOM_04_MINI_CVR", 12, 11, None, "cvr"),
    ("ANOM_05_SW_MARGIN", 11, 10, "西南", "margin"),
    ("ANOM_06_SIMPSON", 10, 9, None, "simpson"),
]


def run_verifier_adversarial_audit(db_path: Path = DB_PATH, n_random_claims: int = 400) -> Dict[str, object]:
    """What gets past the number checker, for the original flat-bag rule and the current one."""
    evidence = {name: run_period_attribution(wc, wb, reg, focus, db_path=db_path) for name, wc, wb, reg, focus in SCENARIOS}

    # 1. Invented percentages. The fewer digits written, the easier a chance match.
    random_accepted: Dict[str, Dict[str, float]] = {k: {} for k in CHECKERS}
    per_scenario = [{"scenario": name} for name in evidence]
    for decimals, label in ((2, "two_decimals"), (1, "one_decimal"), (0, "integer")):
        rng = random.Random(1)
        rates: Dict[str, List[float]] = {k: [] for k in CHECKERS}
        for row, attr in zip(per_scenario, evidence.values()):
            text = "；".join(f"{rng.uniform(0.0, 100.0):.{decimals}f}%" for _ in range(n_random_claims))
            n = len(extract_claims(text))
            for k, check in CHECKERS.items():
                rate = 100.0 * (1 - check(text, {"sql_rows": [], "attribution": attr}) / n)
                rates[k].append(rate)
                if decimals == 2:
                    row[f"{k}_accepted_pct"] = round(rate, 2)
        for k in CHECKERS:
            random_accepted[k][label] = round(float(np.mean(rates[k])), 1)

    # 2. True headline statements, the same with the direction reversed, and with another metric's number.
    tally = {k: {"true": 0, "reversed_direction": 0, "other_metric": 0} for k in CHECKERS}
    n_true = n_swapped = 0
    for attr in evidence.values():
        k_, t_ = attr["headline_kpis"], attr["statistical_tests"]
        moves = [
            ("GMV", k_["gmv_wow_pct"], "%"),
            ("客单价", k_["aov_wow_pct"], "%"),
            ("毛利率", k_["margin_delta_pp"], "个百分点"),
            ("折扣率", k_["discount_delta_pp"], "个百分点"),
            ("转化率", t_["session_cvr"]["delta_pp"], "个百分点"),
            ("退款率", t_["refund_rate"]["delta_pp"], "个百分点"),
        ]
        moves = [m for m in moves if abs(m[1]) >= 0.05]
        pool = {"sql_rows": [], "attribution": attr}
        for name, v, unit in moves:
            right, wrong = ("上升", "下降") if v > 0 else ("下降", "上升")
            n_true += 1
            for k, check in CHECKERS.items():
                tally[k]["true"] += check(f"{name}{right}{abs(v)}{unit}。", pool) == 0
                tally[k]["reversed_direction"] += check(f"{name}{wrong}{abs(v)}{unit}。", pool) == 0
            for other, v2, unit2 in moves:
                if other != name:
                    n_swapped += 1
                    for k, check in CHECKERS.items():
                        tally[k]["other_metric"] += check(f"{name}变化{abs(v2)}{unit2}。", pool) == 0

    totals = {"true": n_true, "reversed_direction": n_true, "other_metric": n_swapped}
    return {
        "n_random_percentages_per_scenario": n_random_claims,
        "random_pct_accepted_pct": random_accepted,
        "statements_accepted": {k: {t: f"{v}/{totals[t]}" for t, v in tally[k].items()} for k in CHECKERS},
        "legacy_flat_bag_far_pct": random_accepted["flat_bag"]["two_decimals"],
        "strict_typed_scoped_far_pct": random_accepted["current"]["two_decimals"],
        "per_scenario": per_scenario,
    }


_OPPOSITE = {
    "上涨": "下降", "上升": "下降", "增长": "下降", "提升": "下降", "增加": "减少",
    "下降": "上升", "下跌": "上涨", "减少": "增加", "降低": "升高", "下滑": "上升",
}  # fmt: skip


def run_corrupted_report_check(
    reports: List[Tuple[str, Dict[str, object]]],
    figures_per_report: int = 6,
    directions_per_report: int = 4,
    seed: int = 5,
) -> Dict[str, object]:
    """Damage saved model-written reports one place at a time and count how often the checker notices.

    reports: (report text, evidence pool the report was written from).
    """
    rng = random.Random(seed)
    n = {"changed_figure": 0, "reversed_direction": 0}
    noticed = {k: dict(n) for k in CHECKERS}
    for text, pool in reports:
        before = {k: check(text, pool) for k, check in CHECKERS.items()}
        prose_end = text.find("```") if "```" in text else len(text)

        def try_edit(kind: str, start: int, end: int, new: str) -> None:
            damaged = text[:start] + new + text[end:]
            n[kind] += 1
            for k, check in CHECKERS.items():
                noticed[k][kind] += check(damaged, pool) > before[k]

        figures = list(re.finditer(r"(?<![\w.])\d[\d,]*\.\d+(?=\s*(?:%|pp|个百分点|元|，|。|；|（|）|\)|、|→))", text[:prose_end]))
        for m in rng.sample(figures, min(figures_per_report, len(figures))):
            old = m.group(0).replace(",", "")
            new = f"{float(old) * rng.uniform(1.03, 1.60):.{len(old.split('.')[1])}f}"
            if float(new) != float(old):
                try_edit("changed_figure", m.start(), m.end(), new)

        words = list(re.finditer(rf"({'|'.join(_OPPOSITE)})(?=(?:了|约)?\s*\**\d+(?:\.\d+)?\s*(?:%|个百分点|pp))", text[:prose_end]))
        for m in rng.sample(words, min(directions_per_report, len(words))):
            try_edit("reversed_direction", m.start(), m.end(), _OPPOSITE[m.group(1)])

    return {
        "n_reports": len(reports),
        "noticed": {k: {kind: f"{v}/{n[kind]}" for kind, v in noticed[k].items()} for k in CHECKERS},
        "noticed_pct": {k: {kind: round(100.0 * v / max(n[kind], 1), 1) for kind, v in noticed[k].items()} for k in CHECKERS},
    }
