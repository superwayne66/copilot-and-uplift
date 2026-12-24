"""Act IV check: how much of the gain needs machine learning?

Compares the uplift model + budget solver with lookup tables. A table holds the average GMV and redemption
rate per segment and coupon in the training 80%, and goes through the same budget solver. Every policy is
scored by the simulator's true expected profit on the held-out 20%, over six simulator draws and splits.

The simulator writes its coupon effects mainly in terms of recency and past spend
(data_loader.build_multitier_coupon_dataset), which favours tables built on those two columns.
The ranking on real coupon data may differ.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .data_loader import build_multitier_coupon_dataset, prepare_model_matrix
from .optimizer import solve_lagrangian_dual
from .uplift_models import MultiArmDRLearner

COUPONS = (5, 10, 20)
FACE_VALUE = np.array([0.0, 5.0, 10.0, 20.0])
CONTACT_COST = np.array([0.0, 0.3, 0.3, 0.3])


def true_monthly_profit(test: pd.DataFrame, arms: np.ndarray, gross_margin: float, monthly_users: int) -> float:
    """Expected monthly profit (RMB million) of an assignment, from the simulator's own parameters."""
    inc_gmv = np.column_stack([np.zeros(len(test)), test[[f"oracle_cate_gmv_{v}" for v in COUPONS]].to_numpy()])
    cost = CONTACT_COST + test[[f"oracle_p_{v}" for v in (0, *COUPONS)]].to_numpy() * FACE_VALUE
    cost[:, 0] = 0.0
    profit = (gross_margin * inc_gmv - cost)[np.arange(len(test)), arms].sum()
    return float(profit * monthly_users / len(test) / 1e6)


def lookup_table_estimates(train: pd.DataFrame, test: pd.DataFrame, keys: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    """Extra GMV and redemption rate per test user and coupon, read from segment averages in the training data."""
    cell = lambda d: d[keys].astype(str).agg("|".join, axis=1)  # noqa: E731
    means = train.assign(cell=cell(train)).groupby(["cell", "coupon_arm"])[["gmv", "conversion"]].mean().unstack()
    overall = train.groupby("coupon_arm")[["gmv", "conversion"]].mean()
    gmv = means["gmv"].reindex(cell(test)).fillna(overall["gmv"]).to_numpy()
    redeem = means["conversion"].reindex(cell(test)).fillna(overall["conversion"]).to_numpy()
    inc_gmv = gmv - gmv[:, [0]]
    # Users in a cell are identical, so a cell at the budget line would be all or nothing. A tiny jitter splits it.
    return inc_gmv * (1.0 + 1e-4 * np.random.default_rng(0).random((len(test), 1))), redeem


def lookup_table_policy(
    train: pd.DataFrame, test: pd.DataFrame, keys: List[str], budget: float, gross_margin: float
) -> np.ndarray:
    """Coupon per test user from segment averages in the training data. No model."""
    inc_gmv, redeem = lookup_table_estimates(train, test, keys)
    cost = CONTACT_COST + redeem * FACE_VALUE
    cost[:, 0] = 0.0
    return solve_lagrangian_dual(inc_gmv, cost, budget, gross_margin)[0]


def _with_bands(train: pd.DataFrame, test: pd.DataFrame) -> None:
    """Add recency and spend bands in place. Quartile edges come from the training rows."""
    for name, col in (("recency_quartile", "recency_months"), ("spend_quartile", "history_spend")):
        edges = np.unique(train[col].quantile([0.25, 0.5, 0.75]).to_numpy())
        for d in (train, test):
            d[name] = np.searchsorted(edges, d[col].to_numpy(), side="left")
    for d in (train, test):
        d["recency_3m_band"] = np.ceil(d["recency_months"] / 3).astype(int)


def add_simulator_truth(out: pd.DataFrame, train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Columns for the dashboard's budget simulator: the recency x spend quartile table and the true effects."""
    train, test = train.reset_index(drop=True), test.reset_index(drop=True)
    _with_bands(train, test)
    inc_gmv, redeem = lookup_table_estimates(train, test, ["recency_quartile", "spend_quartile"])
    out = out.reset_index(drop=True)
    for k, v in enumerate((0, *COUPONS)):
        if v:
            out[f"table_cate_gmv_{v}"] = np.round(inc_gmv[:, k], 4)
            out[f"true_cate_gmv_{v}"] = np.round(test[f"oracle_cate_gmv_{v}"], 4)
        out[f"table_conv_{v}"] = np.round(redeem[:, k], 5)
        out[f"true_conv_{v}"] = np.round(test[f"oracle_p_{v}"], 5)
    return out


def run_lookup_table_benchmark(
    df: pd.DataFrame,
    n_splits: int = 6,
    gross_margin: float = 0.32,
    monthly_budget_rmb: float = 10_000_000.0,
    monthly_users: int = 4_000_000,
) -> Dict[str, object]:
    """df: the Hillstrom feature table. Split 0 is the split used in the rest of Act IV."""
    X, _ = prepare_model_matrix(df)
    strat = df["treatment_arm"].astype(str) + "_" + df["conversion"].astype(str)
    tables = {
        "Table: RFM segment": ["rfm_segment"],
        "Table: recency quartile x spend quartile": ["recency_quartile", "spend_quartile"],
        "Table: 3-month recency band x spend quartile": ["recency_3m_band", "spend_quartile"],
    }
    profit: Dict[str, List[float]] = {}
    cells: Dict[str, int] = {}
    for s in range(n_splits):
        tr_idx, te_idx = train_test_split(df.index.to_numpy(), test_size=0.20, random_state=42 + s, stratify=strat)
        sim = build_multitier_coupon_dataset(df, seed=2026 + s)
        train, test = sim.loc[tr_idx].reset_index(drop=True), sim.loc[te_idx].reset_index(drop=True)
        _with_bands(train, test)
        budget = monthly_budget_rmb * len(test) / monthly_users

        arms = {
            "Everyone, 5 RMB": np.ones(len(test), dtype=int),
            "Everyone except Champions, 5 RMB": np.where(test["rfm_segment"] == "Champions", 0, 1),
        }
        for name, keys in tables.items():
            arms[name] = lookup_table_policy(train, test, keys, budget, gross_margin)
            cells[name] = train.groupby(keys).ngroups

        X_tr, X_te = X.loc[tr_idx].reset_index(drop=True), X.loc[te_idx].reset_index(drop=True)
        a, gmv, conv = (train[c].to_numpy() for c in ("coupon_arm", "gmv", "conversion"))
        inc = MultiArmDRLearner([1, 2, 3], is_binary=False, seed=100).fit(X_tr, a.astype(int), gmv.astype(float)).predict(X_te).cate_matrix
        redeem = MultiArmDRLearner([1, 2, 3], is_binary=True, seed=202).fit(X_tr, a.astype(int), conv.astype(float)).predict(X_te).arm_mu_matrix
        cost = CONTACT_COST + redeem * FACE_VALUE
        cost[:, 0] = 0.0
        zeros = np.zeros(len(test))
        arms["Uplift model (DR-Learner)"] = solve_lagrangian_dual(np.column_stack([zeros, inc]), cost, budget, gross_margin)[0]

        true_inc = np.column_stack([zeros, test[[f"oracle_cate_gmv_{v}" for v in COUPONS]].to_numpy()])
        true_cost = CONTACT_COST + test[[f"oracle_p_{v}" for v in (0, *COUPONS)]].to_numpy() * FACE_VALUE
        true_cost[:, 0] = 0.0
        arms["Simulator optimum"] = solve_lagrangian_dual(true_inc, true_cost, budget, gross_margin)[0]

        for name, assigned in arms.items():
            profit.setdefault(name, []).append(true_monthly_profit(test, assigned, gross_margin, monthly_users))

    model = float(np.mean(profit["Uplift model (DR-Learner)"]))
    return {
        "n_splits": n_splits,
        "metric": "simulator-true monthly profit, RMB million, held-out 20%",
        "policies": [
            {
                "policy": name,
                "n_cells": cells.get(name),
                "mean_profit_rmb_m": round(float(np.mean(v)), 2),
                "pct_of_uplift_model": round(100.0 * float(np.mean(v)) / model, 1),
                "splits_beating_uplift_model": int(np.sum(np.array(v) > np.array(profit["Uplift model (DR-Learner)"]))),
                "profit_by_split": [round(x, 2) for x in v],
            }
            for name, v in profit.items()
        ],
    }
