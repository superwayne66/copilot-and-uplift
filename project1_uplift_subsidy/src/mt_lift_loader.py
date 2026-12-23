"""Optional plug-and-play runner for Meituan MT-LIFT (5.54M real 5-arm food-delivery coupon RCT).
Usage: Download train.csv & test.csv from https://github.com/MTDJDSP/MT-LIFT (Baidu Drive pwd=06nb)
into project1_uplift_subsidy/data/raw/mt_lift/, then run:
    python -m project1_uplift_subsidy.src.mt_lift_loader
Note: MT-LIFT does not disclose coupon face values, so evaluation strictly reports conversion
uplift and click uplift (no fabricated profit margins).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import duckdb
import numpy as np

from .data_loader import PROJECT_DIR
from .evaluation import compare_policies_paired, evaluate_policy_snips
from .uplift_models import MultiArmDRLearner

MT_LIFT_DIR = PROJECT_DIR / "data" / "raw" / "mt_lift"


def run_mt_lift_if_available(data_dir: Path = MT_LIFT_DIR, sample_train: int = 400_000, sample_test: int = 200_000) -> Dict[str, object]:
    train_csv = data_dir / "train.csv"
    test_csv = data_dir / "test.csv"
    if not (train_csv.exists() and test_csv.exists()):
        return {
            "status": "not_downloaded",
            "instructions": (
                "Place official Meituan MT-LIFT train.csv and test.csv into "
                f"{data_dir} (source: https://github.com/MTDJDSP/MT-LIFT) and re-run."
            ),
        }

    con = duckdb.connect()
    try:
        df_tr = con.execute(
            f"SELECT * FROM read_csv_auto('{train_csv}') USING SAMPLE reservoir({sample_train} ROWS) REPEATABLE (42);"
        ).fetchdf()
        df_te = con.execute(
            f"SELECT * FROM read_csv_auto('{test_csv}') USING SAMPLE reservoir({sample_test} ROWS) REPEATABLE (42);"
        ).fetchdf()
    finally:
        con.close()

    feat_cols = [c for c in df_tr.columns if c.startswith("f")]
    X_tr, X_te = df_tr[feat_cols], df_te[feat_cols]
    arms_tr = df_tr["treatment"].to_numpy(dtype=int)
    arms_te = df_te["treatment"].to_numpy(dtype=int)
    y_tr = df_tr["conversion"].to_numpy(dtype=float)
    y_te = df_te["conversion"].to_numpy(dtype=float)

    active_arms = sorted([int(a) for a in np.unique(arms_tr) if a > 0])
    mdl = MultiArmDRLearner(active_arms, is_binary=True, seed=42).fit(X_tr, arms_tr, y_tr)
    pred = mdl.predict(X_te)

    # Optimal conversion arm vs best single blanket arm (no fabricated face values!)
    best_arm_idx = np.argmax(pred.cate_matrix, axis=1)
    chosen_ml = np.where(pred.cate_matrix[np.arange(len(X_te)), best_arm_idx] > 0, np.array(active_arms)[best_arm_idx], 0)
    arm_props = {int(k): float(np.mean(arms_te == k)) for k in np.unique(arms_te)}
    zero_cost = np.zeros(len(X_te), dtype=float)

    ev_ml, if_ml = evaluate_policy_snips(chosen_ml, arms_te, y_te, zero_cost, arm_props, outcome_scale=100.0)
    best_single_arm = max(active_arms, key=lambda a: float(y_te[arms_te == a].mean()))
    ev_single, if_single = evaluate_policy_snips(
        np.full(len(X_te), best_single_arm, dtype=int), arms_te, y_te, zero_cost, arm_props, outcome_scale=100.0
    )
    pair = compare_policies_paired(ev_ml["inc_net_per_user"], if_ml, ev_single["inc_net_per_user"], if_single)
    return {
        "status": "completed",
        "train_n": len(df_tr),
        "test_n": len(df_te),
        "active_arms": active_arms,
        "ml_multi_arm_inc_conv_per_100": ev_ml,
        "best_single_arm_inc_conv_per_100": ev_single,
        "ml_minus_single_arm_paired": pair,
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run_mt_lift_if_available(), ensure_ascii=False, indent=2))
