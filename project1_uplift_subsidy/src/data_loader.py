"""Data loading, DuckDB relational warehouse construction, SQL data quality checks,
and Track B semi-synthetic multi-tier coupon calibration (5/10/20 RMB).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import duckdb
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_CSV_PATH = PROJECT_DIR / "data" / "raw" / "hillstrom.csv"
WAREHOUSE_PATH = PROJECT_DIR / "data" / "uplift_warehouse.duckdb"
SQL_PATH = PROJECT_DIR / "sql" / "build_warehouse.sql"


def build_warehouse(
    raw_csv_path: Path = RAW_CSV_PATH,
    db_path: Path = WAREHOUSE_PATH,
    sql_path: Path = SQL_PATH,
) -> Dict[str, object]:
    """Build normalized DuckDB warehouse from the real Hillstrom RCT CSV and run SQL DQ checks."""
    if not raw_csv_path.exists():
        raise FileNotFoundError(
            f"Raw Hillstrom dataset not found at {raw_csv_path}. "
            "Please download Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv."
        )

    db_path.parent.mkdir(parents=True, exist_ok=True)
    sql_script = sql_path.read_text(encoding="utf-8").replace(
        "__RAW_CSV_PATH__", str(raw_csv_path.resolve())
    )

    con = duckdb.connect(str(db_path))
    try:
        con.execute(sql_script)

        # Data quality audit queries
        dq_query = """
        SELECT
            COUNT(*) AS total_rows,
            COUNT(DISTINCT user_id) AS distinct_users,
            SUM(CASE WHEN recency_months IS NULL OR history_spend IS NULL OR segment_name IS NULL THEN 1 ELSE 0 END) AS null_key_fields,
            SUM(CASE WHEN spend < 0 THEN 1 ELSE 0 END) AS negative_spend_rows,
            SUM(CASE WHEN conversion = 1 AND visit = 0 THEN 1 ELSE 0 END) AS conversion_without_visit,
            SUM(CASE WHEN conversion = 0 AND spend > 0 THEN 1 ELSE 0 END) AS spend_without_conversion,
            SUM(CASE WHEN conversion = 1 AND spend <= 0 THEN 1 ELSE 0 END) AS conversion_zero_spend,
            SUM(CASE WHEN zip_code = 'Surburban' THEN 1 ELSE 0 END) AS uncleaned_typo_rows
        FROM v_user_uplift_features;
        """
        dq_row = con.execute(dq_query).fetchdf().iloc[0].to_dict()

        arm_counts = (
            con.execute(
                """
                SELECT
                    treatment_arm,
                    segment_name,
                    COUNT(*) AS n_users,
                    ROUND(AVG(visit) * 100, 3) AS visit_rate_pct,
                    ROUND(AVG(conversion) * 100, 3) AS cvr_pct,
                    ROUND(AVG(spend), 4) AS avg_spend_per_user,
                    ROUND(AVG(CASE WHEN conversion = 1 THEN spend END), 2) AS aov
                FROM v_user_uplift_features
                GROUP BY treatment_arm, segment_name
                ORDER BY treatment_arm;
                """
            )
            .fetchdf()
            .to_dict(orient="records")
        )
    finally:
        con.close()

    assert dq_row["total_rows"] == 64000, f"Expected 64,000 rows, got {dq_row['total_rows']}"
    assert dq_row["distinct_users"] == 64000, "Duplicate user_id detected"
    assert dq_row["null_key_fields"] == 0, "Null key fields detected"
    assert dq_row["negative_spend_rows"] == 0, "Negative spend detected"
    assert dq_row["conversion_without_visit"] == 0, "Logical violation: conversion without visit"
    assert dq_row["uncleaned_typo_rows"] == 0, "Failed to clean Surburban typo"

    return {
        "db_path": db_path.name,
        "data_quality": {k: int(v) for k, v in dq_row.items()},
        "arm_summary": arm_counts,
    }


def load_feature_wide_table(db_path: Path = WAREHOUSE_PATH) -> pd.DataFrame:
    """Query the SQL-engineered wide feature table from DuckDB."""
    if not db_path.exists():
        build_warehouse(db_path=db_path)
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        df = con.execute("SELECT * FROM v_user_uplift_features ORDER BY user_id;").fetchdf()
    finally:
        con.close()
    return df


def prepare_model_matrix(df: pd.DataFrame) -> Tuple[pd.DataFrame, list[str]]:
    """Create leak-free pre-treatment modeling features X from the wide table."""
    feature_df = pd.DataFrame(index=df.index)
    feature_df["recency_months"] = df["recency_months"].astype(float)
    feature_df["history_spend"] = df["history_spend"].astype(float)
    feature_df["log_history_spend"] = df["log_history_spend"].astype(float)
    feature_df["spend_velocity"] = df["spend_velocity"].astype(float)
    feature_df["relative_spend_vs_peer"] = df["relative_spend_vs_peer"].astype(float)
    feature_df["bought_mens_hist"] = df["bought_mens_hist"].astype(float)
    feature_df["bought_womens_hist"] = df["bought_womens_hist"].astype(float)
    feature_df["category_breadth"] = df["category_breadth"].astype(float)
    feature_df["newbie"] = df["newbie"].astype(float)
    feature_df["history_pct_rank"] = df["history_pct_rank"].astype(float)

    # One-hot encode categorical pre-treatment attributes cleanly
    for col in ["zip_code", "channel", "category_affinity"]:
        dummies = pd.get_dummies(df[col], prefix=col, drop_first=False, dtype=float)
        feature_df = pd.concat([feature_df, dummies], axis=1)

    feature_names = list(feature_df.columns)
    return feature_df, feature_names


def build_multitier_coupon_dataset(
    df_real: pd.DataFrame,
    seed: int = 2026,
) -> pd.DataFrame:
    """Track B (Explicitly Labeled Semi-Synthetic Multi-Tier Calibration):
    Uses the 64,000 REAL Hillstrom user covariates to calibrate a 4-arm randomized
    coupon experiment: {0: Control (0元), 1: 5元券, 2: 10元券, 3: 20元券}.

    Why Track B exists alongside Track A (100% Real Hillstrom RCT):
    - Public RCT datasets (Hillstrom / Criteo) do not include multi-denomination coupons.
    - Track B preserves the real covariate distribution while modeling realistic economic
      mechanisms: Sure Things, Persuadables with diminishing marginal elasticity,
      Lost Causes, and Sleeping Dogs — allowing exact MILP multi-tier optimization
      under a ¥10M monthly platform budget AND Oracle benchmark verification.
    """
    rng = np.random.default_rng(seed)
    n = len(df_real)

    # Standardized covariates from real Hillstrom users
    rec = df_real["recency_months"].to_numpy(dtype=float)
    log_hist = df_real["log_history_spend"].to_numpy(dtype=float)
    hist_z = (log_hist - log_hist.mean()) / log_hist.std()
    rec_z = (rec - rec.mean()) / rec.std()
    newbie = df_real["newbie"].to_numpy(dtype=float)
    multi_ch = (df_real["channel"] == "Multichannel").to_numpy(dtype=float)
    web_ch = (df_real["channel"] == "Web").to_numpy(dtype=float)
    urban = (df_real["zip_code"] == "Urban").to_numpy(dtype=float)
    suburban = (df_real["zip_code"] == "Suburban").to_numpy(dtype=float)
    breadth = df_real["category_breadth"].to_numpy(dtype=float)

    # 1. Baseline organic conversion probability P(Y=1 | T=0, X)
    # Realistic e-commerce 4-quadrant economics (faithful to User A/B/C/D subsidy cannibalization):
    # - Sure Things (recent high-value Champions, ~22%): high organic CVR (55%-82%), tiny coupon lift (+1-3pp)
    #   -> Subsidizing them incurs heavy redemption cost on orders that would have happened organically!
    # - Persuadables (mid-recency / mid-value / web & multichannel, ~38%): moderate organic CVR (14%-26%),
    #   high coupon elasticity (+12pp at 5元, +24pp at 10元, +31pp at 20元 with diminishing marginal returns)
    # - Lost Causes (dormant low-history, ~32%): low organic CVR (3%-7%), tiny coupon lift (+1-2pp)
    # - Sleeping Dogs (~8%): over-subsidizing triggers negative response (-3pp to -5pp)
    is_sure_thing = ((rec <= 3) & (hist_z > 0.35)) | ((rec <= 2) & (multi_ch == 1))
    is_lost_cause = (rec >= 9) & (hist_z < -0.15)
    is_sleeping_dog = (hist_z > 0.85) & (rec <= 4) & (df_real["channel"] == "Phone")
    is_persuadable = (~is_sure_thing) & (~is_lost_cause) & (~is_sleeping_dog)

    logit_p0 = (
        -1.75
        + 0.65 * hist_z
        - 0.55 * rec_z
        + 0.30 * multi_ch
        - 0.25 * newbie
        + 0.15 * breadth
        + 2.35 * is_sure_thing.astype(float)
        - 1.15 * is_lost_cause.astype(float)
    )
    p0 = np.clip(1.0 / (1.0 + np.exp(-logit_p0)), 0.02, 0.85)

    # Heterogeneous incremental CVR lift across 5元 / 10元 / 20元
    # High-value persuadables respond well to 10元/20元; lower-basket persuadables saturate at 5元/10元
    pers_strength = np.clip(
        0.75 + 0.30 * web_ch + 0.25 * multi_ch + 0.15 * newbie + 0.12 * urban, 0.6, 1.35
    )
    high_basket_pers = (is_persuadable & (hist_z > 0.10)).astype(float)
    low_basket_pers = (is_persuadable & (hist_z <= 0.10)).astype(float)

    lift_5 = (
        0.015 * is_sure_thing
        + 0.012 * is_lost_cause
        + (0.13 * low_basket_pers + 0.10 * high_basket_pers) * pers_strength
        - 0.015 * is_sleeping_dog
    )
    lift_10 = (
        0.022 * is_sure_thing
        + 0.018 * is_lost_cause
        + (0.18 * low_basket_pers + 0.25 * high_basket_pers) * pers_strength
        - 0.035 * is_sleeping_dog
    )
    lift_20 = (
        0.028 * is_sure_thing
        + 0.024 * is_lost_cause
        + (0.20 * low_basket_pers + 0.34 * high_basket_pers) * pers_strength
        - 0.055 * is_sleeping_dog
    )

    p_arms = np.column_stack(
        [
            p0,
            np.clip(p0 + lift_5, 0.01, 0.94),
            np.clip(p0 + lift_10, 0.01, 0.95),
            np.clip(p0 + lift_20, 0.01, 0.96),
        ]
    )

    # Conditional AOV (RMB, realistic e-commerce basket calibrated to historical spend)
    base_aov = np.clip(115.0 + 42.0 * hist_z + 20.0 * breadth + 15.0 * multi_ch, 75.0, 360.0)
    # Higher threshold coupons lift basket size modestly for persuadables
    aov_arms = np.column_stack(
        [
            base_aov,
            base_aov * (1.0 + 0.02 * is_persuadable),
            base_aov * (1.0 + 0.05 * is_persuadable),
            base_aov * (1.0 + 0.09 * high_basket_pers + 0.04 * low_basket_pers),
        ]
    )

    # Expected GMV per user E[GMV | T=k, X] and true CATE_GMV
    exp_gmv_arms = p_arms * aov_arms
    true_cate_cvr = p_arms[:, 1:] - p_arms[:, [0]]
    true_cate_gmv = exp_gmv_arms[:, 1:] - exp_gmv_arms[:, [0]]

    # Randomized 4-arm assignment (25% each)
    arm_assigned = rng.integers(0, 4, size=n)
    coupon_values = np.array([0.0, 5.0, 10.0, 20.0])
    contact_costs = np.array([0.0, 0.3, 0.3, 0.3])  # push/SMS delivery cost

    # Realize observed binary conversion and lognormal order GMV
    p_obs = p_arms[np.arange(n), arm_assigned]
    conv_obs = (rng.random(n) < p_obs).astype(int)
    aov_noise = rng.lognormal(mean=-0.045, sigma=0.30, size=n)  # mean ~ 1.0
    gmv_obs = np.where(conv_obs == 1, aov_arms[np.arange(n), arm_assigned] * aov_noise, 0.0)
    # Cost incurred = push/contact cost + face value redeemed upon conversion
    cost_obs = contact_costs[arm_assigned] + conv_obs * coupon_values[arm_assigned]

    out = df_real[
        [
            "user_id",
            "recency_months",
            "history_spend",
            "log_history_spend",
            "spend_velocity",
            "relative_spend_vs_peer",
            "bought_mens_hist",
            "bought_womens_hist",
            "category_breadth",
            "category_affinity",
            "zip_code",
            "newbie",
            "channel",
            "history_pct_rank",
            "rfm_segment",
        ]
    ].copy()
    out["coupon_arm"] = arm_assigned  # 0=0元, 1=5元, 2=10元, 3=20元
    out["coupon_face_value"] = coupon_values[arm_assigned]
    out["conversion"] = conv_obs
    out["gmv"] = np.round(gmv_obs, 2)
    out["subsidy_cost"] = np.round(cost_obs, 2)

    # Store oracle expectations strictly for benchmarking (NEVER used as training features!)
    for idx, val in enumerate([0, 5, 10, 20]):
        out[f"oracle_p_{val}"] = p_arms[:, idx]
        out[f"oracle_exp_gmv_{val}"] = exp_gmv_arms[:, idx]
    for idx, val in enumerate([5, 10, 20]):
        out[f"oracle_cate_cvr_{val}"] = true_cate_cvr[:, idx]
        out[f"oracle_cate_gmv_{val}"] = true_cate_gmv[:, idx]

    return out
