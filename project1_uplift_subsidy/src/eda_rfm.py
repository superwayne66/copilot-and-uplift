"""Exploratory User Analytics: RFM Segmentation, Lifecycle, Channel, and Price Sensitivity."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

from .data_loader import WAREHOUSE_PATH


def run_user_eda(
    df: pd.DataFrame,
    db_path: Path = WAREHOUSE_PATH,
    output_dir: Path | None = None,
) -> Dict[str, object]:
    """Run SQL-backed RFM, lifecycle, channel, and historical spend sensitivity analyses."""
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        rfm_summary = con.execute(
            """
            SELECT
                rfm_segment,
                COUNT(*) AS n_users,
                ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) AS user_share_pct,
                ROUND(AVG(recency_months), 2) AS avg_recency,
                ROUND(AVG(history_spend), 2) AS avg_history_spend,
                ROUND(AVG(CASE WHEN treatment_any = 0 THEN visit END) * 100, 3) AS ctrl_visit_pct,
                ROUND(AVG(CASE WHEN treatment_any = 1 THEN visit END) * 100, 3) AS trt_visit_pct,
                ROUND((AVG(CASE WHEN treatment_any = 1 THEN visit END) - AVG(CASE WHEN treatment_any = 0 THEN visit END)) * 100, 3) AS visit_lift_pp,
                ROUND(AVG(CASE WHEN treatment_any = 0 THEN conversion END) * 100, 3) AS ctrl_cvr_pct,
                ROUND(AVG(CASE WHEN treatment_any = 1 THEN conversion END) * 100, 3) AS trt_cvr_pct,
                ROUND((AVG(CASE WHEN treatment_any = 1 THEN conversion END) - AVG(CASE WHEN treatment_any = 0 THEN conversion END)) * 100, 3) AS cvr_lift_pp,
                ROUND(AVG(CASE WHEN treatment_any = 0 THEN spend END), 3) AS ctrl_avg_spend,
                ROUND(AVG(CASE WHEN treatment_any = 1 THEN spend END), 3) AS trt_avg_spend,
                ROUND(AVG(CASE WHEN treatment_any = 1 THEN spend END) - AVG(CASE WHEN treatment_any = 0 THEN spend END), 3) AS spend_lift_usd
            FROM v_user_uplift_features
            GROUP BY rfm_segment
            ORDER BY spend_lift_usd DESC;
            """
        ).fetchdf()

        affinity_arm_summary = con.execute(
            """
            SELECT
                category_affinity,
                segment_name,
                COUNT(*) AS n_users,
                ROUND(AVG(visit) * 100, 3) AS visit_rate_pct,
                ROUND(AVG(conversion) * 100, 3) AS cvr_pct,
                ROUND(AVG(spend), 3) AS avg_spend
            FROM v_user_uplift_features
            GROUP BY category_affinity, segment_name
            ORDER BY category_affinity, segment_name;
            """
        ).fetchdf()

        decile_sensitivity = con.execute(
            """
            SELECT
                history_decile,
                ROUND(MIN(history_spend), 2) AS min_hist_spend,
                ROUND(MAX(history_spend), 2) AS max_hist_spend,
                COUNT(*) AS n_users,
                ROUND(AVG(CASE WHEN treatment_any = 0 THEN visit END) * 100, 3) AS ctrl_visit_pct,
                ROUND(AVG(CASE WHEN treatment_any = 1 THEN visit END) * 100, 3) AS trt_visit_pct,
                ROUND((AVG(CASE WHEN treatment_any = 1 THEN visit END) - AVG(CASE WHEN treatment_any = 0 THEN visit END)) * 100, 3) AS visit_lift_pp,
                ROUND(AVG(CASE WHEN treatment_any = 1 THEN spend END) - AVG(CASE WHEN treatment_any = 0 THEN spend END), 3) AS spend_lift_usd
            FROM v_user_uplift_features
            GROUP BY history_decile
            ORDER BY history_decile;
            """
        ).fetchdf()

        channel_lifecycle = con.execute(
            """
            SELECT
                channel,
                CASE WHEN newbie = 1 THEN 'Newbie' ELSE 'Returning' END AS lifecycle_stage,
                COUNT(*) AS n_users,
                ROUND(AVG(CASE WHEN treatment_any = 0 THEN visit END) * 100, 3) AS ctrl_visit_pct,
                ROUND(AVG(CASE WHEN treatment_any = 1 THEN visit END) * 100, 3) AS trt_visit_pct,
                ROUND((AVG(CASE WHEN treatment_any = 1 THEN visit END) - AVG(CASE WHEN treatment_any = 0 THEN visit END)) * 100, 3) AS visit_lift_pp,
                ROUND(AVG(CASE WHEN treatment_any = 1 THEN spend END) - AVG(CASE WHEN treatment_any = 0 THEN spend END), 3) AS spend_lift_usd
            FROM v_user_uplift_features
            GROUP BY channel, newbie
            ORDER BY channel, newbie;
            """
        ).fetchdf()
    finally:
        con.close()

    spend_vals = df["spend"].to_numpy(dtype=float)
    pos_spend = spend_vals[spend_vals > 0]
    spend_distribution_stats = {
        "zero_share_pct": round(float(np.mean(spend_vals == 0) * 100), 3),
        "mean_spend_all": round(float(np.mean(spend_vals)), 4),
        "std_spend_all": round(float(np.std(spend_vals, ddof=1)), 4),
        "skewness_all": round(float(stats.skew(spend_vals)), 2),
        "kurtosis_all": round(float(stats.kurtosis(spend_vals)), 2),
        "aov_mean_converted": round(float(np.mean(pos_spend)), 2),
        "aov_median_converted": round(float(np.median(pos_spend)), 2),
        "aov_p90_converted": round(float(np.percentile(pos_spend, 90)), 2),
        "aov_p99_converted": round(float(np.percentile(pos_spend, 99)), 2),
    }

    if output_dir is not None:
        tables_dir = output_dir / "tables"
        tables_dir.mkdir(parents=True, exist_ok=True)
        rfm_summary.to_csv(tables_dir / "eda_rfm_summary.csv", index=False)
        affinity_arm_summary.to_csv(tables_dir / "eda_category_affinity_arms.csv", index=False)
        decile_sensitivity.to_csv(tables_dir / "eda_history_decile_sensitivity.csv", index=False)
        channel_lifecycle.to_csv(tables_dir / "eda_channel_lifecycle.csv", index=False)

    return {
        "rfm_summary": rfm_summary.to_dict(orient="records"),
        "affinity_arm_summary": affinity_arm_summary.to_dict(orient="records"),
        "decile_sensitivity": decile_sensitivity.to_dict(orient="records"),
        "channel_lifecycle": channel_lifecycle.to_dict(orient="records"),
        "spend_distribution": spend_distribution_stats,
    }
