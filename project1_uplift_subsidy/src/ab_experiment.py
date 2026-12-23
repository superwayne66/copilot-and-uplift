"""Rigorous A/B Experimentation Suite:
- Analytical Power Analysis & MDE Curves (Pre-CUPED vs Post-CUPED)
- 1,000-Iteration A/A Test Simulation (Null Uniformity & Type I Error Verification)
- Sample Ratio Mismatch (SRM) Chi-Square Test
- Covariate Balance Check (Standardized Mean Differences / SMD)
- Parametric (Two-Proportion Z, Welch t) + Non-Parametric (Mann-Whitney U) + Stratified Bootstrap
- Classic CUPED & 5-Fold Cross-Fitted ML-CUPED (CUPAC) Variance Reduction
- Subgroup Heterogeneous Treatment Effect (HTE) Analysis with Benjamini-Hochberg FDR Correction
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import KFold
from statsmodels.stats.multitest import multipletests

from .data_loader import prepare_model_matrix


def run_srm_test(df: pd.DataFrame) -> Dict[str, object]:
    """Chi-square goodness-of-fit SRM test on the 3-arm Hillstrom randomization (1/3 each)."""
    counts = df["segment_name"].value_counts().reindex(["No E-Mail", "Mens E-Mail", "Womens E-Mail"])
    obs = counts.to_numpy(dtype=float)
    exp = np.full(3, len(df) / 3.0)
    chi2_stat, p_val = stats.chisquare(obs, f_exp=exp)
    return {
        "observed_counts": {k: int(v) for k, v in counts.items()},
        "expected_per_arm": round(float(exp[0]), 2),
        "chi2_stat": round(float(chi2_stat), 4),
        "p_value": round(float(p_val), 4),
        "srm_passed_alpha_001": bool(p_val >= 0.001),
        "srm_passed_alpha_005": bool(p_val >= 0.05),
    }


def run_aa_simulation(
    df: pd.DataFrame,
    n_sims: int = 1000,
    seed: int = 42,
) -> Dict[str, object]:
    """Run 1,000 random 50/50 A/A splits on the Control arm to verify p-value uniformity
    and empirical false positive rate (~5%)."""
    rng = np.random.default_rng(seed)
    ctrl = df[df["treatment_any"] == 0]
    visit_vals = ctrl["visit"].to_numpy(dtype=float)
    spend_vals = ctrl["spend"].to_numpy(dtype=float)
    n = len(ctrl)
    half = n // 2

    pvals_visit = np.empty(n_sims)
    pvals_spend = np.empty(n_sims)

    for i in range(n_sims):
        perm = rng.permutation(n)
        a_idx, b_idx = perm[:half], perm[half : 2 * half]
        _, pvals_visit[i] = stats.ttest_ind(visit_vals[a_idx], visit_vals[b_idx], equal_var=False)
        _, pvals_spend[i] = stats.ttest_ind(spend_vals[a_idx], spend_vals[b_idx], equal_var=False)

    ks_visit = stats.kstest(pvals_visit, "uniform")
    ks_spend = stats.kstest(pvals_spend, "uniform")

    return {
        "n_simulations": n_sims,
        "control_pool_n": int(n),
        "visit_fpr_at_005": round(float(np.mean(pvals_visit < 0.05)), 4),
        "visit_ks_stat": round(float(ks_visit.statistic), 4),
        "visit_ks_pvalue": round(float(ks_visit.pvalue), 4),
        "spend_fpr_at_005": round(float(np.mean(pvals_spend < 0.05)), 4),
        "spend_ks_stat": round(float(ks_spend.statistic), 4),
        "spend_ks_pvalue": round(float(ks_spend.pvalue), 4),
        "aa_passed": bool(ks_visit.pvalue > 0.05 and ks_spend.pvalue > 0.05),
        "pvals_visit_sample": [round(float(x), 5) for x in pvals_visit],
        "pvals_spend_sample": [round(float(x), 5) for x in pvals_spend],
    }


def run_covariate_balance(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Standardized Mean Differences (SMD) between Treated and Control."""
    X, cols = prepare_model_matrix(df)
    t = df["treatment_any"].to_numpy()
    rows = []
    for col in cols:
        x_t = X.loc[t == 1, col].to_numpy(dtype=float)
        x_c = X.loc[t == 0, col].to_numpy(dtype=float)
        mean_t, mean_c = float(np.mean(x_t)), float(np.mean(x_c))
        pooled_sd = float(np.sqrt(0.5 * (np.var(x_t, ddof=1) + np.var(x_c, ddof=1))))
        smd = (mean_t - mean_c) / pooled_sd if pooled_sd > 1e-12 else 0.0
        _, p_val = stats.ttest_ind(x_t, x_c, equal_var=False)
        rows.append(
            {
                "covariate": col,
                "control_mean": round(mean_c, 4),
                "treated_mean": round(mean_t, 4),
                "smd": round(smd, 5),
                "abs_smd": round(abs(smd), 5),
                "p_value": round(float(p_val), 4),
                "balanced_005": bool(abs(smd) < 0.05),
            }
        )
    return pd.DataFrame(rows).sort_values("abs_smd", ascending=False).reset_index(drop=True)


def two_proportion_z_test(x_t: np.ndarray, x_c: np.ndarray) -> Dict[str, float]:
    """Exact two-sample proportion Z-test with 95% Wald CI."""
    n_t, n_c = len(x_t), len(x_c)
    p_t, p_c = float(np.mean(x_t)), float(np.mean(x_c))
    p_pool = (np.sum(x_t) + np.sum(x_c)) / (n_t + n_c)
    se_pool = np.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n_t + 1.0 / n_c))
    z_stat = (p_t - p_c) / se_pool if se_pool > 0 else 0.0
    p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(z_stat))))

    se_unpooled = np.sqrt(p_t * (1.0 - p_t) / n_t + p_c * (1.0 - p_c) / n_c)
    diff = p_t - p_c
    return {
        "control_mean": round(p_c, 6),
        "treated_mean": round(p_t, 6),
        "abs_lift": round(diff, 6),
        "rel_lift_pct": round((diff / p_c) * 100.0, 2) if p_c > 0 else 0.0,
        "z_stat": round(float(z_stat), 4),
        "p_value": float(p_val),
        "ci95_low": round(diff - 1.95996 * se_unpooled, 6),
        "ci95_high": round(diff + 1.95996 * se_unpooled, 6),
    }


def continuous_robust_test(
    y_t: np.ndarray,
    y_c: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Welch t-test + Mann-Whitney U + Stratified Percentile Bootstrap for right-skewed spend."""
    rng = np.random.default_rng(seed)
    mean_t, mean_c = float(np.mean(y_t)), float(np.mean(y_c))
    diff = mean_t - mean_c
    t_stat, p_welch = stats.ttest_ind(y_t, y_c, equal_var=False)
    u_stat, p_mwu = stats.mannwhitneyu(y_t, y_c, alternative="two-sided")

    # Vectorized stratified bootstrap in chunks for speed & low memory
    boot_diffs = np.empty(n_boot)
    n_t, n_c = len(y_t), len(y_c)
    chunk = 200
    for start in range(0, n_boot, chunk):
        m = min(chunk, n_boot - start)
        idx_t = rng.integers(0, n_t, size=(m, n_t))
        idx_c = rng.integers(0, n_c, size=(m, n_c))
        boot_diffs[start : start + m] = y_t[idx_t].mean(axis=1) - y_c[idx_c].mean(axis=1)

    ci_low, ci_high = np.percentile(boot_diffs, [2.5, 97.5])
    # Two-sided bootstrap p-value centered at 0
    boot_se = float(np.std(boot_diffs, ddof=1))
    boot_p = float(2.0 * min(np.mean(boot_diffs <= 0), np.mean(boot_diffs >= 0)))

    return {
        "control_mean": round(mean_c, 4),
        "treated_mean": round(mean_t, 4),
        "abs_lift": round(diff, 4),
        "rel_lift_pct": round((diff / mean_c) * 100.0, 2) if mean_c > 0 else 0.0,
        "welch_t_stat": round(float(t_stat), 4),
        "welch_p_value": float(p_welch),
        "mwu_u_stat": float(u_stat),
        "mwu_p_value": float(p_mwu),
        "bootstrap_se": round(boot_se, 4),
        "bootstrap_ci95_low": round(float(ci_low), 4),
        "bootstrap_ci95_high": round(float(ci_high), 4),
        "bootstrap_p_value": float(boot_p),
    }


def run_cuped_and_cupac(
    df: pd.DataFrame,
    metric_col: str,
    seed: int = 42,
) -> Dict[str, object]:
    """Compare Raw vs Classic CUPED (log_history_spend) vs 5-Fold Cross-Fitted ML-CUPED (CUPAC).
    Uses out-of-fold predictions of E[Y | X] (treatment-blind!) to guarantee zero bias and exact
    variance reduction calculation.
    """
    y = df[metric_col].to_numpy(dtype=float)
    t = df["treatment_any"].to_numpy(dtype=int)
    X, _ = prepare_model_matrix(df)

    # 1. Raw Welch t-test
    y_t, y_c = y[t == 1], y[t == 0]
    raw_diff = float(np.mean(y_t) - np.mean(y_c))
    raw_se = float(np.sqrt(np.var(y_t, ddof=1) / len(y_t) + np.var(y_c, ddof=1) / len(y_c)))
    raw_var = float(np.var(y, ddof=1))
    _, raw_p = stats.ttest_ind(y_t, y_c, equal_var=False)

    # 2. Classic CUPED with single pre-experiment covariate: log_history_spend
    x_cov = df["log_history_spend"].to_numpy(dtype=float)
    theta_classic = float(np.cov(y, x_cov, ddof=1)[0, 1] / np.var(x_cov, ddof=1))
    y_cuped_classic = y - theta_classic * (x_cov - np.mean(x_cov))
    yc_t, yc_c = y_cuped_classic[t == 1], y_cuped_classic[t == 0]
    classic_diff = float(np.mean(yc_t) - np.mean(yc_c))
    classic_se = float(np.sqrt(np.var(yc_t, ddof=1) / len(yc_t) + np.var(yc_c, ddof=1) / len(yc_c)))
    classic_var = float(np.var(y_cuped_classic, ddof=1))
    _, classic_p = stats.ttest_ind(yc_t, yc_c, equal_var=False)
    classic_vr_pct = (1.0 - (classic_se ** 2) / (raw_se ** 2)) * 100.0

    # 3. 5-Fold Cross-Fitted ML-CUPED (CUPAC) using treatment-blind LightGBM
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    oof_pred = np.zeros(len(df), dtype=float)
    is_binary = set(np.unique(y)).issubset({0.0, 1.0})

    for tr_idx, va_idx in kf.split(X):
        if is_binary:
            model = lgb.LGBMClassifier(
                n_estimators=120,
                learning_rate=0.04,
                num_leaves=15,
                min_child_samples=80,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=seed,
                verbose=-1,
            )
            model.fit(X.iloc[tr_idx], y[tr_idx])
            oof_pred[va_idx] = model.predict_proba(X.iloc[va_idx])[:, 1]
        else:
            model = lgb.LGBMRegressor(
                n_estimators=120,
                learning_rate=0.04,
                num_leaves=15,
                min_child_samples=100,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=seed,
                verbose=-1,
            )
            model.fit(X.iloc[tr_idx], y[tr_idx])
            oof_pred[va_idx] = model.predict(X.iloc[va_idx])

    theta_ml = float(np.cov(y, oof_pred, ddof=1)[0, 1] / np.var(oof_pred, ddof=1))
    y_cupac = y - theta_ml * (oof_pred - np.mean(oof_pred))
    ym_t, ym_c = y_cupac[t == 1], y_cupac[t == 0]
    ml_diff = float(np.mean(ym_t) - np.mean(ym_c))
    ml_se = float(np.sqrt(np.var(ym_t, ddof=1) / len(ym_t) + np.var(ym_c, ddof=1) / len(ym_c)))
    _, ml_p = stats.ttest_ind(ym_t, ym_c, equal_var=False)
    ml_vr_pct = (1.0 - (ml_se ** 2) / (raw_se ** 2)) * 100.0

    # Exact MDE at alpha=0.05, power=0.80: MDE = (z_{0.975} + z_{0.80}) * SE
    z_factor = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)
    raw_mde = z_factor * raw_se
    ml_mde = z_factor * ml_se

    return {
        "metric": metric_col,
        "raw": {
            "ate": round(raw_diff, 5),
            "se": round(raw_se, 5),
            "p_value": float(raw_p),
            "mde_80pct_power": round(float(raw_mde), 5),
            "variance": round(raw_var, 5),
        },
        "classic_cuped_log_history": {
            "theta": round(theta_classic, 5),
            "ate": round(classic_diff, 5),
            "se": round(classic_se, 5),
            "p_value": float(classic_p),
            "variance_reduction_pct": round(float(classic_vr_pct), 2),
            "effective_sample_multiplier": round(float(1.0 / max(1.0 - classic_vr_pct / 100.0, 1e-6)), 3),
        },
        "ml_cuped_cupac": {
            "theta": round(theta_ml, 5),
            "ate": round(ml_diff, 5),
            "se": round(ml_se, 5),
            "p_value": float(ml_p),
            "variance_reduction_pct": round(float(ml_vr_pct), 2),
            "se_reduction_pct": round(float((1.0 - ml_se / raw_se) * 100.0), 2),
            "mde_80pct_power": round(float(ml_mde), 5),
            "effective_sample_multiplier": round(float(1.0 / max(1.0 - ml_vr_pct / 100.0, 1e-6)), 3),
        },
    }


def compute_power_mde_curve(
    df: pd.DataFrame,
    cuped_vr_pct: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> pd.DataFrame:
    """Compute exact analytical required sample size per arm across relative MDE levels,
    comparing Standard A/B vs ML-CUPED (CUPAC) for Visit Rate and Conversion Rate."""
    z_alpha = stats.norm.ppf(1.0 - alpha / 2.0)
    z_beta = stats.norm.ppf(power)
    ctrl = df[df["treatment_any"] == 0]
    p_visit = float(ctrl["visit"].mean())
    p_conv = float(ctrl["conversion"].mean())
    vr_factor = 1.0 - cuped_vr_pct / 100.0

    rows = []
    for rel_mde in [0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20]:
        # Visit sample size per arm
        delta_v = p_visit * rel_mde
        n_v_raw = 2.0 * ((z_alpha + z_beta) ** 2) * p_visit * (1.0 - p_visit) / (delta_v ** 2)
        n_v_cuped = n_v_raw * vr_factor

        # Conversion sample size per arm
        delta_c = p_conv * rel_mde
        n_c_raw = 2.0 * ((z_alpha + z_beta) ** 2) * p_conv * (1.0 - p_conv) / (delta_c ** 2)
        n_c_cuped = n_c_raw * vr_factor

        rows.append(
            {
                "rel_mde_pct": round(rel_mde * 100, 1),
                "visit_n_per_arm_raw": int(np.ceil(n_v_raw)),
                "visit_n_per_arm_cuped": int(np.ceil(n_v_cuped)),
                "cvr_n_per_arm_raw": int(np.ceil(n_c_raw)),
                "cvr_n_per_arm_cuped": int(np.ceil(n_c_cuped)),
            }
        )
    return pd.DataFrame(rows)


def run_hte_subgroup_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Heterogeneous Treatment Effect (HTE) analysis across key user dimensions
    with Benjamini-Hochberg FDR multiple-testing correction."""
    subgroup_specs: List[tuple[str, str, pd.Series]] = [
        ("Lifecycle", "Newbie (New User)", df["newbie"] == 1),
        ("Lifecycle", "Returning User", df["newbie"] == 0),
        ("Channel", "Multichannel", df["channel"] == "Multichannel"),
        ("Channel", "Web", df["channel"] == "Web"),
        ("Channel", "Phone", df["channel"] == "Phone"),
        ("Geo", "Urban", df["zip_code"] == "Urban"),
        ("Geo", "Suburban", df["zip_code"] == "Suburban"),
        ("Geo", "Rural", df["zip_code"] == "Rural"),
        ("Category Affinity", "Mens_Only", df["category_affinity"] == "Mens_Only"),
        ("Category Affinity", "Womens_Only", df["category_affinity"] == "Womens_Only"),
        ("Category Affinity", "Both_Categories", df["category_affinity"] == "Both_Categories"),
        ("RFM", "Champions", df["rfm_segment"] == "Champions"),
        ("RFM", "At_Risk_High_Value", df["rfm_segment"] == "At_Risk_High_Value"),
        ("RFM", "Hibernating_Low_Value", df["rfm_segment"] == "Hibernating_Low_Value"),
    ]

    rows = []
    for dim, label, mask in subgroup_specs:
        sub = df[mask]
        # Compare Any E-Mail vs Control AND Mens vs Womens email mismatch insight
        v_t = sub.loc[sub["treatment_any"] == 1, "visit"].to_numpy(dtype=float)
        v_c = sub.loc[sub["treatment_any"] == 0, "visit"].to_numpy(dtype=float)
        s_t = sub.loc[sub["treatment_any"] == 1, "spend"].to_numpy(dtype=float)
        s_c = sub.loc[sub["treatment_any"] == 0, "spend"].to_numpy(dtype=float)

        v_res = two_proportion_z_test(v_t, v_c)
        _, p_spend = stats.ttest_ind(s_t, s_c, equal_var=False)

        # Arm-specific visit rates to expose Mens vs Womens affinity interaction!
        mens_v = float(sub.loc[sub["treatment_arm"] == 1, "visit"].mean())
        womens_v = float(sub.loc[sub["treatment_arm"] == 2, "visit"].mean())
        ctrl_v = float(sub.loc[sub["treatment_arm"] == 0, "visit"].mean())

        rows.append(
            {
                "dimension": dim,
                "subgroup": label,
                "n_users": int(len(sub)),
                "ctrl_visit_pct": round(ctrl_v * 100, 2),
                "mens_arm_visit_pct": round(mens_v * 100, 2),
                "womens_arm_visit_pct": round(womens_v * 100, 2),
                "best_arm": "Mens E-Mail" if mens_v >= womens_v else "Womens E-Mail",
                "any_email_visit_lift_pp": round(v_res["abs_lift"] * 100, 2),
                "visit_p_value": v_res["p_value"],
                "spend_lift_usd": round(float(np.mean(s_t) - np.mean(s_c)), 3),
                "spend_p_value": float(p_spend),
            }
        )

    res_df = pd.DataFrame(rows)
    _, q_visit, _, _ = multipletests(res_df["visit_p_value"], method="fdr_bh")
    _, q_spend, _, _ = multipletests(res_df["spend_p_value"], method="fdr_bh")
    res_df["visit_q_value_fdr"] = np.round(q_visit, 6)
    res_df["spend_q_value_fdr"] = np.round(q_spend, 6)
    res_df["visit_sig_fdr_005"] = res_df["visit_q_value_fdr"] < 0.05
    res_df["spend_sig_fdr_005"] = res_df["spend_q_value_fdr"] < 0.05
    return res_df


def run_full_ab_suite(df: pd.DataFrame, output_dir: Path | None = None) -> Dict[str, object]:
    """Execute complete A/B experimentation diagnostic & inference suite on real Hillstrom RCT."""
    srm = run_srm_test(df)
    aa_sim = run_aa_simulation(df, n_sims=1000, seed=42)
    balance_df = run_covariate_balance(df)

    # Core arm comparisons
    arm_comparisons = {}
    pairs = [
        ("Any_Email_vs_Control", df["treatment_any"] == 1, df["treatment_any"] == 0),
        ("Mens_Email_vs_Control", df["treatment_arm"] == 1, df["treatment_arm"] == 0),
        ("Womens_Email_vs_Control", df["treatment_arm"] == 2, df["treatment_arm"] == 0),
        ("Mens_vs_Womens_Email", df["treatment_arm"] == 1, df["treatment_arm"] == 2),
    ]
    for name, m_t, m_c in pairs:
        arm_comparisons[name] = {
            "visit": two_proportion_z_test(
                df.loc[m_t, "visit"].to_numpy(dtype=float),
                df.loc[m_c, "visit"].to_numpy(dtype=float),
            ),
            "conversion": two_proportion_z_test(
                df.loc[m_t, "conversion"].to_numpy(dtype=float),
                df.loc[m_c, "conversion"].to_numpy(dtype=float),
            ),
            "spend": continuous_robust_test(
                df.loc[m_t, "spend"].to_numpy(dtype=float),
                df.loc[m_c, "spend"].to_numpy(dtype=float),
                n_boot=2000,
                seed=42,
            ),
        }

    cuped_visit = run_cuped_and_cupac(df, "visit", seed=42)
    cuped_conv = run_cuped_and_cupac(df, "conversion", seed=42)
    cuped_spend = run_cuped_and_cupac(df, "spend", seed=42)

    power_df = compute_power_mde_curve(
        df, cuped_vr_pct=cuped_visit["ml_cuped_cupac"]["variance_reduction_pct"]
    )
    hte_df = run_hte_subgroup_analysis(df)

    if output_dir is not None:
        tables_dir = output_dir / "tables"
        tables_dir.mkdir(parents=True, exist_ok=True)
        balance_df.to_csv(tables_dir / "ab_covariate_balance_smd.csv", index=False)
        power_df.to_csv(tables_dir / "ab_power_mde_curve.csv", index=False)
        hte_df.to_csv(tables_dir / "ab_hte_subgroups_fdr.csv", index=False)

    return {
        "srm": srm,
        "aa_simulation": {k: v for k, v in aa_sim.items() if not k.endswith("_sample")},
        "aa_pvals_visit": aa_sim["pvals_visit_sample"],
        "covariate_balance_summary": {
            "max_abs_smd": float(balance_df["abs_smd"].max()),
            "all_balanced_under_005": bool(balance_df["balanced_005"].all()),
            "n_covariates_checked": int(len(balance_df)),
        },
        "arm_comparisons": arm_comparisons,
        "cuped": {
            "visit": cuped_visit,
            "conversion": cuped_conv,
            "spend": cuped_spend,
        },
        "power_mde_curve": power_df.to_dict(orient="records"),
        "hte_subgroups": hte_df.to_dict(orient="records"),
    }
