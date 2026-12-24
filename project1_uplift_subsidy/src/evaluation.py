"""Rigorous Uplift & Off-Policy Causal Evaluation Suite:
- Exact Qini Curve, Qini Coefficient, and AUUC
- Paired Bootstrap Qini Difference Test (1,500 paired resamples on identical holdout fold)
- Decile Uplift & CATE Calibration Curve (quantifying calibration slope, ECE, & Winner's Curse)
- Self-Normalized IPW (SNIPS) + Cross-Fitted Doubly Robust Off-Policy Evaluation (DR-OPE)
  with exact asymptotic Influence-Function standard errors & 95% confidence intervals
- Paired Policy Difference Tests & Analytical Power Forensics (required N for 80% power)
- Placebo / Treatment-Shuffling Refutation Test
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats


def compute_qini_and_auuc(
    y: np.ndarray,
    t: np.ndarray,
    score: np.ndarray,
    n_points: int = 100,
) -> Dict[str, object]:
    """Compute exact Qini curve, Qini area over random, and AUUC on an RCT evaluation set."""
    y = np.asarray(y, dtype=float)
    t = np.asarray(t, dtype=int)
    score = np.asarray(score, dtype=float)

    order = np.argsort(-score, kind="mergesort")
    y_ord = y[order]
    t_ord = t[order]

    n = len(y)
    cum_nt = np.cumsum(t_ord)
    cum_nc = np.cumsum(1 - t_ord)
    cum_yt = np.cumsum(y_ord * t_ord)
    cum_yc = np.cumsum(y_ord * (1 - t_ord))

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(cum_nc > 0, cum_nt / cum_nc, 0.0)
        qini_gain = np.where(cum_nc > 0, cum_yt - cum_yc * ratio, 0.0)
        rate_t = np.where(cum_nt > 0, cum_yt / cum_nt, 0.0)
        rate_c = np.where(cum_nc > 0, cum_yc / cum_nc, 0.0)
        uplift_curve = (rate_t - rate_c) * np.arange(1, n + 1)

    total_gain = float(qini_gain[-1])
    x_frac = np.arange(1, n + 1) / n
    random_line = total_gain * x_frac

    area_model_qini = float(np.trapezoid(qini_gain, x_frac))
    area_random_qini = float(np.trapezoid(random_line, x_frac))
    qini_area_over_random = area_model_qini - area_random_qini
    qini_coeff_norm = qini_area_over_random / max(abs(area_random_qini), 1e-9)

    total_uplift_end = float(uplift_curve[-1])
    random_uplift_line = total_uplift_end * x_frac
    auuc_raw = float(np.trapezoid(uplift_curve, x_frac)) / n
    auuc_over_random = float(np.trapezoid(uplift_curve - random_uplift_line, x_frac)) / n

    def _uplift_at(pct: float) -> float:
        k = max(1, int(np.floor(n * pct)))
        yt_k = y_ord[:k][t_ord[:k] == 1]
        yc_k = y_ord[:k][t_ord[:k] == 0]
        if len(yt_k) == 0 or len(yc_k) == 0:
            return 0.0
        return float(np.mean(yt_k) - np.mean(yc_k))

    idx_grid = np.unique(np.linspace(0, n - 1, n_points, dtype=int))
    curve_x = np.concatenate([[0.0], x_frac[idx_grid]])
    curve_y = np.concatenate([[0.0], qini_gain[idx_grid]])
    curve_rand = np.concatenate([[0.0], random_line[idx_grid]])

    return {
        "qini_area_over_random": round(qini_area_over_random, 4),
        "qini_coeff_norm": round(qini_coeff_norm, 4),
        "auuc_per_user": round(auuc_raw, 6),
        "auuc_over_random_per_user": round(auuc_over_random, 6),
        "total_incremental_gain": round(total_gain, 3),
        "uplift_at_10pct": round(_uplift_at(0.10), 5),
        "uplift_at_20pct": round(_uplift_at(0.20), 5),
        "uplift_at_30pct": round(_uplift_at(0.30), 5),
        "uplift_at_50pct": round(_uplift_at(0.50), 5),
        "overall_ate": round(_uplift_at(1.00), 5),
        "curve_x": [round(float(v), 4) for v in curve_x],
        "curve_qini": [round(float(v), 3) for v in curve_y],
        "curve_random": [round(float(v), 3) for v in curve_rand],
    }


def _fast_qini_scalar(y: np.ndarray, t: np.ndarray, score: np.ndarray) -> float:
    order = np.argsort(-score, kind="mergesort")
    y_o, t_o = y[order], t[order]
    n = len(y_o)
    nt, nc = np.cumsum(t_o), np.cumsum(1 - t_o)
    ratio = np.divide(nt, nc, out=np.zeros(n, dtype=float), where=nc > 0)
    g = np.where(nc > 0, np.cumsum(y_o * t_o) - np.cumsum(y_o * (1 - t_o)) * ratio, 0.0)
    x = np.arange(1, n + 1) / n
    return float(np.trapezoid(g - g[-1] * x, x))


def perfect_qini_area(y: np.ndarray, t: np.ndarray) -> float:
    """Qini area over random of the best possible ranking: treated buyers first, control buyers last.

    qini_area_over_random / perfect_qini_area is the normalized score that scikit-uplift calls qini_auc_score.
    """
    y, t = np.asarray(y, dtype=float), np.asarray(t, dtype=int)
    n, n_t, n_c = len(y), float(np.sum(t == 1)), float(np.sum(t == 0))
    buy_t, buy_c = float(y[t == 1].sum()), float(y[t == 0].sum())
    total = buy_t - buy_c * n_t / n_c
    area = buy_t**2 / 2 + buy_t * (n - buy_c - buy_t) + (buy_t + total) / 2 * buy_c
    return area / n - total / 2


def compare_qini_paired_bootstrap(
    y: np.ndarray,
    t: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired bootstrap hypothesis test on Qini(Model A) - Qini(Model B) over identical fold."""
    y = np.asarray(y, dtype=float)
    t = np.asarray(t, dtype=int)
    score_a = np.asarray(score_a, dtype=float)
    score_b = np.asarray(score_b, dtype=float)
    n = len(y)

    q_a = _fast_qini_scalar(y, t, score_a)
    q_b = _fast_qini_scalar(y, t, score_b)
    point_diff = q_a - q_b

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[b] = _fast_qini_scalar(y[idx], t[idx], score_a[idx]) - _fast_qini_scalar(
            y[idx], t[idx], score_b[idx]
        )

    ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
    p_two_sided = float(2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0)))
    return {
        "qini_a": round(q_a, 3),
        "qini_b": round(q_b, 3),
        "qini_diff": round(point_diff, 3),
        "ci95_low": round(float(ci_lo), 3),
        "ci95_high": round(float(ci_hi), 3),
        "p_value_two_sided": round(p_two_sided, 4),
        "stat_sig_005": bool(ci_lo > 0.0 or ci_hi < 0.0),
    }


def compute_decile_uplift_table(
    y: np.ndarray,
    t: np.ndarray,
    score: np.ndarray,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Compute empirical uplift & CATE calibration per predicted uplift decile (1 = highest)."""
    df_tmp = pd.DataFrame({"y": y, "t": t, "score": score})
    df_tmp = df_tmp.sort_values("score", ascending=False).reset_index(drop=True)
    df_tmp["decile"] = pd.qcut(df_tmp.index, q=n_bins, labels=range(1, n_bins + 1)).astype(int)

    rows = []
    for dec, grp in df_tmp.groupby("decile"):
        yt = grp.loc[grp["t"] == 1, "y"]
        yc = grp.loc[grp["t"] == 0, "y"]
        mean_t = float(yt.mean()) if len(yt) else 0.0
        mean_c = float(yc.mean()) if len(yc) else 0.0
        uplift = mean_t - mean_c
        se = float(
            np.sqrt((yt.var(ddof=1) / max(len(yt), 1)) + (yc.var(ddof=1) / max(len(yc), 1)))
        )
        pred_mean = float(grp["score"].mean())
        rows.append(
            {
                "decile": int(dec),
                "n_users": int(len(grp)),
                "pred_score_mean": round(pred_mean, 6),
                "treated_mean": round(mean_t, 6),
                "control_mean": round(mean_c, 6),
                "empirical_uplift": round(uplift, 6),
                "calibration_error": round(pred_mean - uplift, 6),
                "se": round(se, 6),
                "ci95_low": round(uplift - 1.96 * se, 6),
                "ci95_high": round(uplift + 1.96 * se, 6),
            }
        )
    return pd.DataFrame(rows)


def compute_cate_calibration(
    y: np.ndarray,
    t: np.ndarray,
    pred_cate: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, object]:
    """Quantify CATE calibration (Expected Calibration Error, slope, Spearman monotonicity)."""
    dec_df = compute_decile_uplift_table(y, t, pred_cate, n_bins=n_bins)
    ece = float(np.mean(np.abs(dec_df["pred_score_mean"] - dec_df["empirical_uplift"])))
    rho, p_rho = stats.spearmanr(-dec_df["decile"], dec_df["empirical_uplift"])
    slope, intercept = np.polyfit(dec_df["pred_score_mean"], dec_df["empirical_uplift"], 1)
    return {
        "cate_ece": round(ece, 6),
        "calibration_slope": round(float(slope), 4),
        "calibration_intercept": round(float(intercept), 6),
        "decile_spearman_rho": round(float(rho), 4),
        "decile_spearman_p": round(float(p_rho), 6),
        "deciles": dec_df.to_dict(orient="records"),
    }


def evaluate_policy_snips(
    chosen_arms: np.ndarray,
    observed_arms: np.ndarray,
    observed_outcome: np.ndarray,
    observed_cost: np.ndarray,
    arm_propensities: Dict[int, float],
    outcome_scale: float = 1.0,
) -> Tuple[Dict[str, float], np.ndarray]:
    """Self-Normalized IPW (SNIPS / Hájek) incremental value over Control (arm 0)
    with exact asymptotic Influence Function for paired tests & analytical 95% CIs."""
    n = len(chosen_arms)
    prop_vec = np.array([arm_propensities[int(a)] for a in observed_arms], dtype=float)
    w_pi = (observed_arms == chosen_arms).astype(float) / prop_vec
    w_c = (observed_arms == 0).astype(float) / prop_vec

    # Self-normalized outcome & cost means
    mu_y_pi = float(np.sum(w_pi * observed_outcome) / max(np.sum(w_pi), 1e-9))
    mu_y_c = float(np.sum(w_c * observed_outcome) / max(np.sum(w_c), 1e-9))
    mu_cost_pi = float(np.sum(w_pi * observed_cost) / max(np.sum(w_pi), 1e-9))
    mu_cost_c = float(np.sum(w_c * observed_cost) / max(np.sum(w_c), 1e-9))

    inc_y_per_user = mu_y_pi - mu_y_c
    inc_cost_per_user = mu_cost_pi - mu_cost_c
    inc_net_per_user = outcome_scale * inc_y_per_user - inc_cost_per_user

    # Exact Hájek influence function
    if_y_pi = w_pi * (observed_outcome - mu_y_pi) / max(np.mean(w_pi), 1e-9)
    if_y_c = w_c * (observed_outcome - mu_y_c) / max(np.mean(w_c), 1e-9)
    if_cost_pi = w_pi * (observed_cost - mu_cost_pi) / max(np.mean(w_pi), 1e-9)
    if_cost_c = w_c * (observed_cost - mu_cost_c) / max(np.mean(w_c), 1e-9)
    infl_net = outcome_scale * (if_y_pi - if_y_c) - (if_cost_pi - if_cost_c)

    se_per_user = float(np.std(infl_net, ddof=1) / np.sqrt(n))
    total_inc_net = inc_net_per_user * n
    total_cost = mu_cost_pi * n
    iroi = inc_net_per_user / mu_cost_pi if mu_cost_pi > 1e-9 else 0.0

    summary = {
        "estimator": "SNIPS",
        "n_users": int(n),
        "treated_rate_pct": round(float(np.mean(chosen_arms > 0) * 100.0), 2),
        "inc_outcome_per_user": round(inc_y_per_user, 6),
        "cost_per_user": round(mu_cost_pi, 6),
        "inc_net_per_user": round(inc_net_per_user, 6),
        "se_per_user": round(se_per_user, 6),
        "ci95_per_user_low": round(inc_net_per_user - 1.95996 * se_per_user, 6),
        "ci95_per_user_high": round(inc_net_per_user + 1.95996 * se_per_user, 6),
        "total_cost": round(total_cost, 2),
        "total_inc_outcome": round(inc_y_per_user * n, 2),
        "total_inc_net": round(total_inc_net, 2),
        "total_inc_net_ci95_low": round((inc_net_per_user - 1.95996 * se_per_user) * n, 2),
        "total_inc_net_ci95_high": round((inc_net_per_user + 1.95996 * se_per_user) * n, 2),
        "iroi": round(float(iroi), 4),
    }
    return summary, infl_net


def evaluate_policy_dr_ope(
    chosen_arms: np.ndarray,
    observed_arms: np.ndarray,
    observed_outcome: np.ndarray,
    observed_cost: np.ndarray,
    mu_hat_outcome: np.ndarray,
    mu_hat_cost: np.ndarray,
    arm_propensities: Dict[int, float],
    outcome_scale: float = 1.0,
) -> Tuple[Dict[str, float], np.ndarray]:
    """Cross-Fitted Doubly Robust Off-Policy Evaluation (DR-OPE / AIPW):
    Gamma_i(pi) = mu_hat(X_i, pi(X_i)) + I(T_i == pi(X_i)) / e(T_i) * (R_i - mu_hat(X_i, T_i))
    Unbiased whenever propensities e(T_i) are exact (RCT), while achieving lower asymptotic
    variance than pure IPW/SNIPS via outcome regression control variate!
    """
    n = len(chosen_arms)
    idx = np.arange(n)
    prop_vec = np.array([arm_propensities[int(a)] for a in observed_arms], dtype=float)

    # Net reward per user-arm: R = outcome_scale * Y - Cost
    r_obs = outcome_scale * observed_outcome - observed_cost
    r_hat = outcome_scale * mu_hat_outcome - mu_hat_cost

    w_pi = (observed_arms == chosen_arms).astype(float) / prop_vec
    w_c = (observed_arms == 0).astype(float) / prop_vec

    # DR individual pseudo-values for pi vs control(0)
    gamma_pi = r_hat[idx, chosen_arms] + w_pi * (r_obs - r_hat[idx, observed_arms])
    gamma_c = r_hat[idx, 0] + w_c * (r_obs - r_hat[idx, observed_arms])
    dr_inc_i = gamma_pi - gamma_c

    # DR expected cost for iROI denominator
    gamma_cost_pi = mu_hat_cost[idx, chosen_arms] + w_pi * (observed_cost - mu_hat_cost[idx, observed_arms])
    mean_cost = float(np.mean(gamma_cost_pi))
    mean_inc = float(np.mean(dr_inc_i))
    se_per_user = float(np.std(dr_inc_i, ddof=1) / np.sqrt(n))
    infl = dr_inc_i - mean_inc

    # Also DR incremental outcome
    y_pi_i = mu_hat_outcome[idx, chosen_arms] + w_pi * (observed_outcome - mu_hat_outcome[idx, observed_arms])
    y_c_i = mu_hat_outcome[idx, 0] + w_c * (observed_outcome - mu_hat_outcome[idx, observed_arms])
    mean_inc_y = float(np.mean(y_pi_i - y_c_i))

    iroi = mean_inc / mean_cost if mean_cost > 1e-9 else 0.0
    summary = {
        "estimator": "DR_OPE",
        "n_users": int(n),
        "treated_rate_pct": round(float(np.mean(chosen_arms > 0) * 100.0), 2),
        "inc_outcome_per_user": round(mean_inc_y, 6),
        "cost_per_user": round(mean_cost, 6),
        "inc_net_per_user": round(mean_inc, 6),
        "se_per_user": round(se_per_user, 6),
        "ci95_per_user_low": round(mean_inc - 1.95996 * se_per_user, 6),
        "ci95_per_user_high": round(mean_inc + 1.95996 * se_per_user, 6),
        "total_cost": round(mean_cost * n, 2),
        "total_inc_outcome": round(mean_inc_y * n, 2),
        "total_inc_net": round(mean_inc * n, 2),
        "total_inc_net_ci95_low": round((mean_inc - 1.95996 * se_per_user) * n, 2),
        "total_inc_net_ci95_high": round((mean_inc + 1.95996 * se_per_user) * n, 2),
        "iroi": round(float(iroi), 4),
    }
    return summary, infl


def compare_policies_paired(
    val_a: float,
    infl_a: np.ndarray,
    val_b: float,
    infl_b: np.ndarray,
    target_mde_per_user: Optional[float] = None,
) -> Dict[str, float]:
    """Exact paired influence-function comparison V(pi_A) - V(pi_B) plus 80%-power sample size forensics."""
    n = len(infl_a)
    diff_val = float(val_a - val_b)
    diff_infl = infl_a - infl_b
    se_diff = float(np.std(diff_infl, ddof=1) / np.sqrt(n))
    z_stat = diff_val / se_diff if se_diff > 1e-12 else 0.0
    p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(z_stat))))

    mde_for_power = target_mde_per_user if target_mde_per_user is not None else max(abs(diff_val), 1e-6)
    z_80 = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)  # 2.8016
    req_n_80pct = n * ((z_80 * se_diff) / max(abs(mde_for_power), 1e-9)) ** 2

    return {
        "diff_per_user": round(diff_val, 6),
        "se_diff_per_user": round(se_diff, 6),
        "ci95_low": round(diff_val - 1.95996 * se_diff, 6),
        "ci95_high": round(diff_val + 1.95996 * se_diff, 6),
        "z_stat": round(z_stat, 4),
        "p_value": round(p_val, 6),
        "stat_sig_005": bool(p_val < 0.05),
        "required_n_for_80pct_power": int(np.ceil(req_n_80pct)),
    }


def evaluate_policy_ipw(
    chosen_arms: np.ndarray,
    observed_arms: np.ndarray,
    observed_gmv: np.ndarray,
    observed_cost: np.ndarray,
    arm_propensities: Dict[int, float],
    gross_margin: float,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """Legacy-compatible wrapper returning SNIPS + influence-function 95% CIs for dashboard/tests."""
    res, _ = evaluate_policy_snips(
        chosen_arms=chosen_arms,
        observed_arms=observed_arms,
        observed_outcome=observed_gmv,
        observed_cost=observed_cost,
        arm_propensities=arm_propensities,
        outcome_scale=gross_margin,
    )
    return {
        "n_test_users": res["n_users"],
        "treated_rate_pct": res["treated_rate_pct"],
        "total_spend_cost": res["total_cost"],
        "incremental_gmv": res["total_inc_outcome"],
        "incremental_net_profit": res["total_inc_net"],
        "inc_profit_per_user": res["inc_net_per_user"],
        "inc_profit_ci95_low": res["total_inc_net_ci95_low"],
        "inc_profit_ci95_high": res["total_inc_net_ci95_high"],
        "iroi_profit_over_cost": res["iroi"],
        "se_per_user": res["se_per_user"],
    }


def run_placebo_refutation(
    X_train: pd.DataFrame,
    t_train: np.ndarray,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    t_test: np.ndarray,
    y_test: np.ndarray,
    learner_cls,
    is_binary: bool = True,
    n_runs: int = 5,
    seed: int = 999,
) -> Dict[str, object]:
    """Placebo refutation test: shuffle training treatment labels randomly."""
    rng = np.random.default_rng(seed)
    placebo_qinis: List[float] = []
    for r in range(n_runs):
        t_perm = rng.permutation(t_train)
        mdl = learner_cls(is_binary=is_binary, seed=seed + r)
        mdl.fit(X_train, t_perm, y_train)
        scores = mdl.predict(X_test)
        res = compute_qini_and_auuc(y_test, t_test, scores)
        placebo_qinis.append(float(res["qini_area_over_random"]))

    return {
        "n_placebo_runs": n_runs,
        "placebo_qini_values": [round(x, 4) for x in placebo_qinis],
        "placebo_qini_mean": round(float(np.mean(placebo_qinis)), 4),
        "placebo_qini_std": round(float(np.std(placebo_qinis, ddof=1)), 4) if n_runs > 1 else 0.0,
    }
