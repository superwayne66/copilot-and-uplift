"""Act II — Criteo Uplift v2.1 (13,979,592 rows from a randomized ad experiment):
  1. Audit of the full file in DuckDB: sample ratio, average effects, covariate balance.
  2. 1.5M sampled rows: 1M to train, 500k held out. Plain visit model vs S-, T-, X- and DR-Learner, on visits
     and conversions, with a paired bootstrap on Qini.
  3. Uplift by predicted decile and CATE calibration.
  4. Policy value (SNIPS and DR-OPE) when 20%, 30% or 50% of users can be targeted.
  5. Solver time on 500k and 1M users with a budget that binds.

Result: uplift models beat random targeting but tie the plain visit model (Qini 1,534 vs 1,523, p = 0.99) and
lose to it on conversions (152 vs 208).
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import stats

from .data_loader import PROJECT_DIR
from .evaluation import (
    compare_policies_paired,
    compare_qini_paired_bootstrap,
    compute_cate_calibration,
    compute_decile_uplift_table,
    compute_qini_and_auuc,
    evaluate_policy_dr_ope,
    evaluate_policy_snips,
)
from .optimizer import solve_lagrangian_dual
from .uplift_models import (
    DRLearner,
    NaivePropensityModel,
    SLearner,
    TLearner,
    XLearner,
)

CRITEO_GZ_PATH = PROJECT_DIR / "data" / "raw" / "criteo-uplift-v2.1.csv.gz"


def run_criteo_industrial_experiment(
    criteo_path: Path = CRITEO_GZ_PATH,
    sample_n: int = 1_500_000,
    test_n: int = 500_000,
    seed: int = 42,
) -> Dict[str, object]:
    """Run full-scale DuckDB out-of-core audit + 1.5M-user uplift & Lagrangian Dual benchmark."""
    if not criteo_path.exists():
        raise FileNotFoundError(
            f"Criteo Uplift v2.1 not found at {criteo_path}. "
            "Download from https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/criteo-research-uplift-v2.1.csv.gz"
        )

    t0 = time.perf_counter()
    con = duckdb.connect()
    try:
        # 1. Full 13.98M Out-of-Core DuckDB SQL Audit
        full_stats = con.execute(
            f"""
            SELECT
                COUNT(*) AS total_rows,
                SUM(treatment) AS n_treated,
                SUM(1 - treatment) AS n_control,
                AVG(treatment) AS trt_share,
                AVG(CASE WHEN treatment = 0 THEN visit END) AS ctrl_visit,
                AVG(CASE WHEN treatment = 1 THEN visit END) AS trt_visit,
                AVG(CASE WHEN treatment = 0 THEN conversion END) AS ctrl_conv,
                AVG(CASE WHEN treatment = 1 THEN conversion END) AS trt_conv,
                AVG(CASE WHEN treatment = 1 THEN exposure END) AS trt_exposure_rate
            FROM read_csv_auto('{criteo_path}');
            """
        ).fetchdf().iloc[0].to_dict()

        # Draw reproducible stratified sample (1.5M rows out of 13.98M) cleanly via DuckDB hash ordering
        df = con.execute(
            f"""
            SELECT
                f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11,
                CAST(treatment AS TINYINT) AS treatment,
                CAST(visit AS TINYINT) AS visit,
                CAST(conversion AS TINYINT) AS conversion
            FROM read_csv_auto('{criteo_path}')
            USING SAMPLE reservoir({sample_n} ROWS) REPEATABLE ({seed});
            """
        ).fetchdf()
    finally:
        con.close()

    # Full-dataset SRM test against documented 85% / 15% randomization design
    n_tot = int(full_stats["total_rows"])
    n_t_full, n_c_full = int(full_stats["n_treated"]), int(full_stats["n_control"])
    chi2_srm, p_srm = stats.chisquare([n_t_full, n_c_full], f_exp=[0.85 * n_tot, 0.15 * n_tot])

    feat_cols = [f"f{i}" for i in range(12)]
    # Covariate balance (SMD) on the 1.5M cohort
    t_arr = df["treatment"].to_numpy(dtype=int)
    smds = []
    for col in feat_cols:
        v = df[col].to_numpy(dtype=float)
        vt, vc = v[t_arr == 1], v[t_arr == 0]
        psd = float(np.sqrt(0.5 * (np.var(vt) + np.var(vc))))
        smds.append(abs(float(np.mean(vt) - np.mean(vc))) / max(psd, 1e-12))

    # Deterministic 1,000,000 Train / 500,000 Held-Out Test split
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(df))
    te_idx, tr_idx = perm[:test_n], perm[test_n:]
    X_tr = df.iloc[tr_idx][feat_cols].reset_index(drop=True)
    X_te = df.iloc[te_idx][feat_cols].reset_index(drop=True)
    t_tr, t_te = t_arr[tr_idx], t_arr[te_idx]
    y_v_tr = df.iloc[tr_idx]["visit"].to_numpy(dtype=float)
    y_v_te = df.iloc[te_idx]["visit"].to_numpy(dtype=float)
    y_c_tr = df.iloc[tr_idx]["conversion"].to_numpy(dtype=float)
    y_c_te = df.iloc[te_idx]["conversion"].to_numpy(dtype=float)

    # Fast histogram LightGBM config tuned for 1M rows
    def _fast_lgb_clf(s: int) -> lgb.LGBMClassifier:
        return lgb.LGBMClassifier(
            n_estimators=140,
            learning_rate=0.05,
            num_leaves=31,
            max_depth=6,
            min_child_samples=500,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            random_state=s,
            n_jobs=-1,
            verbose=-1,
        )

    def _fast_lgb_reg(s: int) -> lgb.LGBMRegressor:
        return lgb.LGBMRegressor(
            n_estimators=140,
            learning_rate=0.05,
            num_leaves=31,
            max_depth=6,
            min_child_samples=500,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            random_state=s,
            n_jobs=-1,
            verbose=-1,
        )

    # Fit 5 models on 1,000,000 real Criteo rows (Target: Visit)
    # 1. Naive Propensity
    m_naive = _fast_lgb_clf(42).fit(X_tr, y_v_tr)
    sc_naive = m_naive.predict_proba(X_te)[:, 1]

    # 2. T-Learner (also yields mu0_hat, mu1_hat for DR-OPE!)
    m1 = _fast_lgb_clf(43).fit(X_tr.loc[t_tr == 1], y_v_tr[t_tr == 1])
    m0 = _fast_lgb_clf(44).fit(X_tr.loc[t_tr == 0], y_v_tr[t_tr == 0])
    mu1_te = m1.predict_proba(X_te)[:, 1]
    mu0_te = m0.predict_proba(X_te)[:, 1]
    sc_t = mu1_te - mu0_te

    # 3. S-Learner
    X_tr_s = X_tr.copy(); X_tr_s["__t__"] = t_tr.astype(float)
    X_te_s1 = X_te.copy(); X_te_s1["__t__"] = 1.0
    X_te_s0 = X_te.copy(); X_te_s0["__t__"] = 0.0
    m_s = _fast_lgb_clf(45).fit(X_tr_s, y_v_tr)
    sc_s = m_s.predict_proba(X_te_s1)[:, 1] - m_s.predict_proba(X_te_s0)[:, 1]

    # 4. X-Learner (theoretically ideal for Criteo's 85% / 15% imbalanced treatment!)
    mu0_on_1 = m0.predict_proba(X_tr.loc[t_tr == 1])[:, 1]
    mu1_on_0 = m1.predict_proba(X_tr.loc[t_tr == 0])[:, 1]
    tau1 = _fast_lgb_reg(46).fit(X_tr.loc[t_tr == 1], y_v_tr[t_tr == 1] - mu0_on_1)
    tau0 = _fast_lgb_reg(47).fit(X_tr.loc[t_tr == 0], mu1_on_0 - y_v_tr[t_tr == 0])
    e_const = float(np.mean(t_tr))  # exact RCT propensity 0.85
    sc_x = e_const * tau0.predict(X_te) + (1.0 - e_const) * tau1.predict(X_te)

    # 5. DR-Learner (2-fold cross-fitted AIPW on 1M rows for fast exact orthogonalization)
    half = len(X_tr) // 2
    mu0_oof = np.zeros(len(X_tr))
    mu1_oof = np.zeros(len(X_tr))
    for a_idx, b_idx in [(np.arange(half), np.arange(half, len(X_tr))), (np.arange(half, len(X_tr)), np.arange(half))]:
        fa1 = _fast_lgb_clf(50).fit(X_tr.iloc[a_idx].loc[t_tr[a_idx] == 1], y_v_tr[a_idx][t_tr[a_idx] == 1])
        fa0 = _fast_lgb_clf(51).fit(X_tr.iloc[a_idx].loc[t_tr[a_idx] == 0], y_v_tr[a_idx][t_tr[a_idx] == 0])
        mu1_oof[b_idx] = fa1.predict_proba(X_tr.iloc[b_idx])[:, 1]
        mu0_oof[b_idx] = fa0.predict_proba(X_tr.iloc[b_idx])[:, 1]
    pseudo = (mu1_oof - mu0_oof) + t_tr * (y_v_tr - mu1_oof) / e_const - (1.0 - t_tr) * (y_v_tr - mu0_oof) / (1.0 - e_const)
    m_dr = _fast_lgb_reg(52).fit(X_tr, pseudo)
    sc_dr = m_dr.predict(X_te)

    # Evaluate ALL 5 models on 500,000 Held-Out Real Criteo Users!
    scores_map = {
        "Naive_Propensity": sc_naive,
        "S_Learner": sc_s,
        "T_Learner": sc_t,
        "X_Learner": sc_x,
        "DR_Learner": sc_dr,
    }
    qini_results = {k: compute_qini_and_auuc(y_v_te, t_te, sc) for k, sc in scores_map.items()}

    # Pick top causal model by Qini over random
    causal_keys = ["S_Learner", "T_Learner", "X_Learner", "DR_Learner"]
    best_causal = max(causal_keys, key=lambda k: qini_results[k]["qini_area_over_random"])

    # Paired bootstrap Qini, 300 resamples of the 500k test users
    paired_qini = compare_qini_paired_bootstrap(
        y_v_te, t_te, scores_map[best_causal], sc_naive, n_boot=300, seed=42
    )

    # Uplift by predicted decile and CATE calibration on the 500k held-out users
    cal_res = compute_cate_calibration(y_v_te, t_te, scores_map[best_causal], n_bins=10)
    decile_df = pd.DataFrame(cal_res["deciles"])

    # Also evaluate Conversion Uplift (with same best causal ranker vs Conversion X-Learner)
    mc1 = _fast_lgb_clf(61).fit(X_tr.loc[t_tr == 1], y_c_tr[t_tr == 1])
    mc0 = _fast_lgb_clf(62).fit(X_tr.loc[t_tr == 0], y_c_tr[t_tr == 0])
    sc_conv_x = e_const * _fast_lgb_reg(63).fit(
        X_tr.loc[t_tr == 0], mc1.predict_proba(X_tr.loc[t_tr == 0])[:, 1] - y_c_tr[t_tr == 0]
    ).predict(X_te) + (1.0 - e_const) * _fast_lgb_reg(64).fit(
        X_tr.loc[t_tr == 1], y_c_tr[t_tr == 1] - mc0.predict_proba(X_tr.loc[t_tr == 1])[:, 1]
    ).predict(X_te)
    sc_conv_naive = _fast_lgb_clf(65).fit(X_tr, y_c_tr).predict_proba(X_te)[:, 1]
    qini_conv_x = compute_qini_and_auuc(y_c_te, t_te, sc_conv_x)
    qini_conv_naive = compute_qini_and_auuc(y_c_te, t_te, sc_conv_naive)

    # Held-Out SNIPS & DR-OPE Policy Evaluation across Budget Caps (20%, 30%, 50% of 500k users)
    arm_props = {0: float(np.mean(t_te == 0)), 1: float(np.mean(t_te == 1))}
    mu_hat_mat = np.column_stack([mu0_te, mu1_te])
    zero_cost_obs = np.zeros(test_n, dtype=float)
    zero_cost_mat = np.zeros((test_n, 2), dtype=float)

    budget_policy_rows = []
    for cap_pct in [0.20, 0.30, 0.50]:
        k_cap = int(test_n * cap_pct)
        # Causal top-k% vs Naive top-k% vs Random k%
        p_causal = np.zeros(test_n, dtype=int)
        p_causal[np.argsort(-scores_map[best_causal])[:k_cap]] = 1
        p_naive = np.zeros(test_n, dtype=int)
        p_naive[np.argsort(-sc_naive)[:k_cap]] = 1
        p_rand = np.zeros(test_n, dtype=int)
        p_rand[rng.choice(test_n, size=k_cap, replace=False)] = 1

        dr_c, if_c = evaluate_policy_dr_ope(p_causal, t_te, y_v_te, zero_cost_obs, mu_hat_mat, zero_cost_mat, arm_props, outcome_scale=100.0)
        dr_n, if_n = evaluate_policy_dr_ope(p_naive, t_te, y_v_te, zero_cost_obs, mu_hat_mat, zero_cost_mat, arm_props, outcome_scale=100.0)
        dr_r, if_r = evaluate_policy_dr_ope(p_rand, t_te, y_v_te, zero_cost_obs, mu_hat_mat, zero_cost_mat, arm_props, outcome_scale=100.0)
        sn_c, _ = evaluate_policy_snips(p_causal, t_te, y_v_te, zero_cost_obs, arm_props, outcome_scale=100.0)

        pair_c_vs_n = compare_policies_paired(dr_c["inc_net_per_user"], if_c, dr_n["inc_net_per_user"], if_n)
        pair_c_vs_r = compare_policies_paired(dr_c["inc_net_per_user"], if_c, dr_r["inc_net_per_user"], if_r)
        budget_policy_rows.append(
            {
                "targeting_cap_pct": int(cap_pct * 100),
                "causal_inc_visits_per_100": round(dr_c["inc_net_per_user"], 4),
                "causal_ci95": [round(dr_c["ci95_per_user_low"], 4), round(dr_c["ci95_per_user_high"], 4)],
                "naive_inc_visits_per_100": round(dr_n["inc_net_per_user"], 4),
                "random_inc_visits_per_100": round(dr_r["inc_net_per_user"], 4),
                "lift_vs_naive_pct": round((dr_c["inc_net_per_user"] - dr_n["inc_net_per_user"]) / max(abs(dr_n["inc_net_per_user"]), 1e-9) * 100.0, 2),
                "lift_vs_random_pct": round((dr_c["inc_net_per_user"] - dr_r["inc_net_per_user"]) / max(abs(dr_r["inc_net_per_user"]), 1e-9) * 100.0, 2),
                "paired_vs_naive_p": pair_c_vs_n["p_value"],
                "paired_vs_naive_sig_005": pair_c_vs_n["stat_sig_005"],
                "paired_vs_random_p": pair_c_vs_r["p_value"],
                "dr_ope_se_reduction_vs_snips_pct": round((1.0 - dr_c["se_per_user"] / max(sn_c["se_per_user"], 1e-9)) * 100.0, 2),
            }
        )

    # Solver time. The budget is half of what the unconstrained assignment would cost, so that it binds. With a
    # slack budget the solver returns after one pass (this is where an earlier "1M users in 21.1 ms" came from).
    exp_gmv_500k = np.column_stack([np.zeros(test_n), scores_map[best_causal] * 10.0])
    exp_cost_500k = np.column_stack([np.zeros(test_n), 0.08 + 0.15 * mu1_te])
    _, free = solve_lagrangian_dual(exp_gmv_500k, exp_cost_500k, budget=np.inf, gross_margin=1.0)
    budget_500k = 0.5 * float(free["expected_cost_used"])
    _, dual_500k = solve_lagrangian_dual(exp_gmv_500k, exp_cost_500k, budget=budget_500k, gross_margin=1.0)
    _, dual_1m = solve_lagrangian_dual(
        np.vstack([exp_gmv_500k, exp_gmv_500k]),
        np.vstack([exp_cost_500k, exp_cost_500k]),
        budget=2 * budget_500k,
        gross_margin=1.0,
    )

    model_table = [
        {
            "model": m,
            "visit_qini_over_random": qini_results[m]["qini_area_over_random"],
            "visit_qini_norm": qini_results[m]["qini_coeff_norm"],
            "visit_auuc_over_random": qini_results[m]["auuc_over_random_per_user"],
            "visit_uplift_top10pct_pp": round(qini_results[m]["uplift_at_10pct"] * 100, 3),
            "visit_uplift_top20pct_pp": round(qini_results[m]["uplift_at_20pct"] * 100, 3),
            "visit_uplift_top30pct_pp": round(qini_results[m]["uplift_at_30pct"] * 100, 3),
        }
        for m in scores_map.keys()
    ]

    return {
        "full_13_98m_audit": {
            "total_rows": n_tot,
            "n_treated": n_t_full,
            "n_control": n_c_full,
            "treatment_rate": round(float(full_stats["trt_share"]), 5),
            "srm_vs_85_15_p": round(float(p_srm), 4),
            "ctrl_visit_pct": round(float(full_stats["ctrl_visit"]) * 100, 3),
            "trt_visit_pct": round(float(full_stats["trt_visit"]) * 100, 3),
            "visit_ate_pp": round((float(full_stats["trt_visit"]) - float(full_stats["ctrl_visit"])) * 100, 3),
            "ctrl_conv_pct": round(float(full_stats["ctrl_conv"]) * 100, 4),
            "trt_conv_pct": round(float(full_stats["trt_conv"]) * 100, 4),
            "conv_ate_pp": round((float(full_stats["trt_conv"]) - float(full_stats["ctrl_conv"])) * 100, 4),
            "max_abs_smd_12_features": round(float(max(smds)), 5),
        },
        "experiment_split": {"train_n": int(len(X_tr)), "heldout_test_n": int(test_n)},
        "best_causal_model_visit": best_causal,
        "visit_model_comparison": model_table,
        "visit_qini_curves": {
            k: {
                "curve_x": qini_results[k]["curve_x"],
                "curve_qini": qini_results[k]["curve_qini"],
                "curve_random": qini_results[k]["curve_random"],
                "qini_area_over_random": qini_results[k]["qini_area_over_random"],
                "uplift_at_20pct": qini_results[k]["uplift_at_20pct"],
            }
            for k in scores_map.keys()
        },
        "paired_bootstrap_qini_best_vs_naive": paired_qini,
        "conversion_uplift_comparison": {
            "x_learner_conv_qini_over_random": qini_conv_x["qini_area_over_random"],
            "naive_conv_qini_over_random": qini_conv_naive["qini_area_over_random"],
            "x_learner_conv_uplift_top20pct_pp": round(qini_conv_x["uplift_at_20pct"] * 100, 4),
            "naive_conv_uplift_top20pct_pp": round(qini_conv_naive["uplift_at_20pct"] * 100, 4),
        },
        "cate_calibration": cal_res,
        "budget_policy_drope_comparison": budget_policy_rows,
        "lagrangian_dual_1m_benchmark": {
            "solve_500k_users_ms": dual_500k["solve_ms"],
            "solve_1m_users_ms": dual_1m["solve_ms"],
            "solver_status": dual_1m["status"],
            "budget_utilization_pct": dual_1m["budget_utilization_pct"],
        },
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }
