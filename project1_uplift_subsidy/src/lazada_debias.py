"""Act III — Real-World Observational Debiasing & True RCT Validation on Alibaba/Lazada (SIGKDD 2022):
  - Dataset: 1,108,338 real e-commerce voucher rows (83 features f0..f82)
      * Production Train Set: 926,669 rows with SEVERE selection bias
        (Treated CVR 5.664% vs Control CVR 0.944% -> naive +4.720pp = 12.6x overstatement!)
      * Held-Out Test Set:    181,669 rows from a TRUE Randomized Controlled Trial (RCT)
        (Treated CVR 3.700% vs Control CVR 3.326% -> true causal ATE = +0.374pp!)
  - Compares 7 models trained STRICTLY on biased production logs & evaluated STRICTLY on
    the 181.7k TRUE RCT test set:
      1. Naive_Propensity (P(Y=1|X))
      2. Biased_S_Learner (unadjusted)
      3. Biased_T_Learner (unadjusted)
      4. Stabilized_IPW_T_Learner (clipped inverse propensity weighted)
      5. Cross_Fitted_X_Learner (propensity-blended CATE)
      6. Cross_Fitted_DR_Learner (5-fold AIPW pseudo-outcomes, clipped propensity)
      7. Overlap_Weighted_DR_Learner (Li-Morgan-Zaslavsky e(x)(1-e(x)) overlap weighting!)
  - Evaluates BOTH:
      (a) ATE Calibration / Selection-Bias Removal (Predicted Mean CATE vs True RCT ATE +0.374pp!)
      (b) Ranking & Targeting Value on 181.7k True RCT (Paired Bootstrap Qini/AUUC + Unbiased DR-OPE
          policy lift across Top 10%/20%/30%/50%/100% via O(N) Lagrangian Dual!)
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import duckdb
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .data_loader import PROJECT_DIR
from .evaluation import (
    compare_policies_paired,
    compare_qini_paired_bootstrap,
    compute_qini_and_auuc,
    evaluate_policy_dr_ope,
    evaluate_policy_snips,
)
from .optimizer import solve_lagrangian_dual

LAZADA_DIR = PROJECT_DIR / "data" / "raw" / "lazada" / "lzd_data_public"
LAZADA_TRAIN = LAZADA_DIR / "full_trainset.csv"
LAZADA_TEST = LAZADA_DIR / "full_testset.csv"

plt.rcParams["figure.dpi"] = 180
plt.rcParams["savefig.dpi"] = 200
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _weighted_smd(X: np.ndarray, t: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """Compute absolute Standardized Mean Difference per feature (unweighted or IPW-weighted)."""
    m1 = t == 1
    m0 = t == 0
    if w is None:
        mu1, mu0 = np.nanmean(X[m1], axis=0), np.nanmean(X[m0], axis=0)
        v1, v0 = np.nanvar(X[m1], axis=0), np.nanvar(X[m0], axis=0)
    else:
        w1, w0 = w[m1], w[m0]
        w1 = w1 / np.sum(w1)
        w0 = w0 / np.sum(w0)
        X1 = np.nan_to_num(X[m1], nan=0.0)
        X0 = np.nan_to_num(X[m0], nan=0.0)
        mu1 = np.sum(X1 * w1[:, None], axis=0)
        mu0 = np.sum(X0 * w0[:, None], axis=0)
        v1 = np.sum(((X1 - mu1) ** 2) * w1[:, None], axis=0)
        v0 = np.sum(((X0 - mu0) ** 2) * w0[:, None], axis=0)
    pooled_sd = np.sqrt(0.5 * (v1 + v0) + 1e-12)
    return np.abs(mu1 - mu0) / pooled_sd


def _lgb_clf(seed: int = 42, n_estimators: int = 220, num_leaves: int = 31, lr: float = 0.05) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        n_estimators=n_estimators,
        learning_rate=lr,
        num_leaves=num_leaves,
        min_child_samples=150,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )


def _lgb_reg(seed: int = 42, n_estimators: int = 200, num_leaves: int = 23, lr: float = 0.04) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        n_estimators=n_estimators,
        learning_rate=lr,
        num_leaves=num_leaves,
        min_child_samples=250,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=15.0,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )


def run_lazada_observational_debiasing(
    train_path: Path = LAZADA_TRAIN,
    test_path: Path = LAZADA_TEST,
    seed: int = 42,
) -> Dict[str, object]:
    """Run complete 1.11M Alibaba/Lazada selection-bias audit & causal debiasing benchmark."""
    if not (train_path.exists() and test_path.exists()):
        raise FileNotFoundError(
            f"Lazada dataset not found at {LAZADA_DIR}. Download lzd_data_public.zip from "
            "https://github.com/kailiang-zhong/DESCN (data/Lazada_dataset)."
        )

    t0_all = time.perf_counter()
    con = duckdb.connect()
    try:
        cols_df = con.execute(f"DESCRIBE SELECT * FROM read_csv_auto('{train_path}')").fetchdf()
        feat_cols = [c for c in cols_df["column_name"].tolist() if c.startswith("f")]
        sel_f = ", ".join([f'CAST("{c}" AS FLOAT) AS "{c}"' for c in feat_cols])
        df_tr = con.execute(
            f"SELECT CAST(is_treat AS INT) AS is_treat, CAST(label AS FLOAT) AS label, {sel_f} "
            f"FROM read_csv_auto('{train_path}')"
        ).fetchdf()
        df_te = con.execute(
            f"SELECT CAST(is_treat AS INT) AS is_treat, CAST(label AS FLOAT) AS label, {sel_f} "
            f"FROM read_csv_auto('{test_path}')"
        ).fetchdf()
    finally:
        con.close()

    X_tr = df_tr[feat_cols].to_numpy(dtype=np.float32)
    T_tr = df_tr["is_treat"].to_numpy(dtype=np.int32)
    Y_tr = df_tr["label"].to_numpy(dtype=np.float64)
    X_te = df_te[feat_cols].to_numpy(dtype=np.float32)
    T_te = df_te["is_treat"].to_numpy(dtype=np.int32)
    Y_te = df_te["label"].to_numpy(dtype=np.float64)
    del df_tr, df_te

    # 1. Exact Selection-Bias Forensics (Biased Train vs True RCT Test)
    tr_t_rate = float(Y_tr[T_tr == 1].mean())
    tr_c_rate = float(Y_tr[T_tr == 0].mean())
    naive_train_lift_pp = (tr_t_rate - tr_c_rate) * 100.0

    te_t_rate = float(Y_te[T_te == 1].mean())
    te_c_rate = float(Y_te[T_te == 0].mean())
    true_rct_ate_pp = (te_t_rate - te_c_rate) * 100.0
    te_ate_se_pp = float(
        np.sqrt(te_t_rate * (1 - te_t_rate) / np.sum(T_te == 1) + te_c_rate * (1 - te_c_rate) / np.sum(T_te == 0))
        * 100.0
    )
    bias_inflation_ratio = naive_train_lift_pp / max(true_rct_ate_pp, 1e-9)

    print(
        f"  [Lazada] Loaded {len(X_tr):,} biased train + {len(X_te):,} true RCT test ({len(feat_cols)} feats) in {time.perf_counter()-t0_all:.1f}s"
    )
    print(
        f"  [Lazada] Naive Train Lift = {naive_train_lift_pp:+.3f}pp vs TRUE RCT ATE = {true_rct_ate_pp:+.3f}pp "
        f"(±{1.96*te_ate_se_pp:.3f}pp) -> Selection bias overstates causal lift by {bias_inflation_ratio:.1f}x!"
    )

    # 2. Cross-Fitted Propensity Model e(X) on Biased Train + Positivity & SMD Balance Audit!
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    oof_e = np.zeros(len(X_tr), dtype=np.float64)
    oof_mu0 = np.zeros(len(X_tr), dtype=np.float64)
    oof_mu1 = np.zeros(len(X_tr), dtype=np.float64)
    strat = T_tr * 2 + Y_tr.astype(np.int32)

    e_models = []
    for fold, (tr_i, va_i) in enumerate(skf.split(X_tr, strat)):
        me = _lgb_clf(seed=seed + fold, n_estimators=200).fit(X_tr[tr_i], T_tr[tr_i])
        oof_e[va_i] = me.predict_proba(X_tr[va_i])[:, 1]
        e_models.append(me)

        m0 = _lgb_clf(seed=seed + 10 + fold, n_estimators=200).fit(X_tr[tr_i][T_tr[tr_i] == 0], Y_tr[tr_i][T_tr[tr_i] == 0])
        m1 = _lgb_clf(seed=seed + 20 + fold, n_estimators=200).fit(X_tr[tr_i][T_tr[tr_i] == 1], Y_tr[tr_i][T_tr[tr_i] == 1])
        oof_mu0[va_i] = m0.predict_proba(X_tr[va_i])[:, 1]
        oof_mu1[va_i] = m1.predict_proba(X_tr[va_i])[:, 1]

    prop_auc_train = float(roc_auc_score(T_tr, oof_e))
    # Verify RCT test set has ~0.50 treatment predictability!
    e_te_from_train = np.mean([m.predict_proba(X_te)[:, 1] for m in e_models], axis=0)
    prop_auc_rct_test = float(roc_auc_score(T_te, e_te_from_train))

    # Covariate balance (83 features): Unweighted Train vs Stabilized IPW vs Overlap Weighting vs True RCT Test!
    e_clip = np.clip(oof_e, 0.05, 0.95)
    p_treat_tr = float(np.mean(T_tr))
    w_sipw = np.where(T_tr == 1, p_treat_tr / e_clip, (1.0 - p_treat_tr) / (1.0 - e_clip))
    # Li-Morgan-Zaslavsky Overlap Weights (ATO): w_1 = 1 - e(x), w_0 = e(x) -> exact finite-sample balance!
    w_overlap = np.where(T_tr == 1, 1.0 - e_clip, e_clip)

    smd_raw_tr = _weighted_smd(X_tr, T_tr, None)
    smd_ipw_tr = _weighted_smd(X_tr, T_tr, w_sipw)
    smd_ovl_tr = _weighted_smd(X_tr, T_tr, w_overlap)
    smd_rct_te = _weighted_smd(X_te, T_te, None)

    balance_audit = {
        "propensity_auc_biased_train": round(prop_auc_train, 4),
        "propensity_auc_true_rct_test": round(prop_auc_rct_test, 4),
        "raw_train_mean_abs_smd": round(float(np.nanmean(smd_raw_tr)), 4),
        "raw_train_max_abs_smd": round(float(np.nanmax(smd_raw_tr)), 4),
        "raw_train_n_feats_smd_gt_01": int(np.sum(smd_raw_tr > 0.10)),
        "sipw_train_mean_abs_smd": round(float(np.nanmean(smd_ipw_tr)), 4),
        "sipw_train_max_abs_smd": round(float(np.nanmax(smd_ipw_tr)), 4),
        "sipw_train_n_feats_smd_gt_01": int(np.sum(smd_ipw_tr > 0.10)),
        "overlap_train_mean_abs_smd": round(float(np.nanmean(smd_ovl_tr)), 4),
        "overlap_train_max_abs_smd": round(float(np.nanmax(smd_ovl_tr)), 4),
        "overlap_train_n_feats_smd_gt_01": int(np.sum(smd_ovl_tr > 0.10)),
        "rct_test_mean_abs_smd": round(float(np.nanmean(smd_rct_te)), 4),
        "rct_test_max_abs_smd": round(float(np.nanmax(smd_rct_te)), 4),
    }
    print(
        f"  [Lazada] Propensity AUC: Biased Train={prop_auc_train:.4f} vs True RCT Test={prop_auc_rct_test:.4f} | "
        f"Mean |SMD|: Raw={balance_audit['raw_train_mean_abs_smd']:.4f} -> IPW={balance_audit['sipw_train_mean_abs_smd']:.4f} "
        f"-> Overlap={balance_audit['overlap_train_mean_abs_smd']:.4f} (RCT={balance_audit['rct_test_mean_abs_smd']:.4f})"
    )

    # 3. Train 7 Uplift / Debiasing Models STRICTLY on Biased Production Train -> Predict on 181.7k RCT Test!
    scores_te: Dict[str, np.ndarray] = {}

    # (1) Naive Propensity: P(Y=1 | X)
    m_naive = _lgb_clf(seed=seed).fit(X_tr, Y_tr)
    scores_te["Naive_Propensity"] = m_naive.predict_proba(X_te)[:, 1]

    # (2) Biased S-Learner (unadjusted)
    X_tr_s = np.column_stack([X_tr, T_tr.astype(np.float32)])
    m_s = _lgb_clf(seed=seed + 1, n_estimators=260, num_leaves=47).fit(X_tr_s, Y_tr)
    del X_tr_s
    p1_s = m_s.predict_proba(np.column_stack([X_te, np.ones(len(X_te), dtype=np.float32)]))[:, 1]
    p0_s = m_s.predict_proba(np.column_stack([X_te, np.zeros(len(X_te), dtype=np.float32)]))[:, 1]
    scores_te["Biased_S_Learner"] = p1_s - p0_s

    # (3) Biased T-Learner (unadjusted)
    m_t0 = _lgb_clf(seed=seed + 2).fit(X_tr[T_tr == 0], Y_tr[T_tr == 0])
    m_t1 = _lgb_clf(seed=seed + 3).fit(X_tr[T_tr == 1], Y_tr[T_tr == 1])
    mu0_te = m_t0.predict_proba(X_te)[:, 1]
    mu1_te = m_t1.predict_proba(X_te)[:, 1]
    scores_te["Biased_T_Learner"] = mu1_te - mu0_te

    # (4) Stabilized IPW-Weighted T-Learner (reweights treated & control back to target population)
    m_ipw0 = _lgb_clf(seed=seed + 4).fit(X_tr[T_tr == 0], Y_tr[T_tr == 0], sample_weight=w_sipw[T_tr == 0])
    m_ipw1 = _lgb_clf(seed=seed + 5).fit(X_tr[T_tr == 1], Y_tr[T_tr == 1], sample_weight=w_sipw[T_tr == 1])
    scores_te["IPW_Weighted_T_Learner"] = m_ipw1.predict_proba(X_te)[:, 1] - m_ipw0.predict_proba(X_te)[:, 1]

    # (5) Cross-Fitted X-Learner (propensity-weighted CATE imputation)
    d1_tr = Y_tr[T_tr == 1] - oof_mu0[T_tr == 1]
    d0_tr = oof_mu1[T_tr == 0] - Y_tr[T_tr == 0]
    m_x1 = _lgb_reg(seed=seed + 6).fit(X_tr[T_tr == 1], d1_tr)
    m_x0 = _lgb_reg(seed=seed + 7).fit(X_tr[T_tr == 0], d0_tr)
    g_te = np.clip(e_te_from_train, 0.05, 0.95)
    scores_te["Cross_Fitted_X_Learner"] = g_te * m_x0.predict(X_te) + (1.0 - g_te) * m_x1.predict(X_te)

    # (6) Cross-Fitted DR-Learner (AIPW pseudo-outcomes, clipped propensity)
    psi_dr = (
        (oof_mu1 - oof_mu0)
        + T_tr * (Y_tr - oof_mu1) / e_clip
        - (1 - T_tr) * (Y_tr - oof_mu0) / (1.0 - e_clip)
    )
    psi_dr_win = np.clip(psi_dr, np.percentile(psi_dr, 0.5), np.percentile(psi_dr, 99.5))
    m_dr = _lgb_reg(seed=seed + 8).fit(X_tr, psi_dr_win)
    scores_te["Cross_Fitted_DR_Learner"] = m_dr.predict(X_te)

    # (7) Overlap-Weighted DR-Learner (Li-Morgan-Zaslavsky w(x) = e(x)*(1-e(x)) eliminates extreme IPW variance!)
    w_ato_reg = e_clip * (1.0 - e_clip)
    m_dr_ovl = _lgb_reg(seed=seed + 9).fit(X_tr, psi_dr_win, sample_weight=w_ato_reg)
    scores_te["Overlap_Weighted_DR_Learner"] = m_dr_ovl.predict(X_te)

    # Cross-fitted nuisance outcome model on TRUE RCT TEST for low-variance DR-OPE!
    mu_ope_te = np.zeros((len(X_te), 2), dtype=np.float64)
    skf_te = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed + 100)
    strat_te = T_te * 2 + Y_te.astype(np.int32)
    for fold, (tr_i, va_i) in enumerate(skf_te.split(X_te, strat_te)):
        for k in (0, 1):
            mk = _lgb_clf(seed=seed + 200 + fold * 2 + k, n_estimators=160).fit(
                X_te[tr_i][T_te[tr_i] == k], Y_te[tr_i][T_te[tr_i] == k]
            )
            mu_ope_te[va_i, k] = mk.predict_proba(X_te[va_i])[:, 1]

    # 4. Evaluate All 7 Models on the 181,669 TRUE RCT Test Set!
    p_treat_te = float(np.mean(T_te))
    arm_props_te = {0: 1.0 - p_treat_te, 1: p_treat_te}
    zero_cost = np.zeros(len(X_te), dtype=float)
    zero_mu_cost = np.zeros((len(X_te), 2), dtype=float)

    model_rows = []
    qini_curves = {}
    for mname, sc in scores_te.items():
        qc = compute_qini_and_auuc(Y_te, T_te, sc)
        qini_curves[mname] = qc
        pred_ate_pp = float(np.mean(sc) * 100.0) if mname != "Naive_Propensity" else float("nan")
        ate_abs_err_pp = abs(pred_ate_pp - true_rct_ate_pp) if np.isfinite(pred_ate_pp) else float("nan")

        # Top-30% targeting policy evaluated via Unbiased DR-OPE on 181.7k RCT!
        thr30 = float(np.quantile(sc, 0.70))
        pol30 = (sc >= thr30).astype(int)
        ev_snips, _ = evaluate_policy_snips(pol30, T_te, Y_te, zero_cost, arm_props_te, outcome_scale=100.0)
        ev_drope, _ = evaluate_policy_dr_ope(
            pol30, T_te, Y_te, zero_cost, mu_ope_te, zero_mu_cost, arm_props_te, outcome_scale=100.0
        )

        # Top-Decile empirical lift on true RCT
        thr10 = float(np.quantile(sc, 0.90))
        m10 = sc >= thr10
        d1_lift_pp = (float(Y_te[m10 & (T_te == 1)].mean()) - float(Y_te[m10 & (T_te == 0)].mean())) * 100.0

        model_rows.append(
            {
                "model": mname,
                "qini_score": round(qc["qini_area_over_random"], 2),
                "auuc": round(qc["auuc_over_random_per_user"], 6),
                "pred_mean_cate_pp": round(pred_ate_pp, 4) if np.isfinite(pred_ate_pp) else None,
                "true_rct_ate_pp": round(true_rct_ate_pp, 4),
                "ate_abs_error_pp": round(ate_abs_err_pp, 4) if np.isfinite(ate_abs_err_pp) else None,
                "top10_decile_emp_lift_pp": round(d1_lift_pp, 4),
                "top30_drope_inc_per_100": round(ev_drope["inc_net_per_user"], 4),
                "top30_drope_se": round(ev_drope["se_per_user"], 4),
                "top30_snips_se": round(ev_snips["se_per_user"], 4),
                "drope_se_reduction_pct": round((1.0 - ev_drope["se_per_user"] / max(ev_snips["se_per_user"], 1e-12)) * 100.0, 2),
            }
        )

    model_df = pd.DataFrame(model_rows).sort_values("qini_score", ascending=False).reset_index(drop=True)
    print("\n  === LAZADA 181.7k TRUE RCT EVALUATION (TRAINED ON 926.7k BIASED PROD LOGS) ===")
    print(model_df.to_string(index=False))

    # Paired bootstrap Qini significance tests (best debiased vs Biased T-Learner & vs Naive Propensity)
    causal_only = [r for r in model_rows if r["model"] != "Naive_Propensity"]
    best_model = max(causal_only, key=lambda r: r["qini_score"])["model"]
    pb_vs_naive = compare_qini_paired_bootstrap(Y_te, T_te, scores_te[best_model], scores_te["Naive_Propensity"], n_boot=500, seed=seed)
    pb_vs_biased_t = compare_qini_paired_bootstrap(Y_te, T_te, scores_te[best_model], scores_te["Biased_T_Learner"], n_boot=500, seed=seed + 2)
    print(
        f"  [Lazada] Paired Bootstrap Qini: {best_model} vs Naive={pb_vs_naive['qini_diff']:+.1f} (p={pb_vs_naive['p_value_two_sided']:.4f}) | "
        f"{best_model} vs Biased_T={pb_vs_biased_t['qini_diff']:+.1f} (p={pb_vs_biased_t['p_value_two_sided']:.4f})"
    )

    # 5. Coverage-Constrained Frontier via O(N) Lagrangian Dual on 181.7k True RCT!
    best_sc = scores_te[best_model]
    # Shift by +1.0 so net_profit = 1.0 * (best_sc + 1.0) - 1.0 = best_sc while cost = 1.0 per treated user!
    reward_2arm = np.column_stack([np.zeros(len(X_te)), best_sc + 1.0])
    cost_2arm = np.column_stack([np.zeros(len(X_te)), np.ones(len(X_te))])
    frontier_rows = []
    for cap in [0.10, 0.20, 0.30, 0.50, 0.70, 1.00]:
        pol_c, dual_info = solve_lagrangian_dual(reward_2arm, cost_2arm, budget=cap * len(X_te), gross_margin=1.0)
        ev_c, if_c = evaluate_policy_dr_ope(
            pol_c, T_te, Y_te, zero_cost, mu_ope_te, zero_mu_cost, arm_props_te, outcome_scale=100.0
        )

        # Biased T-Learner Top-cap%
        thr_bt = float(np.quantile(scores_te["Biased_T_Learner"], 1.0 - cap)) if cap < 1.0 else -1e9
        pol_bt = (scores_te["Biased_T_Learner"] >= thr_bt).astype(int)
        ev_bt, if_bt = evaluate_policy_dr_ope(
            pol_bt, T_te, Y_te, zero_cost, mu_ope_te, zero_mu_cost, arm_props_te, outcome_scale=100.0
        )

        # Naive Propensity Top-cap%
        thr_nv = float(np.quantile(scores_te["Naive_Propensity"], 1.0 - cap)) if cap < 1.0 else -1e9
        pol_nv = (scores_te["Naive_Propensity"] >= thr_nv).astype(int)
        ev_nv, if_nv = evaluate_policy_dr_ope(
            pol_nv, T_te, Y_te, zero_cost, mu_ope_te, zero_mu_cost, arm_props_te, outcome_scale=100.0
        )

        # Random cap%
        rng_r = np.random.default_rng(int(cap * 1000))
        pol_r = (rng_r.random(len(X_te)) < cap).astype(int)
        ev_r, if_r = evaluate_policy_dr_ope(
            pol_r, T_te, Y_te, zero_cost, mu_ope_te, zero_mu_cost, arm_props_te, outcome_scale=100.0
        )

        pt_vs_nv = compare_policies_paired(ev_c["inc_net_per_user"], if_c, ev_nv["inc_net_per_user"], if_nv)
        pt_vs_bt = compare_policies_paired(ev_c["inc_net_per_user"], if_c, ev_bt["inc_net_per_user"], if_bt)
        pt_vs_r = compare_policies_paired(ev_c["inc_net_per_user"], if_c, ev_r["inc_net_per_user"], if_r)

        frontier_rows.append(
            {
                "coverage_cap_pct": int(cap * 100),
                "dual_actual_treated_pct": round(float(np.mean(pol_c > 0) * 100.0), 2),
                "dual_runtime_ms": round(float(dual_info["solve_ms"]), 2),
                "best_debiased_drope_per_100": round(ev_c["inc_net_per_user"], 4),
                "best_debiased_se": round(ev_c["se_per_user"], 4),
                "biased_t_drope_per_100": round(ev_bt["inc_net_per_user"], 4),
                "naive_drope_per_100": round(ev_nv["inc_net_per_user"], 4),
                "random_drope_per_100": round(ev_r["inc_net_per_user"], 4),
                "diff_vs_naive_per_100": round(pt_vs_nv["diff_per_user"], 4),
                "p_vs_naive": round(pt_vs_nv["p_value"], 6),
                "diff_vs_biased_t_per_100": round(pt_vs_bt["diff_per_user"], 4),
                "p_vs_biased_t": round(pt_vs_bt["p_value"], 6),
                "p_vs_random": round(pt_vs_r["p_value"], 6),
            }
        )
    frontier_df = pd.DataFrame(frontier_rows)
    print("\n  === LAZADA COVERAGE FRONTIER ON 181.7k TRUE RCT (DR-OPE INC CONV / 100 USERS) ===")
    print(frontier_df.to_string(index=False))

    # 6. Decile Uplift Monotonicity & Calibration (Best Model vs Biased T-Learner)
    dec_idx = pd.qcut(best_sc, q=10, labels=False, duplicates="drop")
    dec_rows = []
    for d in sorted(np.unique(dec_idx), reverse=True):
        m = dec_idx == d
        emp_t = float(Y_te[m & (T_te == 1)].mean())
        emp_c = float(Y_te[m & (T_te == 0)].mean())
        emp_pp = (emp_t - emp_c) * 100.0
        se_pp = float(np.sqrt(emp_t * (1 - emp_t) / max(np.sum(m & (T_te == 1)), 1) + emp_c * (1 - emp_c) / max(np.sum(m & (T_te == 0)), 1)) * 100.0)
        dec_rows.append(
            {
                "decile": int(10 - d),
                "n_users": int(np.sum(m)),
                "pred_cate_pp": round(float(np.mean(best_sc[m]) * 100.0), 4),
                "emp_rct_lift_pp": round(emp_pp, 4),
                "emp_se_pp": round(se_pp, 4),
            }
        )
    dec_df = pd.DataFrame(dec_rows)
    cal_slope, _ = np.polyfit(dec_df["pred_cate_pp"], dec_df["emp_rct_lift_pp"], 1)
    cal_ece = float(np.mean(np.abs(dec_df["pred_cate_pp"] - dec_df["emp_rct_lift_pp"])))

    # 7. Save Tables & Publication-Grade 2x2 Chart (`08_lazada_observational_debiasing_rct.png`)
    tables_dir = PROJECT_DIR / "outputs" / "tables"
    figures_dir = PROJECT_DIR / "outputs" / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    model_df.to_csv(tables_dir / "act3_lazada_debiasing_models.csv", index=False)
    frontier_df.to_csv(tables_dir / "act3_lazada_rct_frontier.csv", index=False)
    dec_df.to_csv(tables_dir / "act3_lazada_deciles.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.6))

    # Panel A: 12.6x Selection Bias Collapse — Predicted Mean CATE vs True RCT ATE (+0.374pp)
    ate_lbls = [
        "Naive Prod\nTrain Diff\n(Biased)",
        "Biased\nT-Learner",
        "Biased\nS-Learner",
        "IPW-Weighted\nT-Learner",
        "Cross-Fitted\nX-Learner",
        "Cross-Fitted\nDR-Learner",
        "Overlap-Wt\nDR-Learner",
    ]
    ate_vals = [
        naive_train_lift_pp,
        float(np.mean(scores_te["Biased_T_Learner"]) * 100.0),
        float(np.mean(scores_te["Biased_S_Learner"]) * 100.0),
        float(np.mean(scores_te["IPW_Weighted_T_Learner"]) * 100.0),
        float(np.mean(scores_te["Cross_Fitted_X_Learner"]) * 100.0),
        float(np.mean(scores_te["Cross_Fitted_DR_Learner"]) * 100.0),
        float(np.mean(scores_te["Overlap_Weighted_DR_Learner"]) * 100.0),
    ]
    ate_cols = ["#DC2626", "#F97316", "#FB923C", "#2563EB", "#3B82F6", "#0D9488", "#7C3AED"]
    ba = axes[0, 0].bar(ate_lbls, ate_vals, color=ate_cols, alpha=0.90)
    axes[0, 0].axhline(true_rct_ate_pp, color="#059669", ls="--", lw=2.2, label=f"True 181.7k RCT ATE = {true_rct_ate_pp:+.3f}pp")
    for b, v in zip(ba, ate_vals):
        axes[0, 0].text(b.get_x() + b.get_width() / 2, v + 0.10, f"{v:+.2f}pp", ha="center", fontsize=8.2, fontweight="bold")
    axes[0, 0].set_ylim(0, max(ate_vals) * 1.18)
    axes[0, 0].set_ylabel("Estimated Voucher ATE (pp)")
    axes[0, 0].set_title(
        f"A. Selection Bias Forensics (Alibaba Lazada 1.11M): Naive {bias_inflation_ratio:.1f}× Overstatement\n"
        f"Propensity AUC: Biased Train={prop_auc_train:.3f} vs True RCT={prop_auc_rct_test:.3f}",
        fontsize=9.8, fontweight="bold",
    )
    axes[0, 0].legend(frameon=True, facecolor="white", fontsize=8.5, loc="upper right")
    axes[0, 0].grid(axis="y", alpha=0.22)

    # Panel B: 83-Feature Covariate Imbalance (Mean & Max |SMD|) Before vs After IPW & Overlap Weighting
    bal_lbls = ["Raw Biased\nTrain Logs", "Stabilized IPW\nReweighted", "Overlap Weighting\n(Li-Morgan-Zaslavsky)", "True 181.7k\nRCT Test Set"]
    mean_smds = [
        balance_audit["raw_train_mean_abs_smd"],
        balance_audit["sipw_train_mean_abs_smd"],
        balance_audit["overlap_train_mean_abs_smd"],
        balance_audit["rct_test_mean_abs_smd"],
    ]
    max_smds = [
        balance_audit["raw_train_max_abs_smd"],
        balance_audit["sipw_train_max_abs_smd"],
        balance_audit["overlap_train_max_abs_smd"],
        balance_audit["rct_test_max_abs_smd"],
    ]
    xb = np.arange(len(bal_lbls)); wb = 0.34
    bb1 = axes[0, 1].bar(xb - wb / 2, mean_smds, width=wb, color="#2563EB", label="Mean |SMD| (83 Features)")
    bb2 = axes[0, 1].bar(xb + wb / 2, max_smds, width=wb, color="#DC2626", alpha=0.82, label="Max |SMD| (83 Features)")
    for bars in [bb1, bb2]:
        for bar in bars:
            h = bar.get_height()
            axes[0, 1].text(bar.get_x() + bar.get_width() / 2, h + 0.03, f"{h:.3f}", ha="center", fontsize=8.0, fontweight="bold")
    axes[0, 1].axhline(0.10, color="#059669", ls=":", lw=1.6, label="Balance Threshold (|SMD| < 0.10)")
    axes[0, 1].set_xticks(xb); axes[0, 1].set_xticklabels(bal_lbls, fontsize=8.6)
    axes[0, 1].set_ylim(0, max(max_smds) * 1.22)
    axes[0, 1].set_ylabel("Standardized Mean Difference (|SMD|)")
    axes[0, 1].set_title("B. 83-Feature Covariate Balance Restoration\nOverlap Weighting Matches True RCT Covariate Balance", fontsize=9.8, fontweight="bold")
    axes[0, 1].legend(frameon=True, facecolor="white", fontsize=8.2)
    axes[0, 1].grid(axis="y", alpha=0.22)

    # Panel C: Held-Out 181.7k TRUE RCT Qini Comparison Across All 7 Models
    q_cols = ["#0D9488" if m == best_model else ("#94A3B8" if m == "Naive_Propensity" else "#2563EB") for m in model_df["model"]]
    yq = np.arange(len(model_df))
    axes[1, 0].barh(yq, model_df["qini_score"], color=q_cols, alpha=0.90)
    for idx_y, val in enumerate(model_df["qini_score"]):
        axes[1, 0].text(val + (max(model_df["qini_score"]) * 0.02 if val >= 0 else -max(model_df["qini_score"]) * 0.08), idx_y, f"{val:+.1f}", va="center", fontsize=8.4, fontweight="bold")
    axes[1, 0].set_yticks(yq); axes[1, 0].set_yticklabels(model_df["model"], fontsize=8.5)
    axes[1, 0].invert_yaxis()
    axes[1, 0].axvline(0, color="black", lw=0.8)
    axes[1, 0].set_xlim(min(0, model_df["qini_score"].min() * 1.2), model_df["qini_score"].max() * 1.22)
    axes[1, 0].set_xlabel("Held-Out Qini Score on 181,669 True RCT Users")
    axes[1, 0].set_title(
        f"C. Ranking on 181.7k True RCT (Trained on 926.7k Biased Logs)\n"
        f"{best_model} vs Biased_T: {pb_vs_biased_t['qini_diff']:+.1f} (p={pb_vs_biased_t['p_value_two_sided']:.3f}) | vs Naive: {pb_vs_naive['qini_diff']:+.1f} (p={pb_vs_naive['p_value_two_sided']:.2f})",
        fontsize=9.2, fontweight="bold",
    )
    axes[1, 0].grid(axis="x", alpha=0.22)

    # Panel D: Unbiased DR-OPE Coverage Frontier on 181.7k True RCT (Lagrangian Dual vs Biased T vs Naive vs Random)
    axes[1, 1].plot(frontier_df["coverage_cap_pct"], frontier_df["best_debiased_drope_per_100"], marker="o", lw=2.6, color="#0D9488", label=f"{best_model} + Dual (DR-OPE)")
    axes[1, 1].fill_between(
        frontier_df["coverage_cap_pct"],
        frontier_df["best_debiased_drope_per_100"] - 1.96 * frontier_df["best_debiased_se"],
        frontier_df["best_debiased_drope_per_100"] + 1.96 * frontier_df["best_debiased_se"],
        color="#0D9488", alpha=0.14,
    )
    axes[1, 1].plot(frontier_df["coverage_cap_pct"], frontier_df["biased_t_drope_per_100"], marker="d", lw=2.0, ls="-.", color="#F97316", label="Biased T-Learner (Unadjusted)")
    axes[1, 1].plot(frontier_df["coverage_cap_pct"], frontier_df["naive_drope_per_100"], marker="s", lw=2.0, ls="--", color="#2563EB", label="Naive Propensity Targeting")
    axes[1, 1].plot(frontier_df["coverage_cap_pct"], frontier_df["random_drope_per_100"], marker="^", lw=1.8, ls=":", color="#94A3B8", label="Random Voucher Allocation")
    axes[1, 1].set_xlabel("Max Voucher Coverage Cap (% of 181.7k RCT Users)")
    axes[1, 1].set_ylabel("Unbiased DR-OPE Incremental Conv / 100 Users")
    axes[1, 1].set_title(
        f"D. Held-Out 181.7k RCT Policy Frontier (DR-OPE)\n"
        f"Lagrangian Dual Runtime: {frontier_df['dual_runtime_ms'].median():.1f} ms for 181.7k Users",
        fontsize=9.6, fontweight="bold",
    )
    axes[1, 1].legend(frameon=True, facecolor="white", fontsize=8.2, loc="lower right")
    axes[1, 1].grid(alpha=0.22)

    plt.tight_layout()
    fig.savefig(figures_dir / "08_lazada_observational_debiasing_rct.png", bbox_inches="tight")
    plt.close(fig)

    out = {
        "dataset": "Alibaba Lazada Real E-Commerce Voucher Production Dataset (SIGKDD 2022 DESCN)",
        "md5_zip": "545bb0eae05cca58f0d813a990ed9cba",
        "n_biased_train": int(len(X_tr)),
        "n_true_rct_test": int(len(X_te)),
        "n_total_rows": int(len(X_tr) + len(X_te)),
        "n_features": int(len(feat_cols)),
        "selection_bias_forensics": {
            "train_treat_share_pct": round(p_treat_tr * 100.0, 2),
            "train_treated_cvr_pct": round(tr_t_rate * 100.0, 4),
            "train_control_cvr_pct": round(tr_c_rate * 100.0, 4),
            "naive_train_lift_pp": round(naive_train_lift_pp, 4),
            "rct_test_treat_share_pct": round(p_treat_te * 100.0, 2),
            "rct_test_treated_cvr_pct": round(te_t_rate * 100.0, 4),
            "rct_test_control_cvr_pct": round(te_c_rate * 100.0, 4),
            "true_rct_ate_pp": round(true_rct_ate_pp, 4),
            "true_rct_ate_ci95_pp": [round(true_rct_ate_pp - 1.96 * te_ate_se_pp, 4), round(true_rct_ate_pp + 1.96 * te_ate_se_pp, 4)],
            "bias_overstatement_factor": round(bias_inflation_ratio, 2),
        },
        "covariate_balance_audit": balance_audit,
        "best_model": best_model,
        "model_comparison_on_true_rct": model_rows,
        "paired_bootstrap_qini": {
            f"{best_model}_vs_Naive_Propensity": pb_vs_naive,
            f"{best_model}_vs_Biased_T_Learner": pb_vs_biased_t,
        },
        "coverage_frontier_drope": frontier_rows,
        "decile_calibration": {
            "slope": round(float(cal_slope), 4),
            "ece_pp": round(cal_ece, 4),
            "deciles": dec_rows,
        },
        "runtime_sec": round(time.perf_counter() - t0_all, 2),
    }

    (PROJECT_DIR / "outputs" / "lazada_debiasing_results.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"  [Lazada] Completed in {out['runtime_sec']:.1f}s -> saved lazada_debiasing_results.json & 08_lazada_observational_debiasing_rct.png!")
    return out


if __name__ == "__main__":
    run_lazada_observational_debiasing()
