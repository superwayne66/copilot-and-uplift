"""Act III — vouchers at Alibaba Lazada (KDD 2022, DESCN): learn from biased logs, test on a randomized trial.

Data: 926,669 log rows where vouchers were targeted at likely buyers (5.66% vs 0.94% conversion, a naive
difference of +4.72pp) and a separate 181,669-user randomized trial (3.70% vs 3.33%, +0.37pp).

Seven models are trained on the logs only and judged on the trial only:
  Naive_Propensity             P(convert | x), ignores vouchers
  Biased_S / Biased_T_Learner  no correction for who received a voucher
  IPW_Weighted_T_Learner       stabilized inverse-propensity weights
  Cross_Fitted_X_Learner       3-fold nuisance models
  Cross_Fitted_DR_Learner      3-fold AIPW pseudo-outcomes, propensity clipped to [0.05, 0.95]
  Overlap_Weighted_DR_Learner  the same, weighted by e(x)(1 - e(x))

Reported: covariate balance, bias of the average effect, Qini with a paired bootstrap, and the value of giving
vouchers to the top 10-100% of users (DR-OPE), with p-values corrected for looking at six coverage levels.
The seven models are then retrained with four more seeds to show how much of the ranking is luck.

    python -m project1_uplift_subsidy.src.lazada_debias [--seeds 5]      one seed took 92 s on a laptop
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import duckdb
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from statsmodels.stats.multitest import multipletests

from .data_loader import PROJECT_DIR
from .evaluation import (
    compare_policies_paired,
    compare_qini_paired_bootstrap,
    compute_qini_and_auuc,
    evaluate_policy_dr_ope,
    evaluate_policy_snips,
    perfect_qini_area,
)
from .optimizer import solve_lagrangian_dual

LAZADA_DIR = PROJECT_DIR / "data" / "raw" / "lazada" / "lzd_data_public"
LAZADA_TRAIN = LAZADA_DIR / "full_trainset.csv"
LAZADA_TEST = LAZADA_DIR / "full_testset.csv"

plt.rcParams["figure.dpi"] = 180
plt.rcParams["savefig.dpi"] = 200
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang SC", "Noto Sans CJK SC", "Liberation Sans", "DejaVu Sans"]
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


def _stabilized_ipw(T: np.ndarray, e: np.ndarray) -> np.ndarray:
    p = float(np.mean(T))
    return np.where(T == 1, p / e, (1.0 - p) / (1.0 - e))


def _cross_fit_nuisances(
    X_tr: np.ndarray, T_tr: np.ndarray, Y_tr: np.ndarray, X_te: np.ndarray, seed: int
) -> Dict[str, np.ndarray]:
    """3-fold out-of-fold propensity and outcome predictions on the logs; averaged propensity on the trial users."""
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

    e_te_from_train = np.mean([m.predict_proba(X_te)[:, 1] for m in e_models], axis=0)
    return {"e": oof_e, "mu0": oof_mu0, "mu1": oof_mu1, "e_test": e_te_from_train}


def _fit_seven_models(
    X_tr: np.ndarray, T_tr: np.ndarray, Y_tr: np.ndarray, X_te: np.ndarray, nuisances: Dict[str, np.ndarray], seed: int
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Scores on the trial users for the seven models, and the AIPW pseudo-outcomes on the log rows."""
    oof_mu0, oof_mu1, e_te_from_train = nuisances["mu0"], nuisances["mu1"], nuisances["e_test"]
    e_clip = np.clip(nuisances["e"], 0.05, 0.95)
    w_sipw = _stabilized_ipw(T_tr, e_clip)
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
    return scores_te, psi_dr


def _with_holm(frontier: pd.DataFrame) -> pd.DataFrame:
    """Add p-values corrected for testing all coverage levels (Holm)."""
    out = frontier.copy()
    for col in ("p_vs_naive", "p_vs_biased_t", "p_vs_random"):
        out[f"{col}_holm"] = np.round(multipletests(out[col], method="holm")[1], 6)
    return out


def _policy_value(policy: np.ndarray, T: np.ndarray, Y: np.ndarray, mu_hat: np.ndarray) -> Tuple[float, np.ndarray]:
    """DR-OPE on the trial: extra conversions per 100 users, and each user's influence on that estimate."""
    p = float(np.mean(T))
    n = len(T)
    res, infl = evaluate_policy_dr_ope(policy, T, Y, np.zeros(n), mu_hat, np.zeros((n, 2)), {0: 1.0 - p, 1: p}, outcome_scale=100.0)
    return res["inc_net_per_user"], infl


def _top_share(score: np.ndarray, share: float) -> np.ndarray:
    return (score >= np.quantile(score, 1.0 - share)).astype(int)


def _seed_stability(
    scores_by_seed: Dict[int, Dict[str, np.ndarray]],
    T_te: np.ndarray,
    Y_te: np.ndarray,
    mu_hat_te: np.ndarray,
    n_boot: int = 500,
) -> Dict[str, object]:
    """How much the results depend on the random seed of the training.

    The trial users are the same for every seed, so this shows training noise only. The noise of the trial is in the
    bootstrap and in the p-values. The last block averages each model's predictions over the seeds, which removes
    most of the training noise, and compares again.
    """
    seeds = list(scores_by_seed)
    dr, plain, biased = "Cross_Fitted_DR_Learner", "Naive_Propensity", "Biased_T_Learner"
    trial_effect = 100.0 * (Y_te[T_te == 1].mean() - Y_te[T_te == 0].mean())
    blanket, if_blanket = _policy_value(np.ones(len(T_te), dtype=int), T_te, Y_te, mu_hat_te)

    def top30(scores: Dict[str, np.ndarray]) -> Dict[str, object]:
        value = {m: _policy_value(_top_share(sc, 0.30), T_te, Y_te, mu_hat_te) for m, sc in scores.items()}
        p = lambda other, infl: compare_policies_paired(value[dr][0], value[dr][1], other, infl)["p_value"]  # noqa: E731
        return {
            "per_100": {m: round(v[0], 4) for m, v in value.items()},
            "dr_vs_random": round(value[dr][0] / (0.30 * blanket), 2),
            "p_dr_vs_random": round(p(0.30 * blanket, 0.30 * if_blanket), 4),
            "p_dr_vs_plain": round(p(*value[plain]), 4),
            "p_dr_vs_biased_t": round(p(*value[biased]), 4),
        }

    rows = []
    for sd, scores in scores_by_seed.items():
        t30 = top30(scores)
        for m, sc in scores.items():
            effect = float(np.mean(sc) * 100.0) if m != plain else None
            rows.append(
                {
                    "seed": sd,
                    "model": m,
                    "qini": round(compute_qini_and_auuc(Y_te, T_te, sc)["qini_area_over_random"], 2),
                    "pred_mean_effect_pp": None if effect is None else round(effect, 4),
                    "effect_abs_error_pp": None if effect is None else round(abs(effect - trial_effect), 4),
                    "top30_per_100": t30["per_100"][m],
                    **({k: v for k, v in t30.items() if k != "per_100"} if m == dr else {}),
                }
            )
    runs = pd.DataFrame(rows)
    qini = runs.pivot(index="seed", columns="model", values="qini").loc[seeds]
    summary = runs.groupby("model", sort=False).agg(
        qini_mean=("qini", "mean"), qini_sd=("qini", "std"), qini_min=("qini", "min"), qini_max=("qini", "max"),
        effect_abs_error_pp=("effect_abs_error_pp", "mean"), top30_per_100=("top30_per_100", "mean"),
    )  # fmt: skip
    averaged = {m: np.mean([scores[m] for scores in scores_by_seed.values()], axis=0) for m in scores_by_seed[seeds[0]]}
    return {
        "seeds": seeds,
        "by_model": {m: {k: None if pd.isna(v) else round(float(v), 4) for k, v in r.items()} for m, r in summary.iterrows()},
        "dr_learner_first_in": int((qini[dr] == qini.max(axis=1)).sum()),
        "dr_learner_beats_plain_in": int((qini[dr] > qini[plain]).sum()),
        "dr_learner_beats_biased_t_in": int((qini[dr] > qini[biased]).sum()),
        "predictions_averaged_over_seeds": {
            "qini": {m: round(compute_qini_and_auuc(Y_te, T_te, sc)["qini_area_over_random"], 2) for m, sc in averaged.items()},
            "qini_dr_minus_plain": compare_qini_paired_bootstrap(Y_te, T_te, averaged[dr], averaged[plain], n_boot=n_boot, seed=seeds[0]),
            "qini_dr_minus_biased_t": compare_qini_paired_bootstrap(Y_te, T_te, averaged[dr], averaged[biased], n_boot=n_boot, seed=seeds[0]),
            "top30": top30(averaged),
        },
        "runs": json.loads(runs.to_json(orient="records")),
    }


def run_lazada_observational_debiasing(
    train_path: Path = LAZADA_TRAIN,
    test_path: Path = LAZADA_TEST,
    seed: int = 42,
    n_seeds: int = 5,
    outputs_dir: Optional[Path] = None,
) -> Dict[str, object]:
    """Train on the biased logs, evaluate on the randomized trial, save tables, figure 08 and JSON."""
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
        f"(±{1.96*te_ate_se_pp:.3f}pp): the naive difference is {bias_inflation_ratio:.1f}x the trial effect"
    )

    # 2. Cross-fitted nuisance models on the logs, and how well weighting restores balance
    nuisances = _cross_fit_nuisances(X_tr, T_tr, Y_tr, X_te, seed)
    oof_e, e_te_from_train = nuisances["e"], nuisances["e_test"]
    prop_auc_train = float(roc_auc_score(T_tr, oof_e))
    prop_auc_rct_test = float(roc_auc_score(T_te, e_te_from_train))  # about 0.5 if the trial was randomized

    # Covariate balance (83 features): Unweighted Train vs Stabilized IPW vs Overlap Weighting vs True RCT Test!
    e_clip = np.clip(oof_e, 0.05, 0.95)
    p_treat_tr = float(np.mean(T_tr))
    w_sipw = _stabilized_ipw(T_tr, e_clip)
    # Overlap weights (Li, Morgan & Zaslavsky): w_1 = 1 - e(x), w_0 = e(x). They balance exactly only when e(x) is a
    # logistic regression; with a boosted propensity model some features stay unbalanced (see the audit below).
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

    # 3. Seven models trained on the logs only, predicting for the trial users
    scores_te, psi_dr = _fit_seven_models(X_tr, T_tr, Y_tr, X_te, nuisances, seed)
    aipw_logs_pp = float(np.mean(psi_dr) * 100.0)
    aipw_logs_se_pp = float(np.std(psi_dr, ddof=1) / np.sqrt(len(psi_dr)) * 100.0)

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
    perfect_area = perfect_qini_area(Y_te, T_te)
    for mname, sc in scores_te.items():
        qc = compute_qini_and_auuc(Y_te, T_te, sc)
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
                "qini_normalized": round(qc["qini_area_over_random"] / perfect_area, 4),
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
    blanket_value, blanket_infl = _policy_value(np.ones(len(X_te), dtype=int), T_te, Y_te, mu_ope_te)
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

        # Random users: the expected value is the blanket effect times the share. (One random draw adds noise.)
        random_value, if_r = cap * blanket_value, cap * blanket_infl

        pt_vs_nv = compare_policies_paired(ev_c["inc_net_per_user"], if_c, ev_nv["inc_net_per_user"], if_nv)
        pt_vs_bt = compare_policies_paired(ev_c["inc_net_per_user"], if_c, ev_bt["inc_net_per_user"], if_bt)
        pt_vs_r = compare_policies_paired(ev_c["inc_net_per_user"], if_c, random_value, if_r)

        frontier_rows.append(
            {
                "coverage_cap_pct": int(cap * 100),
                "dual_actual_treated_pct": round(float(np.mean(pol_c > 0) * 100.0), 2),
                "dual_runtime_ms": round(float(dual_info["solve_ms"]), 2),
                "best_debiased_drope_per_100": round(ev_c["inc_net_per_user"], 4),
                "best_debiased_se": round(ev_c["se_per_user"], 4),
                "biased_t_drope_per_100": round(ev_bt["inc_net_per_user"], 4),
                "naive_drope_per_100": round(ev_nv["inc_net_per_user"], 4),
                "random_drope_per_100": round(random_value, 4),
                "diff_vs_naive_per_100": round(pt_vs_nv["diff_per_user"], 4),
                "p_vs_naive": round(pt_vs_nv["p_value"], 6),
                "diff_vs_biased_t_per_100": round(pt_vs_bt["diff_per_user"], 4),
                "p_vs_biased_t": round(pt_vs_bt["p_value"], 6),
                "p_vs_random": round(pt_vs_r["p_value"], 6),
            }
        )
    frontier_df = _with_holm(pd.DataFrame(frontier_rows))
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

    # 7. Retrain with other seeds, then write tables, JSON and figure 08
    stability = None
    if n_seeds > 1:
        scores_by_seed = {seed: scores_te}
        for sd in (seed + 1000 * k for k in range(1, n_seeds)):
            t_seed = time.perf_counter()
            scores_by_seed[sd], _ = _fit_seven_models(X_tr, T_tr, Y_tr, X_te, _cross_fit_nuisances(X_tr, T_tr, Y_tr, X_te, sd), sd)
            print(f"  [Lazada] Retrained with seed {sd} ({time.perf_counter() - t_seed:.0f}s)")
        stability = _seed_stability(scores_by_seed, T_te, Y_te, mu_ope_te)
        print(pd.DataFrame(stability["by_model"]).T.to_string())
    outputs_dir = outputs_dir or PROJECT_DIR / "outputs"
    tables_dir = outputs_dir / "tables"
    figures_dir = outputs_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    model_df.to_csv(tables_dir / "act3_lazada_debiasing_models.csv", index=False)
    frontier_df.to_csv(tables_dir / "act3_lazada_rct_frontier.csv", index=False)
    dec_df.to_csv(tables_dir / "act3_lazada_deciles.csv", index=False)
    if stability:
        pd.DataFrame(stability["runs"]).to_csv(tables_dir / "act3_lazada_seed_stability.csv", index=False)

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
            # The trial users are not the log users (3.52% vs 1.99% convert), so part of the gap between the naive
            # difference and the trial is population, not bias. This is the adjusted effect for the log users.
            "aipw_effect_on_log_population_pp": round(aipw_logs_pp, 4),
            "aipw_effect_on_log_population_se_pp": round(aipw_logs_se_pp, 4),
        },
        "covariate_balance_audit": balance_audit,
        "best_model": best_model,
        "model_comparison_on_true_rct": model_rows,
        "paired_bootstrap_qini": {
            f"{best_model}_vs_Naive_Propensity": pb_vs_naive,
            f"{best_model}_vs_Biased_T_Learner": pb_vs_biased_t,
        },
        "coverage_frontier_drope": frontier_df.to_dict(orient="records"),
        "decile_calibration": {
            "slope": round(float(cal_slope), 4),
            "ece_pp": round(cal_ece, 4),
            "deciles": dec_rows,
        },
        "seed_stability": stability,
        "runtime_sec": round(time.perf_counter() - t0_all, 2),
    }

    (outputs_dir / "lazada_debiasing_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_lazada_results(out, figures_dir)
    print(f"  [Lazada] Completed in {out['runtime_sec']:.1f}s -> lazada_debiasing_results.json, tables/act3_lazada_*.csv, figure 08")
    return out


def _p_text(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}" if p < 0.01 else f"p = {p:.2f}"


def plot_lazada_results(out: Dict[str, object], figures_dir: Path) -> None:
    """Figure 08, drawn from the results JSON alone."""
    ink, gray, teal, blue, orange = "#334155", "#94A3B8", "#0F766E", "#2563EB", "#EA580C"
    names = {
        "Naive_Propensity": "Plain conversion model",
        "Biased_S_Learner": "S-Learner, unadjusted",
        "Biased_T_Learner": "T-Learner, unadjusted",
        "IPW_Weighted_T_Learner": "T-Learner, IPW",
        "Cross_Fitted_X_Learner": "X-Learner",
        "Cross_Fitted_DR_Learner": "DR-Learner",
        "Overlap_Weighted_DR_Learner": "DR-Learner, overlap weights",
    }
    bias, balance = out["selection_bias_forensics"], out["covariate_balance_audit"]
    models = pd.DataFrame(out["model_comparison_on_true_rct"])
    front = pd.DataFrame(out["coverage_frontier_drope"])
    best = out["best_model"]
    fig, axes = plt.subplots(2, 2, figsize=(15.8, 9.6))

    def hbar(ax, labels, values, colors, fmt, height=0.55):
        y = np.arange(len(labels))[::-1]
        ax.barh(y, values, height=height, color=colors)
        for yi, v in zip(y, values):
            ax.text(v + max(values) * 0.012, yi, fmt.format(v), va="center", fontsize=9, color=ink)
        ax.set_yticks(y, labels, fontsize=9)
        ax.set_xlim(0, max(values) * 1.12)
        ax.grid(axis="x", alpha=0.22)
        ax.set_axisbelow(True)

    # A. Average effect: naive difference and model averages against the trial
    ax = axes[0, 0]
    est = models.dropna(subset=["pred_mean_cate_pp"]).sort_values("pred_mean_cate_pp", ascending=False)
    hbar(
        ax,
        ["Treated minus control in the logs"] + [names[m] for m in est["model"]],
        [bias["naive_train_lift_pp"]] + est["pred_mean_cate_pp"].tolist(),
        [gray] + [teal if m == best else gray for m in est["model"]],
        "{:.2f}",
    )
    ax.axvspan(*bias["true_rct_ate_ci95_pp"], color=orange, alpha=0.18, lw=0)
    ax.axvline(bias["true_rct_ate_pp"], color=orange, lw=1.6, label=f"Randomized trial: {bias['true_rct_ate_pp']:.2f} pp (band: 95% CI)")
    ax.set_xlabel("Average effect of a voucher on conversion (percentage points)")
    ax.set_title("A. Average effect: the models are much closer to the trial than the logs, but still too high", fontsize=10.2, fontweight="bold", loc="left")
    ax.legend(frameon=False, fontsize=9, loc="lower right")

    # B. Features that remain unbalanced
    ax = axes[0, 1]
    counts = [balance[f"{k}_n_feats_smd_gt_01"] for k in ("raw_train", "sipw_train", "overlap_train")]
    hbar(ax, ["Logs as they are", "Inverse-propensity weights", "Overlap weights"], counts, [gray, gray, teal], "{:.0f}", height=0.32)
    ax.set_xlim(0, out["n_features"])
    ax.set_xlabel(f"Features with |standardized mean difference| > 0.10 (out of {out['n_features']})")
    ax.set_title(f"B. Weighting reduces imbalance, but {counts[-1]} features stay above the usual 0.10 limit", fontsize=10.2, fontweight="bold", loc="left")

    # C. Ranking on the trial: mean of the training runs, one dot per run
    ax = axes[1, 0]
    stability = out.get("seed_stability")
    ax.set_xlabel("Qini area over random targeting, 181,669 trial users")
    if stability:
        by_model = pd.DataFrame(stability["by_model"]).T.sort_values("qini_mean", ascending=False)
        runs = pd.DataFrame(stability["runs"])
        n = len(stability["seeds"])
        y = np.arange(len(by_model))[::-1]
        ax.barh(y, by_model["qini_mean"], height=0.55, color=[teal if m == best else gray for m in by_model.index])
        for yi, (m, row) in zip(y, by_model.iterrows()):
            q = runs.loc[runs["model"] == m, "qini"]
            ax.scatter(q, np.full(len(q), yi), s=22, color=ink, edgecolors="white", linewidths=0.7, zorder=3)
            ax.text(row["qini_max"] + 1.5, yi, f"{row['qini_mean']:.0f}", va="center", fontsize=9, color=ink)
        ax.set_yticks(y, [names[m] for m in by_model.index], fontsize=9)
        ax.set_xlim(0, by_model["qini_max"].max() * 1.12)
        ax.grid(axis="x", alpha=0.22)
        ax.set_axisbelow(True)
        ax.set_xlabel(f"Qini area over random targeting, 181,669 trial users (bar: mean of {n} training runs, dots: runs)")
        p_plain = stability["predictions_averaged_over_seeds"]["qini_dr_minus_plain"]["p_value_two_sided"]
        verdict = "significant" if p_plain < 0.05 else "not significant"
        title = f"C. DR-Learner ranks first in {stability['dr_learner_first_in']} of {n} runs; lead over the plain model {verdict} ({_p_text(p_plain)})"
    else:
        rank = models.sort_values("qini_score", ascending=False)
        hbar(ax, [names[m] for m in rank["model"]], rank["qini_score"].tolist(), [teal if m == best else gray for m in rank["model"]], "{:.1f}")
        p = {k: out["paired_bootstrap_qini"][f"{best}_vs_{k}"]["p_value_two_sided"] for k in ("Naive_Propensity", "Biased_T_Learner")}
        title = f"C. {names[best]} ranks first: {_p_text(p['Naive_Propensity'])} vs the plain model, {_p_text(p['Biased_T_Learner'])} vs T-Learner"
    ax.set_title(title, fontsize=10.2, fontweight="bold", loc="left")

    # D. Value of targeting a share of users
    ax = axes[1, 1]
    x = front["coverage_cap_pct"]
    ax.fill_between(
        x,
        front["best_debiased_drope_per_100"] - 1.96 * front["best_debiased_se"],
        front["best_debiased_drope_per_100"] + 1.96 * front["best_debiased_se"],
        color=teal, alpha=0.10, lw=0,
    )
    for col, label, color in (
        ("best_debiased_drope_per_100", f"{names[best]} (band: 95% CI)", teal),
        ("naive_drope_per_100", names["Naive_Propensity"], blue),
        ("biased_t_drope_per_100", names["Biased_T_Learner"], orange),
        ("random_drope_per_100", "Random users", gray),
    ):
        ax.plot(x, front[col], marker="o", ms=6, lw=2, color=color, markeredgecolor="white", label=label)
    at30 = front.set_index("coverage_cap_pct").loc[30]
    ax.set_xlabel("Largest share of users who may get a voucher (%). First training run; p-values corrected for six levels (Holm)")
    ax.set_ylabel("Extra conversions per 100 users (DR-OPE)")
    ax.set_ylim(0, None)
    ax.set_title(
        f"D. Top 30%: {at30['best_debiased_drope_per_100'] / at30['random_drope_per_100']:.1f}x random ({_p_text(at30['p_vs_random_holm'])}); "
        f"against the T-Learner {_p_text(at30['p_vs_biased_t_holm'])}",
        fontsize=10.2, fontweight="bold", loc="left",
    )
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.grid(alpha=0.22)

    plt.tight_layout()
    fig.savefig(figures_dir / "08_lazada_observational_debiasing_rct.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Act III: Lazada vouchers, biased logs -> randomized trial")
    parser.add_argument("--seeds", type=int, default=5, help="train all models with this many random seeds")
    run_lazada_observational_debiasing(n_seeds=parser.parse_args().seeds)
