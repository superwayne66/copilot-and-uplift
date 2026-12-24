"""Act IIIb — Experimental Grounding / Data Fusion on Alibaba Lazada (1.11M rows, 5 seeds):
Combining 926,669 biased production voucher logs with a small 5% RCT holdout anchor (~9,083 users)
and evaluating strictly on the untouched 95% RCT test set (~172,586 users).

Motivation (Kallus, Puli & Shalit, 2018 — "Removing Hidden Confounding by Experimental Grounding"):
  - Even with cross-fitted DR-Learner on 926.7k biased logs, residual unobserved confounding and
    extreme propensities (AUC = 0.936) leave ATE error ~0.42pp and decile calibration slope ~0.23.
  - Meanwhile, training ONLY on a small 5% RCT (~9k users) has severe finite-sample variance.
  - Fusing biased observational predictions with a small 5% RCT grounding anchor eliminates mean
    bias and restores calibration slope while preserving the ranking power of 926.7k logs.

Usage:
    python -m project1_uplift_subsidy.src.lazada_data_fusion [--seeds 5]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from .data_loader import PROJECT_DIR
from .evaluation import (
    compare_policies_paired,
    compare_qini_paired_bootstrap,
    compute_decile_uplift_table,
    compute_qini_and_auuc,
    evaluate_policy_dr_ope,
    perfect_qini_area,
)
from .lazada_debias import (
    LAZADA_TEST,
    LAZADA_TRAIN,
    _cross_fit_nuisances,
    _lgb_clf,
    _lgb_reg,
)

plt.rcParams["figure.dpi"] = 180
plt.rcParams["savefig.dpi"] = 200
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang SC", "Noto Sans CJK SC", "Liberation Sans", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _fit_rct_aipw_pseudo(X: np.ndarray, T: np.ndarray, Y: np.ndarray, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """3-fold cross-fitted outcome predictions and unbiased RCT AIPW pseudo-outcomes."""
    n = len(Y)
    p_treat = float(np.mean(T))
    mu_hat = np.zeros((n, 2), dtype=np.float64)
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    strat = T * 2 + Y.astype(np.int32)
    for fold, (tr_i, va_i) in enumerate(skf.split(X, strat)):
        for k in (0, 1):
            mk = _lgb_clf(seed=seed + fold * 2 + k, n_estimators=120, num_leaves=15).fit(
                X[tr_i][T[tr_i] == k], Y[tr_i][T[tr_i] == k]
            )
            mu_hat[va_i, k] = mk.predict_proba(X[va_i])[:, 1]
    psi = (
        (mu_hat[:, 1] - mu_hat[:, 0])
        + T * (Y - mu_hat[:, 1]) / p_treat
        - (1 - T) * (Y - mu_hat[:, 0]) / (1.0 - p_treat)
    )
    return psi, mu_hat


def _calibrate_and_fuse(
    tau_obs_anchor: np.ndarray,
    tau_obs_eval: np.ndarray,
    X_anchor: np.ndarray,
    T_anchor: np.ndarray,
    Y_anchor: np.ndarray,
    X_eval: np.ndarray,
    seed: int,
) -> Dict[str, np.ndarray]:
    """Fit 5% RCT grounding calibrators strictly on the anchor slice; return predictions on untouched eval slice."""
    psi_anc, _ = _fit_rct_aipw_pseudo(X_anchor, T_anchor, Y_anchor, seed=seed + 500)
    ate_anc = float(np.mean(psi_anc))

    preds: Dict[str, np.ndarray] = {}
    preds["Obs_DR_Only"] = tau_obs_eval.copy()

    # 1. Small-RCT-Only DR-Learner (ignores the 926.7k logs completely!)
    m_rct_only = _lgb_reg(seed=seed + 601, n_estimators=120, num_leaves=15).fit(X_anchor, psi_anc)
    preds["RCT_5pct_Only"] = m_rct_only.predict(X_eval)

    # 2. 1-Parameter Offset Shift (fixes mean confounding bias, preserves ranking identically)
    delta_offset = ate_anc - float(np.mean(tau_obs_anchor))
    preds["Fusion_Offset_Shift"] = tau_obs_eval + delta_offset

    # 3. 2-Parameter Affine (Linear / Platt) Recalibration via OLS on RCT AIPW pseudo-outcomes
    var_tau = float(np.var(tau_obs_anchor))
    if var_tau > 1e-12:
        slope_b = float(np.cov(tau_obs_anchor, psi_anc, ddof=0)[0, 1] / var_tau)
        slope_b = float(np.clip(slope_b, 0.02, 2.0))
    else:
        slope_b = 1.0
    intercept_a = ate_anc - slope_b * float(np.mean(tau_obs_anchor))
    preds["Fusion_Affine_Calibrated"] = intercept_a + slope_b * tau_obs_eval

    # 4. Nonparametric Monotone Isotonic Recalibration on 5% RCT anchor
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(tau_obs_anchor, psi_anc)
    preds["Fusion_Isotonic_Calibrated"] = iso.predict(tau_obs_eval)

    # 5. Kallus-Puli-Shalit Residual Grounding: tau_obs(x) + Ridge(eta_hat(x))
    #    Estimates feature-dependent hidden confounding bias eta(x) = psi_rct - tau_obs(x)
    scaler = StandardScaler()
    Xa_s = scaler.fit_transform(np.nan_to_num(X_anchor, nan=0.0))
    Xe_s = scaler.transform(np.nan_to_num(X_eval, nan=0.0))
    Fa = np.column_stack([Xa_s, tau_obs_anchor])
    Fe = np.column_stack([Xe_s, tau_obs_eval])
    resid_anc = psi_anc - tau_obs_anchor
    ridge = RidgeCV(alphas=np.logspace(1, 5, 17))
    ridge.fit(Fa, resid_anc)
    preds["Fusion_KPS_Residual_Ridge"] = tau_obs_eval + ridge.predict(Fe)

    return preds


def _eval_one_method(
    name: str,
    pred: np.ndarray,
    T_eval: np.ndarray,
    Y_eval: np.ndarray,
    mu_eval: np.ndarray,
    true_ate_pp: float,
    perfect_area: float,
) -> Tuple[Dict[str, float], np.ndarray]:
    n = len(Y_eval)
    p = float(np.mean(T_eval))
    qc = compute_qini_and_auuc(Y_eval, T_eval, pred)
    dec = compute_decile_uplift_table(Y_eval, T_eval, pred, n_bins=10)
    pred_pp = dec["pred_score_mean"].to_numpy() * 100.0
    emp_pp = dec["empirical_uplift"].to_numpy() * 100.0
    ece_pp = float(np.mean(np.abs(pred_pp - emp_pp)))
    if np.std(pred_pp) > 1e-6:
        slope = float(np.polyfit(pred_pp, emp_pp, 1)[0])
    else:
        slope = 0.0

    pred_ate_pp = float(np.mean(pred) * 100.0)
    ate_err_pp = abs(pred_ate_pp - true_ate_pp)

    # Top-30% targeting policy evaluated via unbiased DR-OPE on the untouched 95% RCT
    pol30 = (pred >= np.quantile(pred, 0.70)).astype(int)
    ev30, infl30 = evaluate_policy_dr_ope(
        pol30, T_eval, Y_eval, np.zeros(n), mu_eval, np.zeros((n, 2)), {0: 1.0 - p, 1: p}, outcome_scale=100.0
    )

    # Positive-CATE guardrail policy (treat iff pred > 0): tests whether calibration stops over-treating!
    pol_pos = (pred > 0.0).astype(int)
    ev_pos, _ = evaluate_policy_dr_ope(
        pol_pos, T_eval, Y_eval, np.zeros(n), mu_eval, np.zeros((n, 2)), {0: 1.0 - p, 1: p}, outcome_scale=100.0
    )

    return {
        "method": name,
        "pred_ate_pp": round(pred_ate_pp, 4),
        "true_ate_pp": round(true_ate_pp, 4),
        "ate_abs_error_pp": round(ate_err_pp, 4),
        "decile_cal_slope": round(slope, 3),
        "decile_ece_pp": round(ece_pp, 4),
        "qini_score": round(float(qc["qini_area_over_random"]), 2),
        "normalized_qini": round(float(qc["qini_area_over_random"] / max(perfect_area, 1e-9)), 4),
        "top30_drope_per_100": round(float(ev30["inc_net_per_user"]), 4),
        "pos_guardrail_treated_pct": round(float(np.mean(pol_pos) * 100.0), 2),
        "pos_guardrail_drope_per_100": round(float(ev_pos["inc_net_per_user"]), 4),
    }, infl30


def plot_data_fusion_results(res: Dict[str, object], figures_dir: Path) -> None:
    """Clean 3-panel figure matching the understated review-fixes style."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    agg = res["five_seed_summary"]
    order = [
        ("Obs_DR_Only", "Obs DR\nOnly", "#94A3B8"),
        ("RCT_5pct_Only", "5% RCT\nOnly", "#F97316"),
        ("Fusion_Offset_Shift", "Offset\n+5% RCT", "#3B82F6"),
        ("Fusion_Affine_Calibrated", "Affine\n+5% RCT", "#0F766E"),
        ("Fusion_Isotonic_Calibrated", "Isotonic\n+5% RCT", "#0D9488"),
        ("Fusion_KPS_Residual_Ridge", "KPS Ridge\n+5% RCT", "#7C3AED"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))

    # Panel 1: Mean ATE error & Decile Calibration ECE (5-seed average, lower is better)
    x = np.arange(len(order))
    w = 0.36
    ate_errs = [agg[k]["ate_abs_error_pp_mean"] for k, _, _ in order]
    eces = [agg[k]["decile_ece_pp_mean"] for k, _, _ in order]
    b1 = axes[0].bar(x - w / 2, ate_errs, width=w, color="#0F766E", label="ATE |Error| (pp)")
    b2 = axes[0].bar(x + w / 2, eces, width=w, color="#2563EB", alpha=0.85, label="10-Decile ECE (pp)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.03, f"{h:.2f}", ha="center", fontsize=7.8)
    axes[0].set_xticks(x, [lbl for _, lbl, _ in order], fontsize=8.3)
    axes[0].set_ylim(0, max(max(ate_errs), max(eces)) * 1.28)
    axes[0].set_ylabel("Calibration Error on Untouched 95% RCT (pp)")
    axes[0].set_title("A. Calibration Error (5-Seed Mean, Lower Is Better)", fontsize=9.8, fontweight="bold", loc="left")
    axes[0].legend(frameon=False, fontsize=8.3)
    axes[0].grid(axis="y", alpha=0.22)

    # Panel 2: Ranking Qini on untouched 95% RCT (mean + min–max range across 5 seeds)
    q_means = [agg[k]["qini_mean"] for k, _, _ in order]
    q_lo = [agg[k]["qini_mean"] - agg[k]["qini_min"] for k, _, _ in order]
    q_hi = [agg[k]["qini_max"] - agg[k]["qini_mean"] for k, _, _ in order]
    cols = [c for _, _, c in order]
    y = np.arange(len(order))[::-1]
    axes[1].barh(y, q_means, xerr=[q_lo, q_hi], height=0.55, color=cols, capsize=3, alpha=0.9)
    for yi, qm, qmax in zip(y, q_means, [agg[k]["qini_max"] for k, _, _ in order]):
        axes[1].text(max(qm, qmax) + 2.5, yi, f"{qm:.1f}", va="center", fontsize=8.2, fontweight="bold")
    axes[1].axvline(0, color="black", lw=0.8)
    axes[1].set_yticks(y, [lbl.replace("\n", " ") for _, lbl, _ in order], fontsize=8.0)
    axes[1].set_xlim(min(0, min(agg[k]["qini_min"] for k, _, _ in order) - 10), max(agg[k]["qini_max"] for k, _, _ in order) + 18)
    axes[1].set_xlabel("Qini on Untouched 95% RCT (Mean ± Min–Max, 5 Seeds)")
    axes[1].set_title("B. Why Both Logs + 5% RCT Are Needed (Ranking Qini)", fontsize=9.8, fontweight="bold", loc="left")
    axes[1].grid(axis="x", alpha=0.22)

    # Panel 3: Holdout Anchor Size Sensitivity (0% / 1% / 2% / 5% / 10% RCT)
    sw = pd.DataFrame(res["anchor_fraction_sweep"])
    axes[2].plot(sw["anchor_pct"], sw["affine_ate_error_pp"], marker="o", lw=2.3, color="#0F766E", label="Affine Fusion ATE |Error| (pp)")
    axes[2].plot(sw["anchor_pct"], sw["affine_ece_pp"], marker="s", lw=2.3, color="#2563EB", label="Affine Fusion 10-Decile ECE (pp)")
    axes[2].plot(sw["anchor_pct"], sw["rct_only_qini_ratio_pct"] / 100.0, marker="^", lw=1.8, ls="--", color="#F97316", label="RCT-Only Qini / Fusion Qini")
    axes[2].set_xlabel("Experimental Grounding Holdout Share (% of RCT)")
    axes[2].set_ylabel("Error (pp)  /  Qini Ratio")
    axes[2].set_title("C. Holdout Size Trade-Off (0% → 10% RCT Anchor)", fontsize=9.8, fontweight="bold", loc="left")
    axes[2].legend(frameon=False, fontsize=8.1)
    axes[2].grid(alpha=0.22)

    plt.tight_layout()
    fig.savefig(figures_dir / "09_lazada_rct_data_fusion.png", bbox_inches="tight")
    plt.close(fig)


def run_lazada_data_fusion(
    train_path: Path = LAZADA_TRAIN,
    test_path: Path = LAZADA_TEST,
    seeds: Tuple[int, ...] = (42, 102, 202, 302, 402),
    anchor_frac: float = 0.05,
) -> Dict[str, object]:
    """Run 5-seed Experimental Grounding / Data Fusion on real Alibaba Lazada (1.11M rows)."""
    if not (train_path.exists() and test_path.exists()):
        raise FileNotFoundError(f"Lazada CSVs not found under {train_path.parent}")

    t0 = time.perf_counter()
    con = duckdb.connect()
    try:
        cols_df = con.execute(f"DESCRIBE SELECT * FROM read_csv_auto('{train_path}')").fetchdf()
        feat_cols = [c for c in cols_df["column_name"].tolist() if c.startswith("f")]
        sel_f = ", ".join([f'CAST("{c}" AS FLOAT) AS "{c}"' for c in feat_cols])
        df_tr = con.execute(
            f"SELECT CAST(is_treat AS INT) AS is_treat, CAST(label AS FLOAT) AS label, {sel_f} FROM read_csv_auto('{train_path}')"
        ).fetchdf()
        df_te = con.execute(
            f"SELECT CAST(is_treat AS INT) AS is_treat, CAST(label AS FLOAT) AS label, {sel_f} FROM read_csv_auto('{test_path}')"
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

    # Fit cross-fitted evaluation nuisance model once on the RCT set for unbiased DR-OPE
    _, mu_te_full = _fit_rct_aipw_pseudo(X_te, T_te, Y_te, seed=777)

    per_seed_rows: List[Dict[str, object]] = []
    seed42_obs_scores = None
    seed42_deciles_before = None
    seed42_deciles_after = None
    paired_vs_rct_only: List[Dict[str, float]] = []

    for seed in seeds:
        ts = time.perf_counter()
        # 1. Fit observational Cross-Fitted DR-Learner strictly on 926.7k biased production logs
        nuis = _cross_fit_nuisances(X_tr, T_tr, Y_tr, X_te, seed=seed)
        e_clip = np.clip(nuis["e"], 0.05, 0.95)
        psi_obs = (
            (nuis["mu1"] - nuis["mu0"])
            + T_tr * (Y_tr - nuis["mu1"]) / e_clip
            - (1 - T_tr) * (Y_tr - nuis["mu0"]) / (1.0 - e_clip)
        )
        psi_win = np.clip(psi_obs, np.percentile(psi_obs, 0.5), np.percentile(psi_obs, 99.5))
        m_dr = _lgb_reg(seed=seed + 8).fit(X_tr, psi_win)
        tau_obs_all_te = m_dr.predict(X_te)
        if seed == seeds[0]:
            seed42_obs_scores = tau_obs_all_te.copy()

        # 2. Stratified 5% Anchor / 95% Untouched RCT Evaluation split
        rng = np.random.default_rng(seed + 900)
        n_te = len(Y_te)
        idx_perm = rng.permutation(n_te)
        n_anc = int(round(anchor_frac * n_te))
        anc_i, eval_i = idx_perm[:n_anc], idx_perm[n_anc:]

        preds = _calibrate_and_fuse(
            tau_obs_all_te[anc_i],
            tau_obs_all_te[eval_i],
            X_te[anc_i],
            T_te[anc_i],
            Y_te[anc_i],
            X_te[eval_i],
            seed=seed,
        )

        T_ev, Y_ev, mu_ev = T_te[eval_i], Y_te[eval_i], mu_te_full[eval_i]
        true_ate_ev = float((Y_ev[T_ev == 1].mean() - Y_ev[T_ev == 0].mean()) * 100.0)
        p_area = perfect_qini_area(Y_ev, T_ev)

        infl_map = {}
        val_map = {}
        for mname, pr in preds.items():
            metrics, infl30 = _eval_one_method(mname, pr, T_ev, Y_ev, mu_ev, true_ate_ev, p_area)
            metrics["seed"] = int(seed)
            per_seed_rows.append(metrics)
            infl_map[mname] = infl30
            val_map[mname] = metrics["top30_drope_per_100"]

        # Paired comparison: Affine Fusion vs 5%-RCT-Only on untouched 95% RCT
        pt_top30 = compare_policies_paired(
            val_map["Fusion_Affine_Calibrated"], infl_map["Fusion_Affine_Calibrated"],
            val_map["RCT_5pct_Only"], infl_map["RCT_5pct_Only"],
        )
        pb_qini = compare_qini_paired_bootstrap(
            Y_ev, T_ev, preds["Fusion_Affine_Calibrated"], preds["RCT_5pct_Only"], n_boot=300, seed=seed
        )
        paired_vs_rct_only.append({
            "seed": int(seed),
            "qini_diff_fusion_minus_rct_only": pb_qini["qini_diff"],
            "qini_p_value": pb_qini["p_value_two_sided"],
            "top30_diff_per_100": round(pt_top30["diff_per_user"], 4),
            "top30_p_value": round(pt_top30["p_value"], 6),
        })

        if seed == seeds[0]:
            seed42_deciles_before = compute_decile_uplift_table(Y_ev, T_ev, preds["Obs_DR_Only"], n_bins=10).to_dict(orient="records")
            seed42_deciles_after = compute_decile_uplift_table(Y_ev, T_ev, preds["Fusion_Affine_Calibrated"], n_bins=10).to_dict(orient="records")

        print(f"  [DataFusion] Seed {seed} done in {time.perf_counter()-ts:.1f}s (anchor={n_anc:,}, eval={len(eval_i):,})", flush=True)

    df_runs = pd.DataFrame(per_seed_rows)
    summary_by_method: Dict[str, Dict[str, float]] = {}
    for mname, grp in df_runs.groupby("method", sort=False):
        summary_by_method[mname] = {
            "pred_ate_pp_mean": round(float(grp["pred_ate_pp"].mean()), 4),
            "ate_abs_error_pp_mean": round(float(grp["ate_abs_error_pp"].mean()), 4),
            "ate_abs_error_pp_std": round(float(grp["ate_abs_error_pp"].std(ddof=1)), 4),
            "decile_cal_slope_mean": round(float(grp["decile_cal_slope"].mean()), 3),
            "decile_ece_pp_mean": round(float(grp["decile_ece_pp"].mean()), 4),
            "qini_mean": round(float(grp["qini_score"].mean()), 2),
            "qini_min": round(float(grp["qini_score"].min()), 2),
            "qini_max": round(float(grp["qini_score"].max()), 2),
            "normalized_qini_mean": round(float(grp["normalized_qini"].mean()), 4),
            "top30_drope_per_100_mean": round(float(grp["top30_drope_per_100"].mean()), 4),
            "pos_guardrail_treated_pct_mean": round(float(grp["pos_guardrail_treated_pct"].mean()), 2),
            "pos_guardrail_drope_per_100_mean": round(float(grp["pos_guardrail_drope_per_100"].mean()), 4),
        }

    # 3. Anchor Fraction Sweep (0% / 1% / 2% / 5% / 10% RCT Holdout) on Seed 42 observational model
    sweep_rows = []
    # Fixed untouched 85% holdout so all anchor fractions are evaluated on the exact same users!
    rng_sw = np.random.default_rng(2026)
    perm_sw = rng_sw.permutation(len(Y_te))
    eval_sw = perm_sw[int(0.15 * len(Y_te)):]
    pool_sw = perm_sw[:int(0.15 * len(Y_te))]
    T_es, Y_es, mu_es = T_te[eval_sw], Y_te[eval_sw], mu_te_full[eval_sw]
    ate_es = float((Y_es[T_es == 1].mean() - Y_es[T_es == 0].mean()) * 100.0)
    p_area_es = perfect_qini_area(Y_es, T_es)

    # 0% anchor = pure observational DR-Learner
    m0, _ = _eval_one_method("Obs_DR_Only", seed42_obs_scores[eval_sw], T_es, Y_es, mu_es, ate_es, p_area_es)
    sweep_rows.append({
        "anchor_pct": 0.0,
        "anchor_n": 0,
        "affine_ate_error_pp": m0["ate_abs_error_pp"],
        "affine_ece_pp": m0["decile_ece_pp"],
        "affine_cal_slope": m0["decile_cal_slope"],
        "affine_qini": m0["qini_score"],
        "rct_only_qini": 0.0,
        "rct_only_qini_ratio_pct": 0.0,
    })
    for frac in (0.01, 0.02, 0.05, 0.10):
        n_a = int(round(frac * len(Y_te)))
        anc_s = pool_sw[:n_a]
        pr_s = _calibrate_and_fuse(
            seed42_obs_scores[anc_s], seed42_obs_scores[eval_sw],
            X_te[anc_s], T_te[anc_s], Y_te[anc_s], X_te[eval_sw], seed=42 + int(frac * 1000)
        )
        m_af, _ = _eval_one_method("Fusion_Affine_Calibrated", pr_s["Fusion_Affine_Calibrated"], T_es, Y_es, mu_es, ate_es, p_area_es)
        m_ro, _ = _eval_one_method("RCT_5pct_Only", pr_s["RCT_5pct_Only"], T_es, Y_es, mu_es, ate_es, p_area_es)
        sweep_rows.append({
            "anchor_pct": round(frac * 100.0, 1),
            "anchor_n": int(n_a),
            "affine_ate_error_pp": m_af["ate_abs_error_pp"],
            "affine_ece_pp": m_af["decile_ece_pp"],
            "affine_cal_slope": m_af["decile_cal_slope"],
            "affine_qini": m_af["qini_score"],
            "rct_only_qini": m_ro["qini_score"],
            "rct_only_qini_ratio_pct": round(m_ro["qini_score"] / max(m_af["qini_score"], 1e-6) * 100.0, 1),
        })

    out = {
        "dataset": "Alibaba Lazada (926,669 biased prod logs + 5% RCT grounding -> 95% untouched RCT eval)",
        "seeds": list(seeds),
        "anchor_fraction": anchor_frac,
        "anchor_n_per_seed": int(round(anchor_frac * len(Y_te))),
        "eval_n_per_seed": int(len(Y_te) - round(anchor_frac * len(Y_te))),
        "five_seed_summary": summary_by_method,
        "paired_fusion_vs_rct_only_by_seed": paired_vs_rct_only,
        "anchor_fraction_sweep": sweep_rows,
        "seed42_deciles_before_grounding": seed42_deciles_before,
        "seed42_deciles_after_affine_grounding": seed42_deciles_after,
        "per_seed_runs": per_seed_rows,
        "runtime_sec": round(time.perf_counter() - t0, 2),
    }

    outputs_dir = PROJECT_DIR / "outputs"
    tables_dir = outputs_dir / "tables"
    figures_dir = outputs_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    (outputs_dir / "lazada_data_fusion_results.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pd.DataFrame([{"method": k, **v} for k, v in summary_by_method.items()]).to_csv(
        tables_dir / "act3b_lazada_data_fusion_5seed.csv", index=False
    )
    pd.DataFrame(sweep_rows).to_csv(tables_dir / "act3b_lazada_anchor_sweep.csv", index=False)
    plot_data_fusion_results(out, figures_dir)

    print("\n=== LAZADA 5-SEED EXPERIMENTAL GROUNDING (5% RCT ANCHOR -> 95% UNTOUCHED RCT) ===")
    print(pd.DataFrame([{"method": k, **v} for k, v in summary_by_method.items()])[[
        "method", "ate_abs_error_pp_mean", "decile_cal_slope_mean", "decile_ece_pp_mean",
        "qini_mean", "top30_drope_per_100_mean", "pos_guardrail_treated_pct_mean"
    ]].to_string(index=False))
    print("\n=== ANCHOR SIZE SWEEP (0% -> 10% RCT) ===")
    print(pd.DataFrame(sweep_rows).to_string(index=False))
    print(f"\n[DataFusion] Complete in {out['runtime_sec']:.1f}s!")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    all_seeds = (42, 102, 202, 302, 402)[: max(1, args.seeds)]
    run_lazada_data_fusion(seeds=all_seeds)
