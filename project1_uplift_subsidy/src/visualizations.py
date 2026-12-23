"""Figures for Project 1. Each function writes one file; generate_all_charts_v2 draws those whose data is present.
  01: Hillstrom A/B diagnostics (A/A uniformity, covariate balance, CUPED vs ML-CUPED)
  02: Act I   six cross-fitted runs whose confidence intervals all include 0; one-line rule vs ML on visits
  03: Act II  Criteo: Qini curves, deciles and calibration. Uplift ties the plain visit model (p = 0.99)
  04: Act II  Criteo policy value under coverage caps; solver time from 12.8k to 1M users
  05: Act IV  simulated coupons: rules, lookup tables and uplift model; effect of penalising uncertain estimates
  06: Act IV  coupon mix by RFM segment and budget frontier
  07: Act IV  sensitivity to gross margin and coupon cost
  (08, Act III Lazada, is drawn by lazada_debias.py)
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

plt.rcParams["figure.dpi"] = 180
plt.rcParams["savefig.dpi"] = 200
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang SC", "Noto Sans CJK SC", "Liberation Sans", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PALETTE = {
    "navy": "#1B365D",
    "blue": "#2563EB",
    "teal": "#0D9488",
    "amber": "#D97706",
    "red": "#DC2626",
    "purple": "#7C3AED",
    "slate": "#64748B",
    "light": "#E2E8F0",
}


def generate_all_charts_v2(
    ab_results: Dict[str, object],
    balance_df: pd.DataFrame,
    hillstrom_audit: Dict[str, object],
    criteo_res: Optional[Dict[str, object]],
    track_b_res: Dict[str, object],
    lookup_bench: Dict[str, object],
    figures_dir: Path,
) -> None:
    """Redraw every figure whose data is available and leave the others alone.

    criteo_res may be the section saved in project1_results.json. It has no Qini curves (they are too large
    to store), so figure 03 is only redrawn when the raw Criteo file was processed in this run.
    """
    figures_dir.mkdir(parents=True, exist_ok=True)
    plot_ab_diagnostics(ab_results, balance_df, figures_dir)
    plot_hillstrom_audit(hillstrom_audit, figures_dir)
    if criteo_res and "visit_qini_curves" in criteo_res:
        plot_criteo_ranking(criteo_res, figures_dir)
    if criteo_res:
        plot_criteo_policy_and_scaling(criteo_res, track_b_res, figures_dir)
    plot_act4_policies(track_b_res, lookup_bench, figures_dir)
    plot_act4_allocation(track_b_res, figures_dir)
    plot_act4_sensitivity(track_b_res, figures_dir)


def plot_ab_diagnostics(ab_results: Dict[str, object], balance_df: pd.DataFrame, figures_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    aa = ab_results["aa_simulation"]
    axes[0].hist(ab_results["aa_pvals_visit"], bins=20, density=True, color=PALETTE["blue"], alpha=0.75, edgecolor="white")
    axes[0].axhline(1.0, color=PALETTE["red"], linestyle="--", linewidth=1.6, label="Uniform(0,1)")
    axes[0].set_title(f"A/A Null Uniformity (1,000 Splits)\nFPR@5% = {aa['visit_fpr_at_005']*100:.1f}%, KS p = {aa['visit_ks_pvalue']:.3f}", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Two-Sided P-Value"); axes[0].set_ylabel("Density"); axes[0].legend(frameon=False)

    bal_top = balance_df.head(10).iloc[::-1]
    axes[1].scatter(bal_top["abs_smd"], bal_top["covariate"], color=PALETTE["teal"], s=55, zorder=3)
    axes[1].hlines(bal_top["covariate"], 0, bal_top["abs_smd"], color=PALETTE["teal"], alpha=0.45)
    axes[1].axvline(0.05, color=PALETTE["red"], linestyle="--", linewidth=1.5, label="|SMD| = 0.05 Threshold")
    axes[1].set_xlim(0, 0.06)
    axes[1].set_title("Covariate Balance Check (Love Plot)\nAll 19 Covariates |SMD| < 0.013", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("|Standardized Mean Difference|"); axes[1].legend(frameon=False, loc="lower right")

    metrics = ["visit", "conversion", "spend"]
    m_labels = ["Visit Rate", "Conversion Rate", "Spend (GMV)"]
    c_vr = [ab_results["cuped"][m]["classic_cuped_log_history"]["variance_reduction_pct"] for m in metrics]
    m_vr = [ab_results["cuped"][m]["ml_cuped_cupac"]["variance_reduction_pct"] for m in metrics]
    x = np.arange(3); w = 0.34
    b1 = axes[2].bar(x - w / 2, c_vr, width=w, color=PALETTE["slate"], label="Classic CUPED (log history)")
    b2 = axes[2].bar(x + w / 2, m_vr, width=w, color=PALETTE["blue"], label="5-Fold ML-CUPED (CUPAC)")
    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            axes[2].text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.5)
    axes[2].set_xticks(x); axes[2].set_xticklabels(m_labels); axes[2].set_ylim(0, max(m_vr) * 1.32)
    axes[2].set_ylabel("Absolute Variance Reduction (%)")
    axes[2].set_title("CUPED vs ML-CUPED (Absolute VR %)\nBounded by R² on Coarse Pre-Experiment Covariates", fontsize=10.2, fontweight="bold")
    axes[2].legend(frameon=False)
    plt.tight_layout()
    fig.savefig(figures_dir / "01_ab_diagnostics_aa_smd_cuped.png", bbox_inches="tight")
    plt.close(fig)


def plot_hillstrom_audit(hillstrom_audit: Dict[str, object], figures_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    cf6 = hillstrom_audit["cross_fitted_6seed_spend_audit"]
    sd_df = pd.DataFrame(cf6["seed_details"])
    diffs = sd_df["dr_minus_naive_per_user"].to_numpy()
    err_lo = diffs - np.array([c[0] for c in sd_df["dr_minus_naive_ci95"]])
    err_hi = np.array([c[1] for c in sd_df["dr_minus_naive_ci95"]]) - diffs
    y_pos = np.arange(len(sd_df))

    axes[0].errorbar(diffs, y_pos, xerr=[err_lo, err_hi], fmt="o", color=PALETTE["blue"], ecolor=PALETTE["slate"], elinewidth=2, capsize=4, markersize=7)
    axes[0].axvline(0, color=PALETTE["red"], linestyle="--", linewidth=1.6, label="Zero Difference (Null)")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([f"Seed {s}" for s in sd_df["seed"]])
    req_k = cf6["required_n_80pct_power_for_0029_diff"] / 1e4
    axes[0].set_xlabel("DR-OPE Paired Net Profit Diff: Causal MILP − Naive ($/user, 95% CI)")
    axes[0].set_title(
        f"Act I Forensic Audit (Hillstrom 64k, 6-Seed 5-Fold Cross-Fit)\n"
        f"All 95% CIs Span 0 — Detecting $0.029/user Needs ~{req_k:.0f}万 Users (80% Power)",
        fontsize=10.0,
        fontweight="bold",
    )
    axes[0].legend(frameon=False, loc="lower right")
    axes[0].grid(axis="x", alpha=0.22)

    rv = hillstrom_audit["one_line_rule_vs_ml_visits_per_100"]
    r_labels = ["1-Line Heuristic Rule\n(Womens_Only→W, Else→M)", "5-Fold ML Multi-Arm\n(X-Learner Personalized)", "Blanket All\n(Mens E-Mail)"]
    r_vals = [
        rv["rule_womens_only_to_womens_else_mens"]["inc_visits_per_100"],
        rv["ml_multi_arm_xlearner"]["inc_visits_per_100"],
        rv["blanket_all_mens"]["inc_visits_per_100"],
    ]
    r_cis = [
        rv["rule_womens_only_to_womens_else_mens"]["ci95"],
        rv["ml_multi_arm_xlearner"]["ci95"],
        rv["blanket_all_mens"]["ci95"],
    ]
    r_err = [[v - c[0] for v, c in zip(r_vals, r_cis)], [c[1] - v for v, c in zip(r_vals, r_cis)]]
    bars_r = axes[1].bar(r_labels, r_vals, yerr=r_err, capsize=5, color=[PALETTE["teal"], PALETTE["blue"], PALETTE["slate"]], alpha=0.9)
    axes[1].set_ylim(0, max(c[1] for c in r_cis) * 1.22)
    for bar, val in zip(bars_r, r_vals):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 0.55, f"+{val:.2f}", ha="center", fontsize=9.5, fontweight="bold")
    axes[1].set_ylabel("Incremental Visits per 100 Users (± 95% SNIPS CI)")
    axes[1].set_title(
        f"Model Skepticism Check (Hillstrom 64k Visits)\n"
        f"1-Line Rule Matches/Beats ML (Paired Diff p = {rv['rule_minus_ml_paired']['p_value']:.3f})",
        fontsize=10.0,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(figures_dir / "02_hillstrom_forensic_audit.png", bbox_inches="tight")
    plt.close(fig)


def plot_criteo_ranking(criteo_res: Dict[str, object], figures_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.0))
    q_curves = criteo_res["visit_qini_curves"]
    pq = criteo_res["paired_bootstrap_qini_best_vs_naive"]
    best_m = criteo_res["best_causal_model_visit"]

    style_map = {
        "X_Learner": (PALETTE["blue"], "-", 2.5),
        "DR_Learner": (PALETTE["teal"], "-", 2.3),
        "T_Learner": (PALETTE["amber"], "--", 2.0),
        "S_Learner": (PALETTE["purple"], "-.", 2.0),
        "Naive_Propensity": (PALETTE["red"], ":", 2.3),
    }
    ref_c = next(iter(q_curves.values()))
    axes[0].plot(np.array(ref_c["curve_x"]) * 100, ref_c["curve_random"], color="black", linestyle="--", lw=1.2, alpha=0.7, label="Random Baseline")
    for mname, qd in q_curves.items():
        col, ls, lw = style_map.get(mname, (PALETTE["slate"], "-", 1.8))
        axes[0].plot(
            np.array(qd["curve_x"]) * 100,
            qd["curve_qini"],
            color=col,
            linestyle=ls,
            linewidth=lw,
            label=f"{mname} (Qini={qd['qini_area_over_random']:+.0f})",
        )
    axes[0].set_xlabel("Population Targeted (%)")
    axes[0].set_ylabel("Cumulative Incremental Visits")
    axes[0].set_title(
        f"Act II Real Criteo RCT (500k Held-Out)\n"
        f"{best_m} vs Naive Paired Qini Diff = {pq['qini_diff']:+.0f} (p={pq['p_value_two_sided']:.4f})",
        fontsize=10.0,
        fontweight="bold",
    )
    axes[0].legend(frameon=True, facecolor="white", fontsize=8.0, loc="lower right")
    axes[0].grid(alpha=0.22)

    # 3b: Empirical uplift by predicted decile (decile 10 rebounds, so not strictly monotonic)
    cal = criteo_res["cate_calibration"]
    dec_df = pd.DataFrame(cal["deciles"])
    bar_cols = [PALETTE["teal"] if d <= 3 else (PALETTE["blue"] if u > 0 else PALETTE["red"]) for d, u in zip(dec_df["decile"], dec_df["empirical_uplift"])]
    axes[1].bar(dec_df["decile"], dec_df["empirical_uplift"] * 100, yerr=dec_df["se"] * 196, capsize=3, color=bar_cols, alpha=0.9)
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set_xticks(dec_df["decile"])
    axes[1].set_xlabel("Predicted Uplift Decile (1 = Highest)")
    axes[1].set_ylabel("Empirical Visit Uplift (pp ± 95% CI)")
    axes[1].set_title(
        f"Real Criteo 500k: Uplift by Predicted Decile\nSpearman ρ = {cal['decile_spearman_rho']:.3f} (p = {cal['decile_spearman_p']:.2e})",
        fontsize=10.0,
        fontweight="bold",
    )

    # 3c: CATE Calibration Curve (Predicted vs Realized Uplift)
    pred_pp = dec_df["pred_score_mean"] * 100
    emp_pp = dec_df["empirical_uplift"] * 100
    lo_b = min(pred_pp.min(), emp_pp.min()) - 0.3
    hi_b = max(pred_pp.max(), emp_pp.max()) + 0.5
    axes[2].plot([lo_b, hi_b], [lo_b, hi_b], color="black", linestyle="--", lw=1.3, label="Perfect Calibration (y = x)")
    axes[2].errorbar(pred_pp, emp_pp, yerr=dec_df["se"] * 196, fmt="o-", color=PALETTE["purple"], capsize=3, lw=1.8, label=f"{best_m} Deciles")
    axes[2].set_xlabel("Mean Predicted CATE (pp)")
    axes[2].set_ylabel("Empirical RCT Uplift (pp ± 95% CI)")
    axes[2].set_title(
        f"CATE Calibration Check (500k Held-Out)\nSlope = {cal['calibration_slope']:.2f}, ECE = {cal['cate_ece']*100:.3f}pp",
        fontsize=10.0,
        fontweight="bold",
    )
    axes[2].legend(frameon=False, loc="upper left")
    axes[2].grid(alpha=0.22)
    plt.tight_layout()
    fig.savefig(figures_dir / "03_criteo_1_5m_qini_and_deciles.png", bbox_inches="tight")
    plt.close(fig)


def plot_criteo_policy_and_scaling(criteo_res: Dict[str, object], track_b_res: Dict[str, object], figures_dir: Path) -> None:
    best_m = criteo_res["best_causal_model_visit"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.0))
    bp = pd.DataFrame(criteo_res["budget_policy_drope_comparison"])
    x_b = np.arange(len(bp)); w_b = 0.25
    c_vals = bp["causal_inc_visits_per_100"].to_numpy()
    n_vals = bp["naive_inc_visits_per_100"].to_numpy()
    r_vals = bp["random_inc_visits_per_100"].to_numpy()
    axes[0].bar(x_b - w_b, r_vals, width=w_b, color=PALETTE["slate"], label="Random Targeting")
    axes[0].bar(x_b, n_vals, width=w_b, color=PALETTE["red"], label="Naive Propensity")
    b_c = axes[0].bar(x_b + w_b, c_vals, width=w_b, color=PALETTE["teal"], label=f"Causal ({best_m})")
    for i, (bar, row) in enumerate(zip(b_c, bp.to_dict(orient="records"))):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.03,
            f"+{row['causal_inc_visits_per_100']:.2f}\n({row['lift_vs_naive_pct']:+.1f}% vs Naive)",
            ha="center",
            fontsize=8.0,
            fontweight="bold",
            color="#0F766E",
        )
    axes[0].set_xticks(x_b)
    axes[0].set_xticklabels([f"Top {int(p)}% Budget" for p in bp["targeting_cap_pct"]])
    axes[0].set_ylim(0, max(c_vals.max(), n_vals.max()) * 1.32)
    axes[0].set_ylabel("DR-OPE Incremental Visits per 100 Users")
    axes[0].set_title("Real Criteo 500k: DR-OPE Visits Under Budget Caps (Beats Random ~2.6x)\nNon-Saturated 4.7% Baseline -> Uplift Ties Naive; DR-OPE Cuts SE by 17%", fontsize=9.8, fontweight="bold")
    axes[0].legend(frameon=False)

    # 4b: MILP vs Lagrangian Dual Runtime Scaling
    sc_df = pd.DataFrame(track_b_res["scalability_benchmark"])
    n_sizes = [12_800, 100_000, 500_000, 1_000_000]
    dual_ms = [float(sc_df.loc[sc_df["n_users"] == n_u, "lagrangian_dual_ms"].iloc[0]) for n_u in n_sizes]
    milp_12k = float(sc_df.loc[sc_df["n_users"] == 12_800, "milp_exact_ms"].iloc[0])
    gap_12k = float(sc_df.loc[sc_df["n_users"] == 12_800, "optimality_gap_pct"].iloc[0])

    axes[1].plot(np.array(n_sizes) / 1e3, dual_ms, marker="o", lw=2.5, color=PALETTE["blue"], label=f"Lagrangian Dual O(N·K) (Gap vs MILP = {gap_12k:.3f}%)")
    axes[1].scatter([12.8], [milp_12k], s=140, color=PALETTE["red"], zorder=5, label=f"Exact HiGHS MILP @ 12.8k = {milp_12k:.0f} ms")
    for nu, ms in zip(n_sizes, dual_ms):
        axes[1].annotate(f"{ms:.0f} ms", (nu / 1e3, ms), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, fontweight="bold")
    axes[1].set_xlabel("Number of Users Solved (Thousands)")
    axes[1].set_ylabel("Wall-Clock Solve Time (ms)")
    axes[1].set_title(
        f"Production OR Scalability: Exact MILP vs Lagrangian Dual\n"
        f"1,000,000 Users Solved in {dual_ms[-1]:.0f} ms (Linear O(N·K) Scaling)",
        fontsize=10.0,
        fontweight="bold",
    )
    axes[1].legend(frameon=True, facecolor="white", fontsize=8.5, loc="upper left")
    axes[1].grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(figures_dir / "04_criteo_drope_policy_and_scalability.png", bbox_inches="tight")
    plt.close(fig)


def plot_act4_policies(track_b_res: Dict[str, object], lookup_bench: Dict[str, object], figures_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 4.6), gridspec_kw={"width_ratios": [1.25, 1]})
    ink = "#334155"

    # Left: simulator-true profit of each policy, mean of the splits (dots: single splits)
    ax = axes[0]
    rows = lookup_bench["policies"]
    y = np.arange(len(rows))[::-1]
    names = [r["policy"] + (f" ({r['n_cells']} cells)" if r["n_cells"] else "") for r in rows]
    vals = [r["mean_profit_rmb_m"] for r in rows]
    is_model = [r["policy"].startswith("Uplift model") for r in rows]
    ax.barh(y, vals, height=0.52, color=["#0F766E" if m else "#94A3B8" for m in is_model])
    for yi, r in zip(y, rows):
        ax.scatter(r["profit_by_split"], np.full(len(r["profit_by_split"]), yi), s=16, color=ink, edgecolors="white", linewidths=0.6, zorder=3)
        ax.text(max(r["profit_by_split"]) + 0.3, yi, f"{r['mean_profit_rmb_m']:.1f}", va="center", fontsize=9, color=ink)
    ax.set_yticks(y, names, fontsize=9)
    ax.set_xlim(0, max(vals) * 1.12)
    ax.set_xlabel(f"True monthly profit in the simulator (RMB million; bar = mean of {lookup_bench['n_splits']} splits, dots = splits)")
    n_cells = max(r["n_cells"] or 0 for r in rows)
    share = [r["pct_of_uplift_model"] for r in rows if r["n_cells"] == n_cells]
    ax.set_title(
        f"Simulated coupons: {n_cells}-cell tables reach {min(share):.0f}% to {max(share):.0f}% of the uplift model's profit",
        fontsize=10.5, fontweight="bold", loc="left",
    )  # fmt: skip
    ax.grid(axis="x", alpha=0.22)
    ax.set_axisbelow(True)

    # Right: what penalising uncertain estimates does to the forecast and to the outcome
    ax = axes[1]
    sh = pd.DataFrame(track_b_res["winners_curse_shrinkage_ablation"])
    for col, label, color in (
        ("pred_monthly_profit_rmb_m", "Model's own forecast", "#DC2626"),
        ("true_dgp_monthly_profit_rmb_m", "True profit in the simulator", "#0F766E"),
        ("dr_ope_monthly_profit_rmb_m", "DR-OPE estimate on test users", "#2563EB"),
    ):
        ax.plot(sh["gamma_se_penalty"], sh[col], marker="o", ms=6, lw=2, color=color, markeredgecolor="white", label=label)
    ax.set_xlabel("Penalty γ (each estimate becomes effect − γ × standard error)")
    ax.set_ylabel("Monthly profit (RMB million)")
    ax.set_ylim(0, None)
    ax.set_title("Penalising uncertain estimates fixes the forecast, not the profit", fontsize=10.5, fontweight="bold", loc="left")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.grid(alpha=0.22)
    plt.tight_layout()
    fig.savefig(figures_dir / "05_trackB_fair_baselines_and_winners_curse.png", bbox_inches="tight")
    plt.close(fig)


def plot_act4_allocation(track_b_res: Dict[str, object], figures_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))
    rfm_mix = pd.DataFrame(track_b_res["rfm_tier_allocation_pct"]).set_index("rfm_segment")
    rfm_mix.plot(kind="barh", stacked=True, ax=axes[0], color=[PALETTE["light"], "#93C5FD", PALETTE["blue"], PALETTE["navy"]], edgecolor="white")
    axes[0].set_xlabel("Share of Users Assigned to Each Tier (%)"); axes[0].set_ylabel("")
    axes[0].set_title("Optimal Multi-Tier Coupon Mix by RFM Segment\n(Holdout Sure Things; Allocate 10/20元 to At-Risk High-Value)", fontsize=10.0, fontweight="bold")
    axes[0].legend(title="Assigned Tier", frameon=True, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=4, fontsize=8.5)

    ef_df = pd.DataFrame(track_b_res["efficient_frontier"])
    l1 = axes[1].plot(ef_df["monthly_budget_rmb_m"], ef_df["inc_profit_rmb_m"], marker="o", color=PALETTE["blue"], lw=2.4, label="Monthly Inc. Net Profit (¥M)")
    axes[1].axvline(10.0, color=PALETTE["red"], linestyle="--", lw=1.3, label="Target Budget = ¥10M")
    axes[1].set_xlabel("Monthly Budget Cap (¥ Million)"); axes[1].set_ylabel("Monthly Inc. Profit (¥M)", color=PALETTE["blue"])
    axes[1].grid(alpha=0.22)
    ax2 = axes[1].twinx()
    l2 = ax2.plot(ef_df["monthly_budget_rmb_m"], ef_df["iroi"], marker="s", linestyle="--", color=PALETTE["teal"], lw=2.2, label="Incremental ROI (x)")
    ax2.set_ylabel("Incremental ROI (x)", color=PALETTE["teal"]); ax2.spines["top"].set_visible(False)
    lines = l1 + l2
    axes[1].legend(lines, [l.get_label() for l in lines], loc="center right", frameon=True, facecolor="white", fontsize=8.3)
    axes[1].set_title("Budget Efficient Frontier (DR-OPE Evaluated)\nIdentifying Marginal Return Inflection Point", fontsize=10.0, fontweight="bold")
    plt.tight_layout()
    fig.savefig(figures_dir / "06_trackB_rfm_allocation_and_frontier.png", bbox_inches="tight")
    plt.close(fig)


def plot_act4_sensitivity(track_b_res: Dict[str, object], figures_dir: Path) -> None:
    sens_df = pd.DataFrame(track_b_res["sensitivity_2d"])
    piv_profit = sens_df.pivot(index="gross_margin_pct", columns="cost_multiplier", values="monthly_inc_profit_rmb_m")
    piv_iroi = sens_df.pivot(index="gross_margin_pct", columns="cost_multiplier", values="iroi")
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.9))
    sns.heatmap(piv_profit, annot=True, fmt=".1f", cmap="RdYlGn", center=0.0, ax=axes[0], cbar_kws={"label": "Monthly Inc. Profit (¥M)"})
    axes[0].set_title("Sensitivity Stress Test: Monthly Incremental Profit (¥M)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Subsidy Cost Multiplier"); axes[0].set_ylabel("Platform Gross Margin (%)")
    sns.heatmap(piv_iroi, annot=True, fmt=".2f", cmap="RdYlGn", center=0.0, ax=axes[1], cbar_kws={"label": "Incremental ROI (x)"})
    axes[1].set_title("Sensitivity Stress Test: Incremental ROI (x)", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Subsidy Cost Multiplier"); axes[1].set_ylabel("Platform Gross Margin (%)")
    plt.tight_layout()
    fig.savefig(figures_dir / "07_trackB_sensitivity_heatmap.png", bbox_inches="tight")
    plt.close(fig)
