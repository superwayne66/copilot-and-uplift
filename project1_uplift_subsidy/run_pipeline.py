"""Run Project 1 end to end. Hillstrom ships with the repository, so a fresh clone runs without downloads.

  Act I    Hillstrom RCT, 64,000 users: warehouse, RFM, A/B diagnostics, six cross-fitted runs, one-line rule vs ML
  Act II   Criteo uplift v2.1, 13,979,592 rows: full audit, then 1.5M rows for model comparison and policy value
  Act III  Alibaba Lazada vouchers: models trained on 926,669 biased log rows, tested on a 181,669-user RCT
  Act IV   Simulated 5/10/20 RMB coupons on Hillstrom covariates: budget allocation, MILP vs Lagrangian dual

Acts II and III need files that are too large for the repository. When one is missing, its act is skipped and
the results saved in outputs/ are kept:
  data/raw/criteo-uplift-v2.1.csv.gz
      https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/criteo-research-uplift-v2.1.csv.gz
  data/raw/lazada/lzd_data_public/full_trainset.csv and full_testset.csv
      https://github.com/kailiang-zhong/DESCN (data/Lazada_dataset)
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from project1_uplift_subsidy.src.ab_experiment import run_full_ab_suite
from project1_uplift_subsidy.src.criteo_scale import CRITEO_GZ_PATH, run_criteo_industrial_experiment
from project1_uplift_subsidy.src.data_loader import (
    PROJECT_DIR,
    build_multitier_coupon_dataset,
    build_warehouse,
    load_feature_wide_table,
    prepare_model_matrix,
)
from project1_uplift_subsidy.src.eda_rfm import run_user_eda
from project1_uplift_subsidy.src.hillstrom_audit import run_hillstrom_forensic_audit
from project1_uplift_subsidy.src.lazada_data_fusion import run_lazada_data_fusion
from project1_uplift_subsidy.src.lazada_debias import (
    LAZADA_TEST,
    LAZADA_TRAIN,
    run_lazada_observational_debiasing,
)
from project1_uplift_subsidy.src.lookup_benchmark import add_simulator_truth, run_lookup_table_benchmark
from project1_uplift_subsidy.src.optimizer import run_track_b_multitier_coupon_optimization
from project1_uplift_subsidy.src.uplift_models import (
    MultiArmDRLearner,
    NaivePropensityModel,
)
from project1_uplift_subsidy.src.visualizations import generate_all_charts_v2


def _run_criteo(tables_dir: Path) -> Dict[str, object]:
    res = run_criteo_industrial_experiment(sample_n=1_500_000, test_n=500_000, seed=42)
    pd.DataFrame(res["visit_model_comparison"]).to_csv(tables_dir / "act2_criteo_model_comparison.csv", index=False)
    pd.DataFrame(res["cate_calibration"]["deciles"]).to_csv(tables_dir / "act2_criteo_deciles_calibration.csv", index=False)
    pd.DataFrame(res["budget_policy_drope_comparison"]).to_csv(tables_dir / "act2_criteo_drope_policies.csv", index=False)
    pq = res["paired_bootstrap_qini_best_vs_naive"]
    print(
        f"      Criteo 13.98M Audited | Best Causal ({res['best_causal_model_visit']}) vs Naive Paired Qini Diff = "
        f"{pq['qini_diff']:+.1f} (95% CI [{pq['ci95_low']:+.1f}, {pq['ci95_high']:+.1f}], p={pq['p_value_two_sided']:.4f})"
    )
    print(
        f"      Decile Spearman rho = {res['cate_calibration']['decile_spearman_rho']:.3f} | "
        f"Lagrangian Dual 1M users solve = {res['lagrangian_dual_1m_benchmark']['solve_1m_users_ms']:.1f} ms"
    )
    for row in res["budget_policy_drope_comparison"]:
        print(
            f"      Top {row['targeting_cap_pct']:2d}% Cap | Causal=+{row['causal_inc_visits_per_100']:.3f} vs "
            f"Naive=+{row['naive_inc_visits_per_100']:.3f} ({row['lift_vs_naive_pct']:+.1f}%, p={row['paired_vs_naive_p']:.4g}) | "
            f"DR-OPE SE Reduction vs SNIPS={row['dr_ope_se_reduction_vs_snips_pct']:+.1f}%"
        )
    return res


def main() -> None:
    t0 = time.perf_counter()
    outputs_dir = PROJECT_DIR / "outputs"
    tables_dir = outputs_dir / "tables"
    figures_dir = outputs_dir / "figures"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    results_path = outputs_dir / "project1_results.json"
    saved = json.loads(results_path.read_text(encoding="utf-8")) if results_path.exists() else {}

    print("=" * 82)
    print("PROJECT 1 (AUDITED V2): CAUSAL UPLIFT FORENSICS, CRITEO 13.98M & LAGRANGIAN DUAL")
    print("=" * 82)

    # 1. Hillstrom DuckDB Warehouse & EDA & A/B Suite
    print("[1/5] Building Hillstrom DuckDB warehouse, RFM EDA, and A/B + ML-CUPED suite...")
    wh_summary = build_warehouse()
    df = load_feature_wide_table()
    eda_res = run_user_eda(df, output_dir=outputs_dir)
    ab_res = run_full_ab_suite(df, output_dir=outputs_dir)
    balance_df = pd.read_csv(tables_dir / "ab_covariate_balance_smd.csv")
    print(
        f"      SRM p={ab_res['srm']['p_value']:.4f} | A/A FPR={ab_res['aa_simulation']['visit_fpr_at_005']*100:.1f}% | "
        f"Max |SMD|={ab_res['covariate_balance_summary']['max_abs_smd']:.4f} | "
        f"CUPED Visit VR: {ab_res['cuped']['visit']['classic_cuped_log_history']['variance_reduction_pct']:.2f}% -> "
        f"ML-CUPED {ab_res['cuped']['visit']['ml_cuped_cupac']['variance_reduction_pct']:.2f}%"
    )

    # 2. Act I: Full 64,000-user Forensic Audit (6-seed 5-fold cross-fit + 1-line rule + paired Qini)
    print("[2/5] Act I: Running 64k Hillstrom 6-seed cross-fitted audit & 1-line heuristic benchmark...")
    h_audit = run_hillstrom_forensic_audit(df, gross_margin=0.35, mail_cost=0.25, n_seeds=6)
    cf6 = h_audit["cross_fitted_6seed_spend_audit"]
    rv = h_audit["one_line_rule_vs_ml_visits_per_100"]
    pq_h = h_audit["paired_bootstrap_qini_cf_vs_naive_visit"]
    print(
        f"      Full-64k Blanket Mens iROI = {h_audit['full_64k_blanket_mens']['iroi']:+.2f}x "
        f"(CI95: {h_audit['full_64k_blanket_mens']['ci95_per_user_low']:+.3f}..{h_audit['full_64k_blanket_mens']['ci95_per_user_high']:+.3f}/user)"
    )
    print(
        f"      6-Seed Cross-Fit DR-MILP vs Naive: wins={cf6['dr_learner_wins_vs_naive']}, "
        f"mean_diff=${cf6['mean_dr_minus_naive_per_user']:+.4f}/user, sig={cf6['any_seed_stat_sig_005']}, "
        f"80%-power req N={cf6['required_n_80pct_power_for_0029_diff']:,}"
    )
    print(
        f"      1-Line Rule vs ML Visits/100: Rule=+{rv['rule_womens_only_to_womens_else_mens']['inc_visits_per_100']:.2f} "
        f"vs ML=+{rv['ml_multi_arm_xlearner']['inc_visits_per_100']:.2f} (p={rv['rule_minus_ml_paired']['p_value']:.3f})"
    )
    print(
        f"      Hillstrom Paired Qini (CF - Naive): {pq_h['qini_diff']:+.2f}, 95% CI [{pq_h['ci95_low']:+.2f}, {pq_h['ci95_high']:+.2f}], p={pq_h['p_value_two_sided']:.4f}"
    )
    pd.DataFrame(cf6["seed_details"]).to_csv(tables_dir / "act1_hillstrom_6seed_audit.csv", index=False)

    # 3. Act II: Real Criteo Uplift v2.1 (13.98M Out-of-Core Audit + 1.5M Experiment)
    if CRITEO_GZ_PATH.exists():
        print("[3/5] Act II: Running Real Criteo Uplift v2.1 (13.98M audit + 1.5M uplift & DR-OPE)...")
        criteo_res = _run_criteo(tables_dir)
    else:
        criteo_res = saved.get("act2_criteo_13_98m_scale")
        print(f"[3/5] Act II skipped: {CRITEO_GZ_PATH.name} not found. {'Keeping the saved results.' if criteo_res else ''}")

    # 4. Act IV: simulated 5/10/20 RMB coupons: fair baselines, MILP vs dual, uncertainty shrinkage
    print("[4/5] Act IV: Running simulated multi-tier coupons (baselines, MILP vs Lagrangian dual, shrinkage)...")
    X_all, _ = prepare_model_matrix(df)
    strat = df["treatment_arm"].astype(str) + "_" + df["conversion"].astype(str)
    tr_idx, te_idx = train_test_split(df.index.to_numpy(), test_size=0.20, random_state=42, stratify=strat)
    X_tr, X_te = X_all.loc[tr_idx].reset_index(drop=True), X_all.loc[te_idx].reset_index(drop=True)

    df_b = build_multitier_coupon_dataset(df, seed=2026)
    df_b_tr = df_b.loc[tr_idx].reset_index(drop=True)
    df_b_te = df_b.loc[te_idx].reset_index(drop=True)
    arms_b_tr = df_b_tr["coupon_arm"].to_numpy(dtype=int)
    gmv_b_tr = df_b_tr["gmv"].to_numpy(dtype=float)
    conv_b_tr = df_b_tr["conversion"].to_numpy(dtype=float)

    # Fit 3-bootstrap-ensemble MultiArmDRLearner to estimate both CATE point & per-user uncertainty SE!
    cate_ens = []
    mu_gmv_ens = []
    rng_b = np.random.default_rng(77)
    for b_seed in range(3):
        if b_seed == 0:
            b_idx = np.arange(len(X_tr))
        else:
            b_idx = rng_b.integers(0, len(X_tr), size=len(X_tr))
        mdl_g = MultiArmDRLearner([1, 2, 3], is_binary=False, seed=100 + b_seed * 17).fit(
            X_tr.iloc[b_idx].reset_index(drop=True), arms_b_tr[b_idx], gmv_b_tr[b_idx]
        )
        pr_g = mdl_g.predict(X_te)
        cate_ens.append(pr_g.cate_matrix)
        mu_gmv_ens.append(pr_g.arm_mu_matrix)

    cate_stack = np.stack(cate_ens, axis=0)
    pred_cate_mean = cate_stack[0]  # full-sample model for point estimate
    pred_cate_se = np.std(cate_stack, axis=0, ddof=1)
    pred_gmv_arms = mu_gmv_ens[0]

    mdl_conv = MultiArmDRLearner([1, 2, 3], is_binary=True, seed=202).fit(X_tr, arms_b_tr, conv_b_tr)
    pred_conv_arms = mdl_conv.predict(X_te).arm_mu_matrix

    naive_b_scores = NaivePropensityModel(is_binary=True, seed=42).fit(
        X_tr, (arms_b_tr > 0).astype(int), conv_b_tr
    ).predict(X_te)

    track_b_opt = run_track_b_multitier_coupon_optimization(
        test_df_b=df_b_te,
        pred_cate_gmv=pred_cate_mean,
        pred_cate_se=pred_cate_se,
        pred_conv_arms=pred_conv_arms,
        pred_gmv_arms=pred_gmv_arms,
        naive_propensity_score=naive_b_scores,
        gross_margin=0.32,
        platform_monthly_budget_rmb=10_000_000.0,
        platform_monthly_users=4_000_000,
    )

    pd.DataFrame(track_b_opt["scalability_benchmark"]).to_csv(tables_dir / "act3_milp_vs_lagrangian_scalability.csv", index=False)
    pd.DataFrame(track_b_opt["winners_curse_shrinkage_ablation"]).to_csv(tables_dir / "act3_winners_curse_shrinkage.csv", index=False)
    pd.DataFrame(track_b_opt["rfm_tier_allocation_pct"]).to_csv(tables_dir / "trackB_rfm_tier_allocation.csv", index=False)
    pd.DataFrame(track_b_opt["efficient_frontier"]).to_csv(tables_dir / "trackB_efficient_frontier.csv", index=False)
    pd.DataFrame(track_b_opt["sensitivity_2d"]).to_csv(tables_dir / "trackB_sensitivity_2d.csv", index=False)

    print("      Lookup tables vs uplift model over six splits...")
    lookup_bench = run_lookup_table_benchmark(df)
    pd.DataFrame(lookup_bench["policies"]).to_csv(tables_dir / "act4_lookup_table_benchmark.csv", index=False)

    # Export parquet for Streamlit interactive simulator
    sim_export = df_b_te[["user_id", "rfm_segment", "channel", "zip_code", "newbie", "recency_months", "history_spend", "coupon_arm", "gmv", "subsidy_cost"]].copy()
    for idx, val in enumerate([5, 10, 20]):
        sim_export[f"pred_cate_gmv_{val}"] = np.round(pred_cate_mean[:, idx], 4)
        sim_export[f"pred_cate_se_{val}"] = np.round(pred_cate_se[:, idx], 4)
        sim_export[f"pred_conv_{val}"] = np.round(pred_conv_arms[:, idx + 1], 5)
    sim_export["pred_conv_0"] = np.round(pred_conv_arms[:, 0], 5)
    sim_export["naive_score"] = np.round(naive_b_scores, 5)
    sim_export = add_simulator_truth(sim_export, df_b_tr, df_b_te)
    sim_export.to_parquet(outputs_dir / "trackB_test_predictions.parquet", index=False)

    # 5. Charts for the acts that ran, and one JSON with every act's results
    print("[5/5] Drawing charts and saving project1_results.json...")
    generate_all_charts_v2(
        ab_results=ab_res,
        balance_df=balance_df,
        hillstrom_audit=h_audit,
        criteo_res=criteo_res,
        track_b_res=track_b_opt,
        lookup_bench=lookup_bench,
        figures_dir=figures_dir,
    )

    # Act III and IIIb: Alibaba Lazada, biased logs -> randomized trial, and how large a holdout must be (figures 08 and 09)
    if LAZADA_TRAIN.exists() and LAZADA_TEST.exists():
        print("[+] Act III: Running Lazada debiasing (926,669 biased log rows -> 181,669-user RCT)...")
        lazada_res = run_lazada_observational_debiasing(LAZADA_TRAIN, LAZADA_TEST, seed=42)
        print("[+] Act IIIb: How large must a randomized holdout be?")
        lazada_fusion_res = run_lazada_data_fusion(LAZADA_TRAIN, LAZADA_TEST)
    else:
        lazada_path = outputs_dir / "lazada_debiasing_results.json"
        lazada_res = json.loads(lazada_path.read_text(encoding="utf-8")) if lazada_path.exists() else None
        fusion_path = outputs_dir / "lazada_data_fusion_results.json"
        lazada_fusion_res = json.loads(fusion_path.read_text(encoding="utf-8")) if fusion_path.exists() else None
        print(f"[+] Act III / IIIb skipped: Lazada CSV files not found. {'Keeping the saved results.' if lazada_res else ''}")

    summary_payload = {
        "warehouse": wh_summary,
        "eda": eda_res,
        "ab_experiment": {k: v for k, v in ab_res.items() if k != "aa_pvals_visit"},
        "act1_hillstrom_forensic_audit": h_audit,
        "act2_criteo_13_98m_scale": {k: v for k, v in (criteo_res or {}).items() if k != "visit_qini_curves"} or None,
        "act3_lazada_1_11m_debiasing": lazada_res,
        "act3b_lazada_rct_data_fusion": lazada_fusion_res,
        "act4_trackB_multitier_or": track_b_opt,
        "act3_trackB_multitier_or": track_b_opt,
        "act4_lookup_table_benchmark": lookup_bench,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    results_path.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 82)
    print(f"PROJECT 1 V2 COMPLETE in {summary_payload['runtime_seconds']:.1f}s!")
    print("Act IV simulated coupons (DR-OPE monthly profit | simulator's true profit):")
    for pname, pv in track_b_opt["policy_comparison"].items():
        print(
            f"  - {pname:36s} | DR-OPE=¥{pv['dr_ope_monthly_profit_rmb_m']:5.2f}M "
            f"(CI {pv['dr_ope_ci95_rmb_m']}) | DGP=¥{pv['dgp_exact_monthly_profit_rmb_m']:5.2f}M | "
            f"Cost=¥{pv['scaled_monthly_cost_rmb_m']:5.2f}M"
        )
    print("Mean true profit over six simulator splits (RMB million):")
    for r in lookup_bench["policies"]:
        print(f"  - {r['policy']:46s} {r['mean_profit_rmb_m']:5.2f}  ({r['pct_of_uplift_model']:.0f}% of the uplift model)")
    print("=" * 82)


if __name__ == "__main__":
    main()
