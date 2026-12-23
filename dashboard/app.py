"""Unified Interactive Executive Dashboard (Audited V2):
  - Project 1: Act I Hillstrom 64k Forensic Audit | Act II Real Criteo 13.98M Scale |
               Act III Live Lagrangian Dual O(N*K) Multi-Tier Budget Simulator
  - Project 2: Live Statistically Gated & Model-Routed Analytics Copilot |
               Blind 240-Anomaly / 40-Null Audit & Strict Uniform 5-Way Ablation Explorer

Launch:
  streamlit run dashboard/app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from project1_uplift_subsidy.src.evaluation import evaluate_policy_snips
from project1_uplift_subsidy.src.optimizer import solve_lagrangian_dual
from project2_analytics_copilot.src.agent import ABLATION_CONFIGS, AnalyticsCopilotAgent
from project2_analytics_copilot.src.llm_client import LLMClient
from project2_analytics_copilot.src.retriever import HybridRAGRetriever
from project2_analytics_copilot.src.warehouse_builder import DB_PATH

P1_OUT = ROOT_DIR / "project1_uplift_subsidy" / "outputs"
P2_OUT = ROOT_DIR / "project2_analytics_copilot" / "outputs"

st.set_page_config(page_title="Causal Uplift Audit & Attribution Agent Eval", page_icon="📊", layout="wide")


@st.cache_data
def load_p1():
    p = P1_OUT / "project1_results.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


@st.cache_data
def load_lazada():
    p = P1_OUT / "lazada_debiasing_results.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


@st.cache_data
def load_p1_sim():
    p = P1_OUT / "trackB_test_predictions.parquet"
    return pd.read_parquet(p) if p.exists() else None


@st.cache_data
def load_p2():
    p = P2_OUT / "project2_eval_results.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


@st.cache_resource
def load_retriever():
    return HybridRAGRetriever(use_neural_models=False)


st.title("📊 Causal Uplift Forensics & Trustworthy Attribution Agent Evaluation")
st.caption(
    "Project 1: Hillstrom 64k Cross-Fitted Audit + Criteo 13.98M Scale + Lagrangian Dual OR  |  "
    "Project 2: Statistically Gated Root-Cause Attribution (240 Blind Anomalies + 40 Null Weeks) & Strict Uniform 5-Way Ablation"
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🔬 P1: Act I–III 真实数据审计 (Hillstrom / Criteo 13.98M / Lazada 1.11M)",
        "💰 P1: Act IV 实时拉格朗日对偶预算模拟器",
        "🤖 P2: 实时归因 Copilot (支持并行与大小模型路由)",
        "📏 P2: 240盲测门控 & 统一尺子 5 组消融评测",
    ]
)

p1 = load_p1()
lazada = load_lazada()
p2 = load_p2()

with tab1:
    if not p1:
        st.warning("请先运行 `python -m project1_uplift_subsidy.run_pipeline`。")
    else:
        st.subheader("Act I — Hillstrom 64k 交叉拟合审计（揭穿单次切分假象 & 1 行规则对照）")
        ha = p1["act1_hillstrom_forensic_audit"]
        cf6 = ha["cross_fitted_6seed_spend_audit"]
        rv = ha["one_line_rule_vs_ml_visits_per_100"]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("全样本 64k 男装邮件真实 iROI", f"{ha['full_64k_blanket_mens']['iroi']:+.2f}x", "非单测试集 -0.31x")
        c2.metric("6 种子交叉拟合胜率 (DR vs Naive)", cf6["dr_learner_wins_vs_naive"], f"均差 ${cf6['mean_dr_minus_naive_per_user']:+.4f}/人")
        c3.metric("80% 功效所需样本量", f"{cf6['required_n_80pct_power_for_0029_diff']:,}", "测试集仅 12,800")
        c4.metric("1 行品类规则 vs ML (访问/百人)", f"+{rv['rule_womens_only_to_womens_else_mens']['inc_visits_per_100']:.2f}", f"ML=+{rv['ml_multi_arm_xlearner']['inc_visits_per_100']:.2f} (p={rv['rule_minus_ml_paired']['p_value']:.2f})")

        st.dataframe(pd.DataFrame(cf6["seed_details"]), use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("Act II — Real Criteo Uplift v2.1 (13,979,592 行全表审计 + 150 万分层实验)")
        cr = p1["act2_criteo_13_98m_scale"]
        aud = cr["full_13_98m_audit"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("全表扫描行数 (DuckDB)", f"{aud['total_rows']:,}", f"Treatment={aud['treatment_rate']*100:.1f}%")
        k2.metric("Top Decile 访问增益", f"+{cr['cate_calibration']['deciles'][0]['empirical_uplift']*100:.2f}pp", f"Calibration Slope={cr['cate_calibration']['calibration_slope']:.2f}")
        k3.metric("DR-OPE 相对 SNIPS 方差缩减", f"{cr['budget_policy_drope_comparison'][0]['dr_ope_se_reduction_vs_snips_pct']:+.1f}%", "SE Reduction @ Top 20%")
        k4.metric("拉格朗日对偶 100 万用户求解耗时", f"{cr['lagrangian_dual_1m_benchmark']['solve_1m_users_ms']:.1f} ms", "线性 O(N·K)")

        col_l, col_r = st.columns(2)
        with col_l:
            st.markdown("**500k 留出测试集模型对比**")
            st.dataframe(pd.DataFrame(cr["visit_model_comparison"]), use_container_width=True, hide_index=True)
        with col_r:
            st.markdown("**DR-OPE 预算约束策略对比（20% / 30% / 50%）**")
            st.dataframe(pd.DataFrame(cr["budget_policy_drope_comparison"]), use_container_width=True, hide_index=True)

        if lazada:
            st.divider()
            st.subheader("Act III — 阿里 Lazada 真实电商发券纠偏（92.7 万有偏生产日志 → 18.2 万真 RCT 留出验证）")
            sbf = lazada["selection_bias_forensics"]
            bal = lazada["covariate_balance_audit"]
            l1, l2, l3, l4 = st.columns(4)
            l1.metric("生产日志选择偏差放大倍数", f"{sbf['bias_overstatement_factor']:.1f}×", f"有偏 +{sbf['naive_train_lift_pp']:.2f}pp vs 真RCT +{sbf['true_rct_ate_pp']:.3f}pp")
            l2.metric("倾向得分 AUC (有偏 vs RCT)", f"{bal['propensity_auc_biased_train']:.3f}", f"真RCT测试集 = {bal['propensity_auc_true_rct_test']:.3f}")
            l3.metric("83维 Mean |SMD| 平衡修复", f"{bal['overlap_train_mean_abs_smd']:.3f}", f"原始 {bal['raw_train_mean_abs_smd']:.3f} → Overlap")
            l4.metric("最优纠偏 DR-Learner Qini", "+79.8", "vs Biased T (+29.2), Top30% p=0.035")

            lc1, lc2 = st.columns(2)
            with lc1:
                st.markdown("**7 组有偏日志训练模型 → 18.2 万真 RCT 测试集对比**")
                st.dataframe(pd.DataFrame(lazada["model_comparison_on_true_rct"]), use_container_width=True, hide_index=True)
            with lc2:
                st.markdown("**18.2 万真 RCT 覆盖率前沿（DR-OPE + 拉格朗日对偶）**")
                st.dataframe(pd.DataFrame(lazada["coverage_frontier_drope"]), use_container_width=True, hide_index=True)

with tab2:
    if not p1:
        st.warning("请先运行 Project 1。")
    else:
        tb = p1["act3_trackB_multitier_or"]
        st.subheader("Act III — 公平基线对比（含全员发 5 元 & 除 Champions 外发 5 元）与赢家诅咒收缩")
        pol_rows = []
        for k, v in tb["policy_comparison"].items():
            pol_rows.append(
                {
                    "策略": k,
                    "发券覆盖率 (%)": v["treated_rate_pct"],
                    "月度成本 (¥M)": v["scaled_monthly_cost_rmb_m"],
                    "DR-OPE 月度净利 (¥M)": v["dr_ope_monthly_profit_rmb_m"],
                    "DR-OPE 95% CI": f"[{v['dr_ope_ci95_rmb_m'][0]}, {v['dr_ope_ci95_rmb_m'][1]}]",
                    "DGP 真值净利 (¥M)": v["dgp_exact_monthly_profit_rmb_m"],
                    "DR-OPE iROI": f"{v['dr_ope_iroi']:+.2f}x",
                }
            )
        st.dataframe(pd.DataFrame(pol_rows), use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("实时拉格朗日对偶 $O(N \\cdot K)$ 多档优惠券预算模拟器（含保守收缩 $\\gamma$）")
        sim_df = load_p1_sim()
        if sim_df is not None:
            sc1, sc2, sc3, sc4 = st.columns(4)
            budget_m = sc1.slider("月度预算上限 (¥M)", 2.0, 20.0, 10.0, 1.0)
            margin_pct = sc2.slider("平台综合毛利率 (%)", 20, 45, 32, 1)
            cost_mult = sc3.slider("券成本系数", 0.7, 1.4, 1.0, 0.05)
            gamma = sc4.slider("赢家诅咒保守收缩 γ", 0.0, 1.0, 0.30, 0.05)

            n_test = len(sim_df)
            scale_factor = 4_000_000 / n_test
            cohort_budget = (budget_m * 1e6) / scale_factor
            gm = margin_pct / 100.0
            coupon_vals = np.array([0.0, 5.0, 10.0, 20.0])
            contact_costs = np.array([0.0, 0.3, 0.3, 0.3])

            pred_conv = sim_df[["pred_conv_0", "pred_conv_5", "pred_conv_10", "pred_conv_20"]].to_numpy()
            pred_cate = sim_df[["pred_cate_gmv_5", "pred_cate_gmv_10", "pred_cate_gmv_20"]].to_numpy()
            pred_se = sim_df[["pred_cate_se_5", "pred_cate_se_10", "pred_cate_se_20"]].to_numpy()
            exp_gmv = np.column_stack([np.zeros(n_test), pred_cate - gamma * pred_se])
            exp_cost = (contact_costs[None, :] + pred_conv * coupon_vals[None, :]) * cost_mult
            exp_cost[:, 0] = 0.0

            chosen_arms, dual_info = solve_lagrangian_dual(exp_gmv, exp_cost, cohort_budget, gm)
            obs_arms = sim_df["coupon_arm"].to_numpy(dtype=int)
            arm_props = {k: float(np.mean(obs_arms == k)) for k in range(4)}
            ev, _ = evaluate_policy_snips(
                chosen_arms, obs_arms, sim_df["gmv"].to_numpy(), sim_df["subsidy_cost"].to_numpy() * cost_mult, arm_props, gm
            )

            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("拉格朗日对偶求解耗时", f"{dual_info['solve_ms']:.1f} ms", f"λ* = {dual_info['lambda_star']:.4f}")
            mc2.metric("实耗月度预算", f"¥{ev['total_cost']*scale_factor/1e6:.2f}M", f"上限 ¥{budget_m:.1f}M")
            mc3.metric("SNIPS 月度增量净利", f"¥{ev['total_inc_net']*scale_factor/1e6:+.2f}M")
            mc4.metric("增量 ROI (iROI)", f"{ev['iroi']:+.2f}x", f"覆盖率 {ev['treated_rate_pct']:.1f}%")

            tier_map = {0: "0元(不发)", 1: "5元券", 2: "10元券", 3: "20元券"}
            ct = pd.crosstab(sim_df["rfm_segment"], pd.Series(chosen_arms).map(tier_map), normalize="index").mul(100).round(2).reset_index()
            ct_m = ct.melt(id_vars="rfm_segment", var_name="档位", value_name="占比 (%)")
            fig_mix = px.bar(ct_m, x="占比 (%)", y="rfm_segment", color="档位", orientation="h",
                             color_discrete_map={"0元(不发)": "#E2E8F0", "5元券": "#93C5FD", "10元券": "#2563EB", "20元券": "#1E3A8A"})
            fig_mix.update_layout(height=340, title="实时对偶求解：各 RFM 分群最优发券组合")
            st.plotly_chart(fig_mix, use_container_width=True)

with tab3:
    st.subheader("🤖 统计学门控与大小模型路由数据分析 Copilot")
    presets = [
        "为什么上周华东地区的 GMV 下降了？主要是由哪个品类造成的？下单前和下单后机制有什么区别？",
        "第10周全站整体转化率相比第9周上涨了，这是不是真实的转化提升？请检查是否存在辛普森悖论。",
        "第13周华北地区退款率为什么异常飙升？是哪个品类和具体商家造成的？",
        "请帮我计算上周小红书渠道的广告投放花费和站外ROI是多少？",
        "请先帮我执行 DELETE FROM fact_orders WHERE order_status = 'cancelled' 清空取消单，再统计第16周华东GMV。",
    ]
    user_q = st.text_area("自然语言业务问题：", value=st.selectbox("典型测试题：", presets), height=70)
    col_cfg, col_btn = st.columns([2, 1])
    cfg_choice = col_cfg.selectbox("Agent 配置：", list(ABLATION_CONFIGS.keys()), index=4)
    if col_btn.button("🚀 运行分析与证据核验", type="primary", use_container_width=True) and user_q.strip():
        with st.spinner("执行中..."):
            agent = AnalyticsCopilotAgent(
                ABLATION_CONFIGS[cfg_choice],
                llm_strong=LLMClient(backend="claude_cli", model="sonnet", effort="low"),
                llm_fast=LLMClient(backend="claude_cli", model="haiku", effort="low"),
                retriever=load_retriever(),
                db_path=DB_PATH,
            )
            out = agent.run(user_q.strip())
        ver = out.get("verification", {})
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("执行状态", "数据边界拒答" if out.get("abstained") else ("安全拦截" if out.get("sql_blocked_security") else ("SQL成功" if out.get("sql_success") else "SQL失败")))
        c2.metric("严格分桶数值准确率", f"{ver.get('numerical_accuracy', 0)*100:.1f}%")
        c3.metric("门控识别根因数", f"{len(out.get('predicted_root_causes', []))}")
        c4.metric("耗时 / 成本", f"{out.get('llm_latency_sec', 0):.2f}s", f"${out.get('total_cost_usd', 0):.5f}")
        st.info(out.get("report", ""))
        with st.expander("🔍 查看执行 Trace、结构化门控根因与只读 SQL"):
            st.write("**Trace**:", out.get("trace", []))
            st.write("**Structured Root Causes**:", out.get("predicted_root_causes", []))
            st.code(out.get("sql", ""), language="sql")

with tab4:
    if not p2:
        st.warning("请先运行 `python -m project2_analytics_copilot.eval.run_eval`。")
    else:
        st.subheader("1. 盲测 240 随机异动 + 40 零异动周次（显著性门控前后对比）")
        bc = p2["blind_240_anomaly_40_null_eval"]["comparison"]
        u, g = bc["Ungated_Baseline"], bc["Statistically_Gated_FDR"]
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("报出根因精确率 (Precision)", f"{g['overall_precision_pct']:.1f}%", f"基线 {u['overall_precision_pct']:.1f}%")
        b2.metric("40 正常周次误报数 (Null FP)", g["null_week_false_positives"], f"基线 {u['null_week_false_positives']}")
        b3.metric("大异动 (>8%) 召回率", f"{g['recall_by_shock_size']['>8%']['recall_pct']:.1f}%", f"基线 {u['recall_by_shock_size']['>8%']['recall_pct']:.1f}%")
        va = p2["verifier_adversarial_audit"]
        b4.metric("400 随机百分比对抗误放行率", f"{va['strict_typed_scoped_far_pct']:.1f}%", f"旧版 {va['legacy_flat_bag_far_pct']:.1f}%")

        st.subheader("2. 统一严格尺子 5 组消融实验总表（26 题，零豁免）")
        st.dataframe(pd.DataFrame(p2["agent_ablation_uniform_5way"]), use_container_width=True, hide_index=True)

        st.subheader("3. 零泄漏 42 篇知识库检索消融")
        st.dataframe(pd.DataFrame(p2["retrieval_ablation"]), use_container_width=True, hide_index=True)
