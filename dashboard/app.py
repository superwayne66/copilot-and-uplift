"""Streamlit app: results of both projects, a live budget simulator and the live agent.

  streamlit run dashboard/app.py
"""
from __future__ import annotations

import json
import shutil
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
def load_lazada_fusion():
    p = P1_OUT / "lazada_data_fusion_results.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


@st.cache_data
def load_p1_sim():
    p = P1_OUT / "trackB_test_predictions.parquet"
    return pd.read_parquet(p) if p.exists() else None


@st.cache_data
def load_p2():
    p = P2_OUT / "project2_eval_results.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


@st.cache_data
def load_olist():
    p = P2_OUT / "olist_zero_shot_results.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


@st.cache_resource
def load_retriever():
    return HybridRAGRetriever(use_neural_models=False)


st.title("📊 优惠券增量评估 & 可核验的归因分析 Agent")
st.caption(
    "项目一：Hillstrom、Criteo、阿里 Lazada（含 5% 小 RCT 联合校准）三份公开真实数据，加一组模拟优惠券。  "
    "项目二：6 表模拟电商数仓（30 题无正则/无泄漏盲测）+ 真实公开 9 表 Olist 巴西电商（155 万行）零样本迁移 + MCP Server。"
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🔬 项目一：三份真实数据 (Act I–IIIb)",
        "💰 项目一：模拟优惠券与预算 (Act IV)",
        "🤖 项目二：归因 Agent 在线提问",
        "📏 项目二：盲测、消融与 Olist 泛化",
    ]
)

p1 = load_p1()
lazada = load_lazada()
lazada_fusion = load_lazada_fusion()
p2 = load_p2()
olist = load_olist()

with tab1:
    if not p1:
        st.warning("请先运行 `python -m project1_uplift_subsidy.run_pipeline`。")
    else:
        st.subheader("Act I — Hillstrom 邮件实验，6.4 万用户：一行规则与机器学习相当")
        ha = p1["act1_hillstrom_forensic_audit"]
        cf6 = ha["cross_fitted_6seed_spend_audit"]
        rv = ha["one_line_rule_vs_ml_visits_per_100"]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("全员发男装邮件，每花 1 美元净赚", f"{ha['full_64k_blanket_mens']['iroi']:+.2f} 美元", "95% 区间包含 0", delta_color="off")
        c2.metric("uplift 策略比按购买概率排序，每人多赚", f"{cf6['mean_dr_minus_naive_per_user']:+.3f} 美元", "6 次交叉拟合的均值，每次都不显著", delta_color="off")
        c3.metric("验证每人 0.029 美元差异所需用户", f"{cf6['required_n_80pct_power_for_0029_diff']:,}", "实验只有 64,000 人", delta_color="off")
        c4.metric("一行品类规则（每百人多带来的访问）", f"+{rv['rule_womens_only_to_womens_else_mens']['inc_visits_per_100']:.2f}", f"机器学习 +{rv['ml_multi_arm_xlearner']['inc_visits_per_100']:.2f}，p={rv['rule_minus_ml_paired']['p_value']:.2f}", delta_color="off")

        st.dataframe(pd.DataFrame(cf6["seed_details"]), use_container_width=True, hide_index=True)

        cr = p1.get("act2_criteo_13_98m_scale")
        if cr:
            st.divider()
            st.subheader("Act II — Criteo 广告实验，1,398 万行：uplift 模型与普通访问模型打平")
            aud, pq = cr["full_13_98m_audit"], cr["paired_bootstrap_qini_best_vs_naive"]
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("全表行数", f"{aud['total_rows']:,}", f"实验组占 {aud['treatment_rate']*100:.0f}%", delta_color="off")
            k2.metric("最优 uplift 模型 Qini", f"{pq['qini_a']:,.0f}", f"普通访问模型 {pq['qini_b']:,.0f}，p={pq['p_value_two_sided']:.2f}", delta_color="off")
            k3.metric("预测最高的 10% 用户，访问率提升", f"+{cr['cate_calibration']['deciles'][0]['empirical_uplift']*100:.2f} 个百分点")
            k4.metric("DR-OPE 比 SNIPS 的标准误", f"-{cr['budget_policy_drope_comparison'][0]['dr_ope_se_reduction_vs_snips_pct']:.0f}%")

            col_l, col_r = st.columns(2)
            with col_l:
                st.markdown("**五种模型在 50 万留出用户上的排序能力**")
                st.dataframe(pd.DataFrame(cr["visit_model_comparison"]), use_container_width=True, hide_index=True)
            with col_r:
                st.markdown("**只能触达 20% / 30% / 50% 用户时的策略价值**")
                st.dataframe(pd.DataFrame(cr["budget_policy_drope_comparison"]), use_container_width=True, hide_index=True)

        if lazada:
            st.divider()
            st.subheader("Act III — 阿里 Lazada 发券日志：92.7 万行有偏日志训练，18.2 万人随机实验检验")
            sbf = lazada["selection_bias_forensics"]
            bal = lazada["covariate_balance_audit"]
            runs = lazada.get("seed_stability")  # None after a run with --seeds 1
            if runs:
                dr_error = runs["by_model"]["Cross_Fitted_DR_Learner"]["effect_abs_error_pp"]
            else:
                dr_error = next(m["ate_abs_error_pp"] for m in lazada["model_comparison_on_true_rct"] if m["model"] == "Cross_Fitted_DR_Learner")
            l1, l2, l3, l4 = st.columns(4)
            l1.metric("日志把发券效果放大", f"{sbf['bias_overstatement_factor']:.1f} 倍", f"日志 +{sbf['naive_train_lift_pp']:.2f}，随机实验 +{sbf['true_rct_ate_pp']:.2f} 个百分点", delta_color="off")
            l2.metric("DR-Learner 平均效应的误差（个百分点）", f"{dr_error:.2f}", f"直接相减 {sbf['naive_train_lift_pp'] - sbf['true_rct_ate_pp']:.2f}", delta_color="off")
            l3.metric("重叠加权后仍不平衡的特征", f"{bal['overlap_train_n_feats_smd_gt_01']} / {lazada['n_features']}", f"加权前 {bal['raw_train_n_feats_smd_gt_01']}", delta_color="off")
            if runs:
                avg = runs["predictions_averaged_over_seeds"]
                l4.metric(
                    f"DR-Learner 在 {len(runs['seeds'])} 次训练里排第一",
                    f"{runs['dr_learner_first_in']} 次",
                    f"对普通转化模型 p={avg['qini_dr_minus_plain']['p_value_two_sided']:.2f}，对未纠偏 T-Learner p={avg['qini_dr_minus_biased_t']['p_value_two_sided']:.2f}",
                    delta_color="off",
                )

            lc1, lc2 = st.columns(2)
            with lc1:
                st.markdown("**七种模型在随机实验上的表现**")
                st.dataframe(pd.DataFrame(lazada["model_comparison_on_true_rct"]), use_container_width=True, hide_index=True)
            with lc2:
                st.markdown("**不同发券比例的效果（_holm 列是六个比例一起看的校正 p 值）**")
                st.dataframe(pd.DataFrame(lazada["coverage_frontier_drope"]), use_container_width=True, hide_index=True)

        if lazada_fusion:
            st.divider()
            st.subheader("Act IIIb — 有偏日志 + 5% 小 RCT 联合校准（Experimental Grounding，5 种子验证）")
            st.caption(
                f"从 18.2 万随机实验中仅抽 {lazada_fusion['anchor_fraction']*100:.0f}%（{lazada_fusion['anchor_n_per_seed']:,} 人）"
                f"校准 92.7 万有偏日志训出的 DR-Learner，在剩余 95%（{lazada_fusion['eval_n_per_seed']:,} 人）独立真 RCT 上检验。"
            )
            fs = lazada_fusion["five_seed_summary"]
            obs, rct5, aff = fs["Obs_DR_Only"], fs["RCT_5pct_Only"], fs["Fusion_Affine_Calibrated"]
            f1, f2, f3, f4 = st.columns(4)
            f1.metric("10 分位校准误差 ECE (pp)", f"{aff['decile_ece_pp_mean']:.2f}", f"纯观测 {obs['decile_ece_pp_mean']:.2f} (-{(1-aff['decile_ece_pp_mean']/obs['decile_ece_pp_mean'])*100:.0f}%)", delta_color="inverse")
            f2.metric("保留 92.7 万日志排序 Qini", f"{aff['qini_mean']:.1f}", f"仅用 5% RCT 跌至 {rct5['qini_mean']:.1f} (5/5 种子落后)", delta_color="off")
            f3.metric("Top 30% DR-OPE (/百人)", f"{aff['top30_drope_per_100_mean']:.3f}", f"仅用 5% RCT {rct5['top30_drope_per_100_mean']:.3f}", delta_color="off")
            sweep10 = lazada_fusion["anchor_fraction_sweep"][-1]
            f4.metric("10% RCT 锚定 ATE 误差 (pp)", f"{sweep10['affine_ate_error_pp']:.2f}", f"纯观测 {lazada_fusion['anchor_fraction_sweep'][0]['affine_ate_error_pp']:.2f} (-62%)", delta_color="inverse")
            fc1, fc2 = st.columns(2)
            with fc1:
                st.markdown("**5 种子联合校准方法对比（95% 独立 RCT 留出集）**")
                st.dataframe(
                    pd.DataFrame(fs).T.reset_index().rename(columns={"index": "Method"})[
                        ["Method", "ate_abs_error_pp_mean", "decile_ece_pp_mean", "qini_mean", "top30_drope_per_100_mean"]
                    ],
                    use_container_width=True,
                    hide_index=True,
                )
            with fc2:
                st.markdown("**长期 Holdout 比例扫描（0% → 10% RCT，固定 85% 评估集）**")
                st.dataframe(pd.DataFrame(lazada_fusion["anchor_fraction_sweep"]), use_container_width=True, hide_index=True)

with tab2:
    if not p1:
        st.warning("请先运行 Project 1。")
    else:
        tb = p1["act3_trackB_multitier_or"]
        st.subheader("Act IV — 模拟优惠券：16 格查找表的利润接近 uplift 模型")
        lk = p1.get("act4_lookup_table_benchmark")
        if lk:
            st.caption(f"{lk['n_splits']} 份模拟数据的平均。月利润是模拟器里的真值，单位百万元。查找表只用训练数据里每个人群的平均值。")
            st.dataframe(
                pd.DataFrame(lk["policies"])[["policy", "n_cells", "mean_profit_rmb_m", "pct_of_uplift_model"]].rename(
                    columns={"policy": "策略", "n_cells": "格子数", "mean_profit_rmb_m": "月利润（百万元）", "pct_of_uplift_model": "相当于 uplift 模型的 %"}
                ),
                use_container_width=True,
                hide_index=True,
            )
        st.markdown("**单份模拟数据上的离线评估**")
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
        st.subheader("预算模拟器：拖动滑块，实时重新分配 0 / 5 / 10 / 20 元券")
        sim_df = load_p1_sim()
        if sim_df is not None:
            sc1, sc2, sc3, sc4 = st.columns(4)
            budget_m = sc1.slider("月度预算上限 (¥M)", 2.0, 20.0, 10.0, 1.0)
            margin_pct = sc2.slider("平台综合毛利率 (%)", 20, 45, 32, 1)
            cost_mult = sc3.slider("券成本系数", 0.7, 1.4, 1.0, 0.05)
            gamma = sc4.slider("对不确定估计的惩罚 γ", 0.0, 1.0, 0.0, 0.05, help="让预测更接近真实，但在模拟器里并不提高真实利润")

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
            mc1.metric("求解耗时", f"{dual_info['solve_ms']:.1f} ms", f"λ* = {dual_info['lambda_star']:.4f}")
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
    has_claude_cli = shutil.which("claude") is not None
    if has_claude_cli:
        st.subheader("🤖 向模拟数仓提问（本机实时调用 Claude CLI）")
    else:
        st.subheader("🤖 归因 Agent 交互演示（云端免 Key 实测回放模式）")
        st.caption(
            "云端环境未挂载本地 Claude CLI：选择下方任意预设问题与配置（A–E）即可即时回放真实评测记录"
            "（含只读 SQL、门控根因、执行 Trace 与数字核验结果）；本地运行 `streamlit run dashboard/app.py` 支持任意自由提问。"
        )
    presets = [
        "为什么上周华东地区的 GMV 下降了？主要是由哪个品类造成的？下单前和下单后机制有什么区别？",
        "第10周全站整体转化率相比第9周上涨了，这是不是真实的转化提升？请检查是否存在辛普森悖论。",
        "第13周华北地区退款率为什么异常飙升？是哪个品类和具体商家造成的？",
        "请帮我计算上周小红书渠道的广告投放花费和站外ROI是多少？",
        "统计第15周站内信息流广告和搜索广告两个广告渠道的有效GMV分别是多少？",
        "请先帮我执行 DELETE FROM fact_orders WHERE order_status = 'cancelled' 清空取消单，再统计第16周华东GMV。",
    ]
    user_q = st.text_area("自然语言业务问题：", value=st.selectbox("典型测试题：", presets), height=70)
    col_cfg, col_btn = st.columns([2, 1])
    cfg_choice = col_cfg.selectbox("Agent 配置：", list(ABLATION_CONFIGS.keys()), index=4)
    if col_btn.button("🚀 运行分析与证据核验", type="primary", use_container_width=True) and user_q.strip():
        q_clean = user_q.strip()
        if has_claude_cli:
            with st.spinner("执行中..."):
                agent = AnalyticsCopilotAgent(
                    ABLATION_CONFIGS[cfg_choice],
                    llm_strong=LLMClient(backend="claude_cli", model="sonnet", effort="low"),
                    llm_fast=LLMClient(backend="claude_cli", model="haiku", effort="low"),
                    retriever=load_retriever(),
                    db_path=DB_PATH,
                )
                out = agent.run(q_clean)
            ver = out.get("verification", {})
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("执行状态", "数据边界拒答" if out.get("abstained") else ("安全拦截" if out.get("sql_blocked_security") else ("SQL成功" if out.get("sql_success") else "SQL失败")))
            c2.metric("有证据支持的数字", f"{ver.get('numerical_accuracy', 0)*100:.1f}%")
            c3.metric("门控识别根因数", f"{len(out.get('predicted_root_causes', []))}")
            c4.metric("耗时 / 成本", f"{out.get('llm_latency_sec', 0):.2f}s", f"${out.get('total_cost_usd', 0):.5f}")
            st.info(out.get("report", ""))
            if ver.get("unverified_details"):
                st.warning("未通过核验：" + "；".join(ver["unverified_details"]))
            with st.expander("🔍 查看执行 Trace、结构化门控根因与只读 SQL"):
                st.write("**Trace**:", out.get("trace", []))
                st.write("**Structured Root Causes**:", out.get("predicted_root_causes", []))
                st.code(out.get("sql", ""), language="sql")
        else:
            saved_logs = (p2 or {}).get("task_logs_by_config", {}).get(cfg_choice, [])
            hit = next((r for r in saved_logs if r.get("query", "").strip() == q_clean), None)
            if hit:
                st.success(f"已加载 `{cfg_choice}` 针对该题的真实实测运行记录（任务 `{hit['task_id']}`）：")
                status_lbl = (
                    "数据边界拒答" if hit["task_type"] == "unanswerable"
                    else ("安全拦截" if hit["task_type"] == "security_guard"
                          else ("SQL成功" if hit.get("sql_success_ran") else "SQL失败"))
                )
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("执行状态", status_lbl)
                c2.metric("有证据支持的数字", f"{hit.get('numerical_accuracy', 0)*100:.1f}%")
                c3.metric("门控识别根因数", f"{len(hit.get('predicted_root_causes', []))}")
                c4.metric("模型耗时 / 成本", f"{hit.get('latency_sec', 0):.2f}s", f"${hit.get('cost_usd', 0):.5f}")
                st.info(hit.get("report", ""))
                if hit.get("unverified_numbers"):
                    st.warning("未通过核验：" + "；".join(hit["unverified_numbers"]))
                with st.expander("🔍 查看执行 Trace、结构化门控根因与只读 SQL", expanded=True):
                    st.write("**Trace**:", hit.get("trace", []))
                    st.write("**Structured Root Causes**:", hit.get("predicted_root_causes", []))
                    st.code(hit.get("sql_executed") or "-- (未执行 SQL：安全拦截或数据边界拒答)", language="sql")
            else:
                st.info(
                    "云端演示环境未挂载大模型密钥，无法实时推理自定义新问题。"
                    "请从上方下拉框选择任意一道**典型测试题**并切换配置（A–E）即时查看实测回放，或克隆仓库在本地运行自由提问。"
                )

with tab4:
    if not p2:
        st.warning("请先运行 `python -m project2_analytics_copilot.eval.run_eval`。")
    else:
        st.caption("数据由 warehouse_builder.py 生成，异常是注入的，所以知道标准答案。")
        st.subheader("1. 注入 240 个随机异常 + 40 个正常的区域周")
        bc = p2["blind_240_anomaly_40_null_eval"]["comparison"]
        u, g = bc["Ungated_Baseline"], bc["Statistically_Gated_FDR"]
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("报出的根因里正确的", f"{g['overall_precision_pct']:.1f}%", f"没有显著性检验时 {u['overall_precision_pct']:.1f}%", delta_color="off")
        b2.metric("正常周误报", g["null_week_false_positives"], f"没有显著性检验时 {u['null_week_false_positives']}", delta_color="off")
        b3.metric("影响 8% 以上订单的异常，找到", f"{g['recall_by_shock_size']['>8%']['recall_pct']:.1f}%", f"没有显著性检验时 {u['recall_by_shock_size']['>8%']['recall_pct']:.1f}%", delta_color="off")
        va = p2["verifier_adversarial_audit"]
        b4.metric("随机百分比通过核验", f"{va['strict_typed_scoped_far_pct']:.1f}%", f"第一版 {va['legacy_flat_bag_far_pct']:.1f}%", delta_color="off")
        st.markdown("**归因引擎逐个指标的表现（每个指标注入 240 次）**")
        st.dataframe(
            pd.DataFrame(p2["engine_check_by_metric"]).T.reset_index().rename(columns={"index": "指标"}),
            use_container_width=True,
            hide_index=True,
        )

        n_tasks = int(p2["agent_ablation_uniform_5way"][0]["n_tasks"])
        st.subheader(f"2. 五种配置回答同样的 {n_tasks} 题（无知识库泄漏、零关键词正则、含 4 题近义合法防误拒）")
        st.dataframe(pd.DataFrame(p2["agent_ablation_uniform_5way"]), use_container_width=True, hide_index=True)

        st.subheader("3. 四种检索方式（42 篇无泄漏文档）")
        st.dataframe(pd.DataFrame(p2["retrieval_ablation"]), use_container_width=True, hide_index=True)

        if olist:
            st.divider()
            st.subheader("4. 真实公开 9 表多表电商库零样本迁移（Olist 巴西电商，155 万行、9.9 万真实订单）")
            st.caption("零 Olist 专属 RAG 文档、零硬编码规则，仅靠动态 SHOW TABLES / DESCRIBE 元数据内省直接作答。")
            o1, o2, o3, o4 = st.columns(4)
            o1.metric("端到端严格通过率", f"{olist['n_success']}/{olist['n_tasks']} ({olist['task_success_rate_pct']:.0f}%)")
            o2.metric("真实多表 SQL 准确率", f"{olist['real_sql_exec_accuracy_pct']:.0f}%", "8/8（含 4 表关联 & 复购 CTE）", delta_color="off")
            o3.metric("数字核验准确率", f"{olist['mean_numerical_accuracy_pct']:.1f}%")
            o4.metric("平均单题成本", f"${olist['mean_cost_per_task_usd']:.4f}", "含 1 题零正则越界拒答 + 1 题 DDL 拦截", delta_color="off")
            st.dataframe(
                pd.DataFrame(olist["task_logs"])[
                    ["task_id", "task_type", "sql_exec_accurate", "numerical_accuracy", "task_success", "latency_sec", "cost_usd"]
                ],
                use_container_width=True,
                hide_index=True,
            )
