"""Landing page: one checked sentence, one guess, two projects."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from dashboard import ui
from project2_analytics_copilot.src.verifier import annotate, evidence_pool

TRUE_FIGURE, WRONG_FIGURE = "-49.39%", "-61.39%"


@st.cache_data(show_spinner=False)
def checked_sample() -> tuple[str, list]:
    """Two sentences of a real answer with one figure changed, checked live."""
    config, task = "E_routed_parallel_agent", "ATTR_01_EAST_CHINA_GMV"
    log = next(r for r in ui.agent_results()["task_logs_by_config"][config] if r["task_id"] == task)
    paragraphs = [p for p in log["report"].split("\n") if p.strip()]
    text = "\n\n".join(paragraphs[:2]).replace(TRUE_FIGURE, WRONG_FIGURE)
    return text, annotate(text, evidence_pool(log, ui.evidence()[config][task]))


def hero() -> None:
    left, right = st.columns([1.05, 1], gap="large", vertical_alignment="center")
    with left:
        st.html(
            '<p class="big">模型给出了答案，<br>但它对吗？</p>'
            '<p class="lead">两个数据科学项目，检验同一件事。一个查发券模型算出的效果是不是真的，'
            "一个查 AI 分析师写的结论有没有依据。</p>"
        )
        a, b = st.columns(2)
        if a.button("看 AI 分析师怎么回答", type="primary", width="stretch"):
            st.switch_page(st.session_state["pages"]["agent"])
        if b.button("自己出题考它", width="stretch"):
            st.switch_page(st.session_state["pages"]["lab"])
    with right:
        text, marks = checked_sample()
        ui.report(text, marks)
        st.html(
            f'<p class="legend">AI 写的归因报告，有下划线的数字都核对过。<span class="num-bad">{WRONG_FIGURE}</span> '
            f"是故意改错的，原文是 {TRUE_FIGURE}，核验器当场标了出来。</p>"
        )


def guess() -> None:
    bias = ui.lazada()["selection_bias_forensics"]
    logs, truth, (low, high) = bias["naive_train_lift_pp"], bias["true_rct_ate_pp"], bias["true_rct_ate_ci95_pp"]
    st.header("先猜一个数", anchor=False)
    st.html(
        f'<p class="lead">阿里旗下电商 Lazada 的发券日志里，拿到券的用户，转化率比没拿到的高 <b>{logs:.2f}</b> 个百分点。'
        "如果改成随机发券，真实的提升会是多少？</p>"
    )
    left, right = st.columns([1, 1.35], gap="large", vertical_alignment="center")
    with left:
        value = st.slider("你的猜测（个百分点）", 0.0, 6.0, 3.0, 0.1, key="guess")
        if st.button("看答案", type="primary", key="reveal"):
            st.session_state["revealed"] = True
        if st.session_state.get("revealed"):
            st.html(
                f'<p class="lead"><b>真实提升只有 {truth:.2f} 个百分点。</b>日志里的数是它的 {bias["bias_overstatement_factor"]:.1f} 倍，'
                "主要因为平台本来就把券发给了更可能下单的人。</p>"
                f'<p class="small">试验用户和日志用户不是同一批人。只看日志用户，估计放大了约 {logs / bias["aipw_effect_on_log_population_pp"]:.0f} 倍。</p>'
            )
    with right:
        shown = st.session_state.get("revealed", False)
        rows = [("日志里直接相减", logs, ui.ORANGE), ("你的猜测", value, ui.GREY)]
        if shown:
            rows.append(("随机试验（18.2 万人）", truth, ui.TEAL))
        fig = go.Figure()
        fig.add_bar(
            y=[r[0] for r in rows], x=[r[1] for r in rows], orientation="h", width=0.5, marker_color=[r[2] for r in rows],
            text=[f"{r[1]:.2f}" for r in rows[:2]] + [""] * shown, textposition="outside", cliponaxis=False,
            hovertemplate="%{y}：%{x:.2f} 个百分点<extra></extra>",
        )  # fmt: skip
        if shown:
            fig.add_scatter(x=[low, high], y=[rows[2][0]] * 2, mode="lines", line=dict(color=ui.INK, width=2), hoverinfo="skip")
            fig.add_annotation(x=high, y=rows[2][0], text=f"{truth:.2f}（{low:.2f} 到 {high:.2f}）", showarrow=False, xanchor="left", xshift=10)
        fig.update_yaxes(autorange="reversed", showgrid=False)
        fig.update_layout(showlegend=False)
        fig.update_xaxes(range=[0, 6.4], title="转化率提升（个百分点）" + ("，括号里是 95% 区间" if shown else ""))
        ui.chart(fig, 250, "guess_chart")


def projects() -> None:
    p1, p2 = ui.project1(), ui.agent_results()
    rule = p1["act1_hillstrom_forensic_audit"]["one_line_rule_vs_ml_visits_per_100"]
    runs = [r["dr_vs_random"] for r in ui.lazada()["seed_stability"]["runs"] if r["model"] == "Cross_Fitted_DR_Learner"]
    gate, checker = p2["blind_240_anomaly_40_null_eval"]["comparison"], p2["verifier_adversarial_audit"]["random_pct_accepted_pct"]
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("发券模型：该把券发给谁", anchor=False)
        ui.facts([
            (f"{min(runs):.1f}–{max(runs):.1f} 倍", "只给模型看好的 30% 用户发券，多成交的订单是随机发的这么多倍", "Lazada，5 次训练都是 p ≤ 0.002"),
            (f"{rule['rule_womens_only_to_womens_else_mens']['inc_visits_per_100']:.2f} 对 {rule['ml_multi_arm_xlearner']['inc_visits_per_100']:.2f}", "一行规则和机器学习打平：每百人多带来的访问", "6.4 万人的邮件实验，p = 0.44"),
        ])  # fmt: skip
        if st.button("看完整过程", key="to_coupons"):
            st.switch_page(st.session_state["pages"]["coupons"])
    with right:
        st.subheader("AI 分析师：说的话有没有依据", anchor=False)
        ui.facts([
            (f"{gate['Ungated_Baseline']['overall_precision_pct']:.0f}% → {gate['Statistically_Gated_FDR']['overall_precision_pct']:.0f}%", "加上显著性门控后，报出的原因里真正对的比例", "240 个随机注入的异常"),
            (f"{checker['flat_bag']['two_decimals']:.0f}% → {checker['current']['two_decimals']}%", "随便编一个百分比，能混过核验的概率", "每个场景编 400 个，再核对一遍"),
        ])  # fmt: skip
        if st.button("看评测结果", key="to_results"):
            st.switch_page(st.session_state["pages"]["results"])


def render() -> None:
    hero()
    st.space("medium")
    guess()
    st.space("medium")
    projects()
