"""Project 1 as four questions, each with one chart."""
from __future__ import annotations

import math

import plotly.graph_objects as go
import streamlit as st

from dashboard import ui

MODELS = {
    "Cross_Fitted_DR_Learner": "DR-Learner（纠偏）",
    "Naive_Propensity": "普通转化模型",
    "Overlap_Weighted_DR_Learner": "DR-Learner，重叠加权",
    "IPW_Weighted_T_Learner": "T-Learner，逆概率加权",
    "Biased_S_Learner": "S-Learner，不纠偏",
    "Cross_Fitted_X_Learner": "X-Learner",
    "Biased_T_Learner": "T-Learner，不纠偏",
}


def logs_mislead() -> None:
    bias = ui.lazada()["selection_bias_forensics"]
    logs, same_users, trial = bias["naive_train_lift_pp"], bias["aipw_effect_on_log_population_pp"], bias["true_rct_ate_pp"]
    low, high = bias["true_rct_ate_ci95_pp"]
    st.header("1. 日志里的效果能信吗？", anchor=False)
    left, right = st.columns([1, 1.35], gap="large", vertical_alignment="center")
    with left:
        st.html(
            f'<p class="lead">不能直接信。日志里领券用户的转化率高出 {logs:.2f} 个百分点，随机试验测出来只有 {trial:.2f}。</p>'
            f'<p class="small">一部分差距是因为试验用户和日志用户不是同一批人。对同一批日志用户做纠偏，估计是 {same_users:.2f}，'
            f"日志仍然放大了约 {logs / same_users:.0f} 倍。这个估计假设 83 个特征已经包含了平台选人的依据。</p>"
        )
    with right:
        rows = [("日志：直接相减", logs, ui.ORANGE), ("日志：同一批人，纠偏后", same_users, ui.GREY), ("随机试验", trial, ui.TEAL)]
        fig = go.Figure(go.Bar(
            y=[r[0] for r in rows], x=[r[1] for r in rows], orientation="h", width=0.5, marker_color=[r[2] for r in rows],
            text=[f"{logs:.2f}", f"{same_users:.2f}", f"{trial:.2f}（{low:.2f} 到 {high:.2f}）"], textposition="outside", cliponaxis=False,
            hovertemplate="%{y}：%{x:.2f} 个百分点<extra></extra>",
        ))  # fmt: skip
        fig.update_yaxes(autorange="reversed", showgrid=False)
        fig.update_xaxes(range=[0, 5.4], title="转化率提升（个百分点），括号里是 95% 区间")
        ui.chart(fig, 240, "logs_mislead")


def who_first() -> None:
    runs = ui.lazada()["seed_stability"]
    avg = runs["predictions_averaged_over_seeds"]
    st.header("2. 只有日志，能学会该发给谁吗？", anchor=False)
    left, right = st.columns([1, 1.35], gap="large", vertical_alignment="center")
    with left:
        st.html(
            f'<p class="lead">能。七种模型都只用日志训练，再到随机试验上打分。纠偏的 DR-Learner 在 {len(runs["seeds"])} 次训练里 {runs["dr_learner_first_in"]} 次第一。</p>'
            f'<p class="small">但它和普通转化模型的差距不显著（p = {avg["qini_dr_minus_plain"]["p_value_two_sided"]:.2f}），'
            f'只明显好过不纠偏的 T-Learner（p = {avg["qini_dr_minus_biased_t"]["p_value_two_sided"]:.2f}）。所以不能承诺它会赢过现有模型。</p>'
        )
    with right:
        order = sorted(MODELS, key=lambda m: runs["by_model"][m]["qini_mean"])
        fig = go.Figure()
        for m in order:
            r, color = runs["by_model"][m], ui.TEAL if m == "Cross_Fitted_DR_Learner" else ui.GREY
            fig.add_scatter(x=[r["qini_min"], r["qini_max"]], y=[MODELS[m]] * 2, mode="lines", line=dict(color=color, width=4), opacity=0.45, hoverinfo="skip")
            fig.add_scatter(
                x=[r["qini_mean"]], y=[MODELS[m]], mode="markers+text", marker=dict(color=color, size=12), text=[f"{r['qini_mean']:.0f}"], textposition="top center",
                hovertemplate=f"{MODELS[m]}<br>5 次平均 {r['qini_mean']:.0f}，最低 {r['qini_min']:.0f}，最高 {r['qini_max']:.0f}<extra></extra>",
            )  # fmt: skip
        fig.update_layout(showlegend=False)
        fig.update_yaxes(range=[-0.6, 6.8], showgrid=False)
        fig.update_xaxes(range=[0, 90], title="Qini 得分")
        ui.chart(fig, 360, "who_first")
        st.html('<p class="small">Qini 衡量排序准不准：越高越好，0 等于随机发。圆点是 5 次训练的平均，线段是范围。</p>')


def how_many() -> None:
    rows = ui.lazada()["coverage_frontier_drope"]
    st.header("3. 券只够发一部分人，发给谁？", anchor=False)
    left, right = st.columns([1, 1.35], gap="large", vertical_alignment="center")
    with left:
        share = st.select_slider("发给多少人", [r["coverage_cap_pct"] for r in rows], value=30, format_func=lambda x: f"{x}%")
        r = next(x for x in rows if x["coverage_cap_pct"] == share)
        model, chance, plain = (r[k] * 100 for k in ("best_debiased_drope_per_100", "random_drope_per_100", "naive_drope_per_100"))
        if share < 100:
            text = f"发给模型最看好的 {share}%，每 1 万人多成交 <b>{model:.0f}</b> 单。随机发同样多的券，多 {chance:.0f} 单。"
        else:
            text = f"预算够发给所有人时，模型仍然只发给 {r['dual_actual_treated_pct']:.0f}% 的人，每 1 万人多成交 <b>{model:.0f}</b> 单；真的全发，多 {chance:.0f} 单。"
        st.html(f'<p class="lead">{text}</p>')
        st.html(f'<p class="small">普通转化模型：{plain:.0f} 单，和它的差距不显著（校正后 p = {r["p_vs_naive_holm"]:.2f}）。</p>')
    with right:
        x = [r["coverage_cap_pct"] for r in rows]
        fig = go.Figure()
        for name, key, color, dash in (("DR-Learner", "best_debiased_drope_per_100", ui.TEAL, None), ("普通转化模型", "naive_drope_per_100", ui.INK, "dot"), ("随机发", "random_drope_per_100", ui.GREY, None)):
            y = [r[key] * 100 for r in rows]
            fig.add_scatter(x=x, y=y, name=name, mode="lines+markers", line=dict(color=color, width=2.5, dash=dash), marker=dict(size=7), hovertemplate=f"{name}：每 1 万人多 %{{y:.0f}} 单<extra></extra>")
            fig.add_scatter(x=[share], y=[y[x.index(share)]], mode="markers", marker=dict(size=15, color=color, line=dict(color="#FFFFFF", width=2)), showlegend=False, hoverinfo="skip")
        fig.add_vline(x=share, line=dict(color=ui.LINE, width=1.5))
        fig.update_layout(hovermode="x unified")
        fig.update_xaxes(title="发券人数占比", ticksuffix="%", tickvals=x)
        fig.update_yaxes(title="每 1 万人多成交（单）", rangemode="tozero")
        ui.chart(fig, 340, "how_many", top=36)


def people(n: float) -> str:
    return f"{n / 1e4:,.1f} 万" if n >= 1e4 else f"{n:,.0f}"


def enough_users() -> None:
    st.header("4. 要多少人，才能看出差别？", anchor=False)
    st.html('<p class="lead">很多“模型更好”的结论，其实是样本太小看不出来。下面两个计算器用的是真实实验的方差。</p>')
    a, b = st.tabs(["比较两个发券策略", "留多少人做永久对照"])
    with a:
        audit = ui.project1()["act1_hillstrom_forensic_audit"]["cross_fitted_6seed_spend_audit"]
        need = lambda d: audit["required_n_80pct_power_for_0029_diff"] * (0.029 / d) ** 2  # noqa: E731
        left, right = st.columns([1, 1.35], gap="large", vertical_alignment="center")
        with left:
            diff = st.slider("想验证的差异（每人每次活动，美元）", 0.01, 0.30, 0.03, 0.01, format="$%.2f", key="mde")
            n, have = need(diff), 64_000
            st.html(
                f'<p class="lead">需要 <b>{people(n)}</b> 人。Hillstrom 邮件实验只有 6.4 万人，'
                + (f"差了 {n / have:.0f} 倍，这时说谁赢都没有依据。" if n > have * 1.5 else "够了。" if n <= have else "还差一点。")
                + "</p>"
                f'<p class="small">6 次交叉拟合里，uplift 策略平均每人比按购买概率排序少赚 {abs(audit["mean_dr_minus_naive_per_user"]):.3f} 美元，没有一次显著。把握度 80%，显著性水平 5%。</p>'
            )
        with right:
            xs = [i / 100 for i in range(1, 31)]
            fig = go.Figure(go.Scatter(x=xs, y=[need(x) for x in xs], mode="lines", line=dict(color=ui.TEAL, width=2.5), hovertemplate="差异 $%{x:.2f}：需要 %{y:,.0f} 人<extra></extra>", showlegend=False))
            fig.add_scatter(x=[diff], y=[n], mode="markers", marker=dict(size=14, color=ui.TEAL, line=dict(color="#FFFFFF", width=2)), showlegend=False, hoverinfo="skip")
            fig.add_hline(y=have, line=dict(color=ui.ORANGE, width=1.5, dash="dash"), layer="below")
            fig.add_annotation(x=0.30, y=math.log10(have), text="现有实验 6.4 万人", showarrow=False, xanchor="right", yanchor="bottom", font=dict(color=ui.ORANGE, size=13))
            fig.update_yaxes(type="log", title="需要的人数", tickvals=[1e4, 1e5, 1e6, 1e7], ticktext=["1 万", "10 万", "100 万", "1000 万"])
            fig.update_xaxes(title="两个策略的真实差异", tickprefix="$", tickformat=".2f")
            ui.chart(fig, 300, "mde_chart")
    with b:
        res = ui.holdout()
        effect, var = res["trial_effect_pp"], res["variance_term"]
        half = lambda n: 1.96 * math.sqrt(2 * var / n) * 100  # noqa: E731
        enough = 2 * var * ((1.96 + 0.8416) / (effect / 100)) ** 2
        left, right = st.columns([1, 1.35], gap="large", vertical_alignment="center")
        with left:
            n = st.select_slider("每次留多少人随机发券", [2_000, 5_000, 9_000, 20_000, 40_000, 80_000, 150_000, 300_000], value=9_000, format_func=people, key="holdout_n")
            wide = half(n)
            st.html(
                f'<p class="lead">估计会有 ±{wide:.2f} 个百分点的误差，而效应本身只有 {effect:.2f}。'
                + ("连效果是正是负都分不清。" if wide > effect else "能看出发券有效果。" if n < enough else "能稳定看出发券有效果。")
                + "</p>"
                f'<p class="small">要有 80% 的把握看出这个效果，大约需要 {people(enough)}人。</p>'
            )
        with right:
            xs = [round(1000 * 1.15**i) for i in range(42)]
            fig = go.Figure()
            fig.add_scatter(x=xs, y=[effect + half(x) for x in xs], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
            fig.add_scatter(x=xs, y=[effect - half(x) for x in xs], mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(0,121,107,0.15)", name="95% 区间", hoverinfo="skip")
            fig.add_hline(y=effect, line=dict(color=ui.TEAL, width=2), annotation_text=f"真实效果 {effect:.2f}", annotation_position="top right", annotation_font_color=ui.TEAL)
            fig.add_hline(y=0, line=dict(color=ui.INK, width=1))
            fig.add_scatter(x=[n, n], y=[effect - wide, effect + wide], mode="lines+markers", line=dict(color=ui.ORANGE if wide > effect else ui.TEAL, width=3), marker=dict(size=9), showlegend=False, hovertemplate="%{y:.2f} 个百分点<extra></extra>")
            fig.update_xaxes(type="log", title="随机对照的人数", tickvals=[1e3, 1e4, 1e5, 3e5], ticktext=["1000", "1 万", "10 万", "30 万"], range=[3, 5.55])
            fig.update_yaxes(title="估计的效果（个百分点）", range=[-1.5, 2.2])
            ui.chart(fig, 300, "holdout_chart")
        sizes = {r["holdout_share_pct"]: r for r in res["by_size"]}
        five, ten = sizes[5.0]["tenths_error_pp"], sizes[10.0]["tenths_error_pp"]
        with st.expander("用小规模随机对照去修正模型，行不行？"):
            st.markdown(
                f"我们从 Lazada 的随机试验里反复抽 9,083 人（5%）来修正日志训练的模型，抽了 {res['draws_per_size']} 次。"
                f"分组误差从 {five['raw']['mean']:.2f} 降到 {five['scaled']['mean']:.2f} 个百分点，看起来很好；"
                f"可是不用模型，给所有人填同一个平均效果，误差也只有 {five['one_number']['mean']:.2f}。"
                f"抽到 10% 时，修正后的模型才开始有优势（{ten['scaled']['mean']:.2f} 对 {ten['one_number']['mean']:.2f}）。"
            )


def criteo_note() -> None:
    cr = ui.project1().get("act2_criteo_13_98m_scale")
    if not cr:
        return
    pq = cr["paired_bootstrap_qini_best_vs_naive"]
    with st.expander("数据再多一些，uplift 模型会赢吗？（Criteo，1,398 万行）"):
        st.markdown(
            f"没有。用 100 万行训练、50 万行检验，最好的 uplift 模型 Qini 是 {pq['qini_a']:,.0f}，普通访问模型是 {pq['qini_b']:,.0f}，"
            f"差距不显著（p = {pq['p_value_two_sided']:.2f}）。在这份数据里，本来就会来的人和会被广告打动的人，基本是同一批。"
        )


def render() -> None:
    st.title("发券有没有用", anchor=False)
    st.html('<p class="lead">uplift 模型预测“谁会因为一张券而下单”，而不是“谁本来就会下单”。这里用三份公开的真实数据，看它什么时候值得用。</p>')
    for section in (logs_mislead, who_first, how_many, enough_users, criteo_note):
        st.space("small")
        section()
