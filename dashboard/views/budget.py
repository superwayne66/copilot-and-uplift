"""Budget simulator: re-solves the coupon assignment for 12,800 simulated users on every change."""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from dashboard import ui
from project1_uplift_subsidy.src.optimizer import solve_lagrangian_dual

MONTHLY_USERS = 4_000_000
COUPONS = (0, 5, 10, 20)
FACE, CONTACT = np.array(COUPONS, dtype=float), np.array([0.0, 0.3, 0.3, 0.3])
SEGMENTS = {
    "Champions": "核心高价值", "Loyal_High_Value": "忠诚高消费", "At_Risk_High_Value": "有流失风险的高消费",
    "Recent_Newbies": "近期新客", "Active_Low_Spend": "活跃低消费", "Hibernating_Low_Value": "沉睡低消费",
}  # fmt: skip
POLICIES = {"true": "理论最优", "pred": "uplift 模型", "table": "16 格查找表", "all5": "全员 5 元券"}
COLORS = {"true": ui.GREY, "pred": ui.TEAL, "table": ui.OCHRE, "all5": ui.INK}


@st.cache_data(show_spinner=False)
def matrices() -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Extra GMV and redemption rate per user and coupon: the model's, the lookup table's and the simulator's true ones."""
    users = ui.coupon_users()
    return {
        kind: (
            np.column_stack([np.zeros(len(users)), users[[f"{kind}_cate_gmv_{v}" for v in COUPONS[1:]]].to_numpy()]),
            users[[f"{kind}_conv_{v}" for v in COUPONS]].to_numpy(),
        )
        for kind in ("true", "pred", "table")
    }


@st.cache_data(show_spinner=False, max_entries=400)
def solve(kind: str, budget_m: float, margin: float, cost_factor: float) -> Dict[str, object]:
    """True monthly profit and cost (RMB million) of a policy, and the coupon chosen for each user."""
    data = matrices()
    true_gmv, true_redeem = data["true"]
    true_cost = (CONTACT + true_redeem * FACE) * cost_factor
    true_cost[:, 0] = 0.0
    n, scale = len(true_gmv), MONTHLY_USERS / len(true_gmv) / 1e6
    info: Dict[str, float] = {}
    if kind == "all5":
        arms = np.ones(n, dtype=int)
        covered = min(1.0, budget_m / (true_cost[:, 1].sum() * scale))  # a budget that is too small reaches only part of the users
    else:
        gmv, redeem = data[kind]
        cost = (CONTACT + redeem * FACE) * cost_factor
        cost[:, 0] = 0.0
        arms, info = solve_lagrangian_dual(gmv, cost, budget_m / scale, margin)
        covered = 1.0
    rows = np.arange(n)
    return {
        "profit": float((margin * true_gmv - true_cost)[rows, arms].sum() * scale * covered),
        "cost": float(true_cost[rows, arms].sum() * scale * covered),
        "arms": arms,
        "next_yuan": float(info.get("lambda_star", 0.0)),
        "ms": float(info.get("solve_ms", 0.0)),
    }


def wan(m: float) -> str:
    return f"{m * 100:,.0f} 万"


def render() -> None:
    st.title("预算怎么花", anchor=False)
    st.html('<p class="lead">每月 400 万用户，每人可以发 0、5、10 或 20 元券。拖动滑块，求解器会马上重新分配。这部分是模拟数据，所以知道每种方案真正能赚多少。</p>')
    st.space("small")
    left, right = st.columns([1, 1.6], gap="large")
    with left:
        budget_m = st.slider("每月预算（万元）", 200, 2000, 1000, 100, key="budget") / 100.0
        margin = st.slider("毛利率", 20, 45, 32, 1, format="%d%%", key="margin") / 100.0
        cost_factor = st.slider("发券成本变化", 70, 140, 100, 5, format="%d%%", key="cost", help="100% 是现在的成本。120% 表示同样的券要多花两成。") / 100.0
        now = {k: solve(k, budget_m, margin, cost_factor) for k in POLICIES}
        model = now["pred"]
        st.html(
            f'<p class="lead">模型方案每月多赚 <b>{wan(model["profit"])}元</b>，花掉 {wan(model["cost"])}元。'
            + (f"预算再加 1 元，预计还能多赚 {model['next_yuan']:.2f} 元。" if model["next_yuan"] > 0.005 else "预算已经用不完了，再加钱也不会多赚。")
            + f'</p><p class="small">分配 12,800 个样本用户用时 {model["ms"]:.0f} 毫秒。</p>'
        )
    with right:
        order = sorted(POLICIES, key=lambda k: now[k]["profit"])
        fig = go.Figure(go.Bar(
            x=[now[k]["profit"] * 100 for k in order], y=[POLICIES[k] for k in order], orientation="h", width=0.55, marker_color=[COLORS[k] for k in order],
            text=[wan(now[k]["profit"]) for k in order], textposition="outside", cliponaxis=False, hovertemplate="%{y}：每月多赚 %{x:,.0f} 万元<extra></extra>",
        ))  # fmt: skip
        fig.update_yaxes(showgrid=False)
        fig.update_xaxes(title="每月多赚（万元，模拟器里的真实值）", range=[min(0, now[order[0]]["profit"] * 115), now[order[-1]]["profit"] * 118])
        ui.chart(fig, 270, "policy_bars")
    table_share = now["table"]["profit"] / model["profit"] if model["profit"] > 0 else 0
    if table_share:
        st.html(
            f'<p class="lead">按“最近购买 × 历史消费”分成 16 格，每格统一发一种券，就能拿到模型方案 <b>{table_share * 100:.0f}%</b> 的利润。大部分收益来自分人群定面额，不一定需要机器学习。</p>'
            '<p class="small">模拟器里的效果主要由这两个变量决定，对查找表有利。真实数据上要先做试验再下结论。</p>'
        )

    st.space("small")
    a, b = st.columns(2, gap="large")
    with a:
        st.subheader("预算加到多少就够了", anchor=False)
        grid = [i / 2 for i in range(2, 41, 3)]
        fig = go.Figure()
        for k in ("true", "pred", "table", "all5"):
            fig.add_scatter(
                x=[g * 100 for g in grid], y=[solve(k, g, margin, cost_factor)["profit"] * 100 for g in grid], name=POLICIES[k], mode="lines",
                line=dict(color=COLORS[k], width=2.5, dash="dot" if k == "true" else None), hovertemplate=f"{POLICIES[k]}：%{{y:,.0f}} 万元<extra></extra>",
            )  # fmt: skip
        fig.add_vline(x=budget_m * 100, line=dict(color=ui.MUTED, width=1.5, dash="dash"), annotation_text="当前预算", annotation_position="bottom right", annotation_font_color=ui.MUTED)
        fig.update_layout(hovermode="x unified")
        fig.update_xaxes(title="每月预算（万元）")
        fig.update_yaxes(title="每月多赚（万元）")
        ui.chart(fig, 340, "budget_curve", top=40)
    with b:
        st.subheader("每类用户拿到什么券", anchor=False)
        seg = ui.coupon_users()["rfm_segment"].to_numpy()
        fig = go.Figure()
        names = list(SEGMENTS)[::-1]
        for arm, (label, color) in enumerate((("不发", "#E3E9E7"), ("5 元", "#9CCFC6"), ("10 元", "#3B9C8E"), ("20 元", "#004D43"))):
            share = [float(np.mean(model["arms"][seg == s] == arm)) * 100 for s in names]
            fig.add_bar(y=[SEGMENTS[s] for s in names], x=share, name=label, orientation="h", marker=dict(color=color, line=dict(color="#FFFFFF", width=1.5)), hovertemplate=f"%{{y}}，{label}：%{{x:.0f}}%<extra></extra>")
        fig.update_layout(barmode="stack")
        fig.update_xaxes(title="占这类用户的比例", ticksuffix="%", range=[0, 100])
        ui.chart(fig, 340, "coupon_mix", top=40)
        champion = float(np.mean(model["arms"][seg == "Champions"] == 0)) * 100
        st.html(f'<p class="small">核心高价值用户里有 {champion:.0f}% 不发券：他们本来就会买，发券只是让利。</p>')
