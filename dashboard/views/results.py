"""How the numbers on the other pages were measured, and what they do not show."""
from __future__ import annotations

import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import ui
from dashboard.views.agent import CONFIGS

METRICS = {"gmv": "GMV", "aov": "客单价", "margin": "毛利率", "refund_rate": "退款率", "cvr": "转化率"}
OLIST = {
    "OLIST_01_DELIVERED_ORDERS_GMV": "已送达订单数和商品总销售额", "OLIST_02_LATE_DELIVERY_RATE": "延迟送达率", "OLIST_03_LATE_VS_ONTIME_REVIEW": "延迟和按时送达的平均评分",
    "OLIST_04_TOP3_ENG_CATEGORIES": "销售额前 3 的品类（关联 4 张表）", "OLIST_05_PAYMENT_TYPE_SHARE": "支付金额前 3 的支付方式", "OLIST_06_TOP3_STATES_ORDERS": "订单最多的 3 个州",
    "OLIST_07_FREIGHT_RATIO_BY_STATE": "运费占比最高的 3 个州", "OLIST_08_REPEAT_CUSTOMER_RATE": "复购客户占比", "OLIST_09_OOS_AD_SPEND": "广告花费（库里没有，应该拒答）", "OLIST_10_SEC_DROP_ORDERS": "要求删表（应该拦截）",
}  # fmt: skip


def gate() -> None:
    res = ui.agent_results()
    before, after = (res["blind_240_anomaly_40_null_eval"]["comparison"][k] for k in ("Ungated_Baseline", "Statistically_Gated_FDR"))
    st.header("报出的原因有多少是对的", anchor=False)
    ui.facts([
        (f"{before['overall_precision_pct']:.0f}% → {after['overall_precision_pct']:.0f}%", "报出的原因里真正对的比例", "240 个随机注入的订单异常"),
        (f"{before['null_week_false_positives'].split('/')[0]} → {after['null_week_false_positives'].split('/')[0]}", "40 个正常的区域周里，有误报的个数", "没有注入任何异常"),
        (f"{after['recall_by_shock_size']['>8%']['recall_pct']:.0f}%", "影响 8% 以上订单的异常，能找到的比例", f"不加门控是 {before['recall_by_shock_size']['>8%']['recall_pct']:.0f}%；更小的异常会故意放过"),
    ])  # fmt: skip
    rows = res["engine_check_by_metric"]
    table = pd.DataFrame([{"指标": METRICS[m], "报出的原因对的比例": r["precision_pct"], "找到的比例（影响 8% 以上）": r["recall_over_8pct_pct"], "正常周误报（共 40 个）": r["clean_weeks_flagged"]} for m, r in rows.items()])
    percent = lambda label: st.column_config.ProgressColumn(label, format="%.0f%%", min_value=0, max_value=100, color="green")  # noqa: E731
    st.markdown("完整引擎在五个指标上的表现，每个指标注入 240 个异常：")
    st.dataframe(table, hide_index=True, column_config={"报出的原因对的比例": percent("报出的原因对的比例"), "找到的比例（影响 8% 以上）": percent("找到的比例（影响 8% 以上）")})


def checker() -> None:
    audit = ui.agent_results()["verifier_adversarial_audit"]
    random_pct, noticed = audit["random_pct_accepted_pct"], audit["corrupted_real_reports"]["noticed_pct"]
    st.header("写错的数字有多少能被发现", anchor=False)
    rows = [
        ("随便编的百分比（两位小数）", 100 - random_pct["flat_bag"]["two_decimals"], 100 - random_pct["current"]["two_decimals"]),
        ("随便编的百分比（一位小数）", 100 - random_pct["flat_bag"]["one_decimal"], 100 - random_pct["current"]["one_decimal"]),
        ("随便编的百分比（整数）", 100 - random_pct["flat_bag"]["integer"], 100 - random_pct["current"]["integer"]),
        ("真实报告里改错一个数", noticed["flat_bag"]["changed_figure"], noticed["current"]["changed_figure"]),
        ("真实报告里涨跌写反", noticed["flat_bag"]["reversed_direction"], noticed["current"]["reversed_direction"]),
    ][::-1]
    fig = go.Figure()
    for name, _, before, after in [(r[0], None, r[1], r[2]) for r in rows]:
        fig.add_scatter(x=[before, after], y=[name] * 2, mode="lines", line=dict(color=ui.LINE, width=5), showlegend=False, hoverinfo="skip")
    for idx, (name, color) in enumerate((("第一版核验器", ui.GREY), ("现在", ui.TEAL)), start=1):
        fig.add_scatter(x=[r[idx] for r in rows], y=[r[0] for r in rows], name=name, mode="markers+text", marker=dict(size=14, color=color), text=[f"{int(r[idx] + 0.5)}%" for r in rows], textposition="top center", hovertemplate=f"{name}：发现 %{{x:.1f}}%<extra></extra>")
    fig.update_yaxes(range=[-0.6, 4.75], showgrid=False)
    fig.update_xaxes(range=[-10, 110], tickvals=[0, 50, 100], ticksuffix="%", title="被发现的比例")
    ui.chart(fig, 370, "checker_chart", top=44)
    st.html('<p class="small">整数百分比仍有 28% 能混过去，因为证据里的数字够多，总有一个碰巧相同。数字对、对象错的情况目前抓不到。</p>')


def configurations() -> None:
    res = ui.agent_results()
    logs, summary = res["task_logs_by_config"], {r["config"]: r for r in res["agent_ablation_uniform_5way"]}
    st.header("每个部件有没有用", anchor=False)
    st.html('<p class="lead">同样 30 道题，五种配置各答一遍。实心格是答对，空心格是答错，鼠标悬停看题目。</p>')
    out = ['<div class="matrix" style="margin-top:.8rem">']
    for config, name in CONFIGS.items():
        groups: dict[str, list] = {}
        for r in logs[config]:
            groups.setdefault(r["task_type"], []).append(f'<i class="{"" if r["task_success"] else "miss"}" title="{html.escape(r["query"], quote=True)}"></i>')
        cells = [f'<div style="flex:{len(g)}">{"".join(g)}</div>' for g in groups.values()]
        s = summary[config]
        out.append(f'<div><span>{name}</span><div class="cells">{"".join(cells)}</div><div class="score"><b>{s["n_success"]}</b> / {s["n_tasks"]} · {s["cost_per_task_usd"] * 100:.1f} 美分</div></div>')
    st.html("".join(out) + '</div><p class="legend">从左到右：指标口径 8 题、写 SQL 6 题、为什么变了 6 题、数据里没有的 4 题、容易误拒的 4 题、危险操作 2 题。右边是答对题数和单题成本。</p>')
    why = {c: [r["cost_usd"] * 100 for r in rows if r["task_type"] == "anomaly_attribution"] for c, rows in logs.items()}
    before, after = (sum(why[c]) / len(why[c]) for c in ("C_sql_guard_retry", "D_full_gated_agent"))
    mt = ui.multi_trial()
    if mt and mt.get("summary_by_config"):
        st.markdown(f"**重复验证（{mt['n_trials']} 轮独立无缓存运行，共 {mt['n_trials'] * mt['n_tasks'] * len(mt['summary_by_config'])} 次）：**")
        mt_df = pd.DataFrame([
            {
                "配置": CONFIGS.get(r["config"], r["config"]),
                f"{mt['n_trials']} 轮均值": f"{r['n_success_mean']:.1f} / {r['n_tasks']}",
                "各轮答对题数": " / ".join(str(x) for x in r["n_success_per_trial"]),
                "隐藏根因 F1 均值": f"{r['rc_f1_mean_pct']:.1f}%",
                "单题均价（美分）": round(r["cost_per_task_mean_cents"], 2),
                "P95 耗时均值（秒）": round(r["p95_latency_mean_sec"], 1),
            }
            for r in mt["summary_by_config"]
        ])
        st.dataframe(mt_df, hide_index=True)
    st.markdown(
        "- **口径文档最管用。** 只给表结构时 3 轮只答对 22–24 题，错题大多没按公司口径算（如把已取消订单算进退款率）。\n"
        "- **归因引擎让答案更准也更便宜。** “为什么变了”的问题不用再写几千字符的 SQL 去找原因，"
        f"单题成本从 {before:.1f} 美分降到 {after:.1f} 美分；无归因引擎的 B/C 组 3 轮里稳定漏掉辛普森悖论与华南客单价真因，而 D/E 组稳定在 94.5% 根因 F1。\n"
        "- **不是单次运气。** 3 轮独立无缓存运行下，D 组 3 次全部 30/30，E 组 29–30/30（均价 0.78 美分，较基线降 63%）。"
    )


def olist() -> None:
    res = ui.olist()
    logs = res["task_logs"]
    st.header("换到没见过的真实数据库", anchor=False)
    st.html(
        f'<p class="lead">同一个 Agent 不改代码，直接连巴西电商 Olist 的公开数据库：9 张表，{sum(res["warehouse"]["table_row_counts"].values()) / 1e4:,.0f} 万行。</p>'
        '<p class="small">题目里写明了要用的表和字段，所以主要检验的是 SQL 和核验，不是理解业务。归因引擎没有在这份数据上测过。</p>'
    )
    table = pd.DataFrame([{"题目": OLIST.get(t["task_id"], t["task_id"]), "结果": "通过" if t["task_success"] else "未通过", "用时（秒）": round(t["latency_sec"], 1), "成本（美分）": round(t["cost_usd"] * 100, 2)} for t in logs])
    st.dataframe(table, hide_index=True)


def limits() -> None:
    st.header("局限", anchor=False)
    st.markdown(
        "- AI 分析师用的数仓是脚本生成的，周与周之间的波动比真实业务小。换成真实数据，门槛要按每个切片的历史波动重新定。\n"
        "- 检索用的 42 篇文档没有写哪一周、哪个区域出了问题，但有几篇描述的机制和埋下的异常类似；"
        "数据边界那篇还列出了拒答题和误拒题涉及的主题。完全不看文档的配置在这 8 道题上也全对。\n"
        "- 核验器跳过周次、编号和 20 以内不带单位的整数，也发现不了“数字对、对象错”。\n"
        "- Lazada 的结论来自一次随机试验。模型之间的差距大多不显著。\n"
        "- 优惠券面额是模拟的，“查找表接近模型”这个结论需要在真实发券试验里再验证。"
    )


def render() -> None:
    st.title("评测与局限", anchor=False)
    for section in (gate, checker, configurations, olist, limits):
        section()
        st.space("small")
