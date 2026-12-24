"""Two things a visitor can try: plant an anomaly for the engine to find, and slip a wrong number past the checker."""
from __future__ import annotations

import random
import re
from typing import Any, Dict, List, Tuple

import plotly.graph_objects as go
import streamlit as st

from dashboard import ui
from project2_analytics_copilot.src.blind_eval import _OPPOSITE, _flat_bag_check, load_clean_weeks, try_anomaly
from project2_analytics_copilot.src.verifier import annotate, evidence_pool

METRICS = {  # label, slider text, largest strength in %
    "gmv": ("订单变少", "让其中多少订单消失", 90),
    "aov": ("客单价下跌", "价格降低多少", 60),
    "margin": ("毛利率下跌", "成本增加多少（占成交额）", 30),
    "refund_rate": ("退款率上升", "让其中多少订单退款", 50),
    "cvr": ("转化率下跌", "让其中多少成交流失", 90),
}
DIMS = {"category": "品类", "channel": "渠道", "device": "设备", "user_segment": "用户分层"}


@st.cache_resource(show_spinner="正在载入模拟数仓…")
def clean_weeks():
    return load_clean_weeks()


@st.cache_data(show_spinner=False)
def slices() -> Tuple[List[str], Dict[str, List[str]], Dict[str, str]]:
    orders, items, _ = clean_weeks()
    values = {d: sorted((items if d == "category" else orders)[d].unique()) for d in DIMS}
    parent = dict(items[["merchant_id", "category"]].drop_duplicates().to_numpy().tolist())
    return sorted(orders["region"].unique()), values, parent


@st.cache_data(show_spinner=False, max_entries=500)
def run(metric: str, region: str, week: int, dim: str, value: str, strength: float) -> Dict[str, Any]:
    return try_anomaly(clean_weeks(), metric, region, week, {dim: value}, strength)


def judge(named: List[Tuple[str, str]], dim: str, value: str, planted: bool) -> List[Tuple[str, str, bool | None]]:
    """(dimension, value, right). A merchant inside the damaged category really did change, so it counts as neither."""
    parent = slices()[2]
    out = []
    for d, v in named:
        if planted and (d, v) == (dim, value):
            out.append((d, v, True))
        elif planted and dim == "category" and d == "merchant_id" and parent.get(v) == value:
            out.append((d, v, None))
        else:
            out.append((d, v, False))
    return out


def score_board() -> None:
    """Results of the random questions so far."""
    batch = st.session_state.get("batch", [])
    if not batch:
        return
    n = len(batch)
    count = lambda key, right: sum(r[2] is right for q in batch for r in q[key])  # noqa: E731
    found = {k: sum(any(r[2] for r in q[k]) for q in batch) for k in ("gated", "ungated")}
    missed = [q["share"] * 100 for q in batch if not any(r[2] for r in q["gated"])]
    note = f"没找到的 {len(missed)} 题，受影响的订单平均只占 {sum(missed) / len(missed):.0f}%" if missed else "全部找到"
    ui.facts([
        (f"找到 {found['ungated']}，误报 {count('ungated', False)}", f"没有门控，{n} 道随机题", "每题都要报出 4 到 5 个原因"),
        (f"找到 {found['gated']}，误报 {count('gated', False)}", f"有门控，同样 {n} 道题", note),
    ])  # fmt: skip


def plant() -> None:
    regions, values, _ = slices()
    st.html(
        '<p class="lead">第 1 到 9 周的数据里没有任何异常。挑一类订单动手脚，看引擎能不能找到它。</p>'
        '<p class="small">先别动滑块：现在什么都没发生，但没有门控的引擎已经报了好几个“原因”。</p>'
    )
    a, b, c, d, e = st.columns([1.2, 0.9, 0.9, 1, 1.2])
    metric = a.selectbox("出什么问题", list(METRICS), format_func=lambda m: METRICS[m][0], key="metric")
    region = b.selectbox("区域", regions, index=regions.index("华东"), key="region")
    week = c.selectbox("哪一周", list(range(2, 10)), index=3, format_func=lambda w: f"第 {w} 周", key="week")
    dim = d.selectbox("按什么分", list(DIMS), format_func=DIMS.get, key="dim")
    value = e.selectbox("哪一类", values[dim], index=values[dim].index("智能家电") if dim == "category" else 0, key=f"value_{dim}")
    f, g = st.columns([3, 1.1], vertical_alignment="bottom", gap="large")
    label, text, most = METRICS[metric]
    strength = f.slider(f"{region}第 {week} 周「{value}」：{text}", 0, most, 0, 5, format="%d%%", key=f"strength_{metric}") / 100.0
    if g.button("随机出 10 道题", width="stretch", help="指标、区域、周、哪一类和强度都随机"):
        rng = random.Random()
        with st.spinner("正在出题并归因…"):
            for _ in range(10):
                m, dd = rng.choice(list(METRICS)), rng.choice(list(DIMS))
                key = (m, rng.choice(regions), rng.randint(2, 9), dd, rng.choice(values[dd]), rng.randint(8, 18) * 5 / 100.0 * METRICS[m][2] / 90)
                r = run(*key)
                st.session_state.setdefault("batch", []).append({"share": r["share_of_orders"], **{k: judge(r[k], key[3], key[4], True) for k in ("gated", "ungated")}})
    score_board()

    planted = strength > 0
    res = run(metric, region, week, dim, value, strength)
    judged = {k: judge(res[k], dim, value, planted) for k in ("gated", "ungated")}

    left, right = st.columns([1, 1.45], gap="large", vertical_alignment="center")
    with left:
        for key, title in (("ungated", "没有门控：每个维度都报变化最大的"), ("gated", "有门控：超过正常波动 3 倍才报")):
            st.markdown(f"**{title}**")
            rows = judged[key]
            if rows:
                ui.verdicts([(f"{'✓' if ok else '✗' if ok is False else '·'} {v}（{ui.DIMENSION.get(d, d)}）", "good" if ok else "bad" if ok is False else "plain") for d, v, ok in rows])
            else:
                ui.verdicts([("一个原因都没报", "plain" if planted else "good")])
        hit = any(r[2] for r in judged["gated"])
        share = res["share_of_orders"] * 100
        if not planted:
            line = f"数据没有被动过，所以没有门控时报的 {len(judged['ungated'])} 个原因全是误报。"
        elif hit:
            line = f"找到了。受影响的订单占{region}当周的 {share:.0f}%。"
        else:
            line = f"没找到。受影响的订单只占{region}当周的 {share:.0f}%，混在正常波动里分不出来，引擎宁可不说。"
        st.html(f'<p class="lead" style="margin-top:.6rem">{line}</p>')
    with right:
        named = {(d, v) for d, v, _ in judged["gated"]}
        order = [d for d in ("merchant_id", "user_segment", "device", "channel", "category") if any(s["dimension"] == d for s in res["slices"])]
        groups: Dict[str, Dict[str, list]] = {k: {"x": [], "y": [], "t": []} for k in ("rest", "side", "missed", "found")}
        for s in res["slices"]:
            if s["dimension"] not in order:
                continue
            here = (s["dimension"], s["value"])
            key = "found" if here in named else "missed" if planted and here == (dim, value) else "side" if s["focus_z"] >= 3 else "rest"
            groups[key]["x"].append(s["focus_z"])
            groups[key]["y"].append(ui.DIMENSION[s["dimension"]])
            groups[key]["t"].append(s["value"])
        fig = go.Figure()
        for key, color, size, name in (("rest", "rgba(154,168,165,0.75)", 10, "其他"), ("side", "#FFFFFF", 11, "过线，但是同一个原因带出来的"), ("missed", ui.ORANGE, 15, "你动过的，没被找到"), ("found", ui.TEAL, 15, "判定为原因")):
            pts = groups[key]
            if pts["x"]:
                fig.add_scatter(x=pts["x"], y=pts["y"], mode="markers+text" if key in ("missed", "found") else "markers", text=pts["t"], textposition="top center", name=name, marker=dict(color=color, size=size, line=dict(color=ui.TEAL if key == "side" else "#FFFFFF", width=2 if key == "side" else 1.5)), hovertemplate="%{text}：正常波动的 %{x:.1f} 倍<extra></extra>")
        fig.add_vline(x=3, line=dict(color=ui.INK, width=1.5, dash="dash"), annotation_text="判定门槛", annotation_position="bottom right", annotation_font_color=ui.INK)
        top = max([3.0] + [s["focus_z"] for s in res["slices"]])
        low = min([-3.0] + [s["focus_z"] for s in res["slices"]])
        fig.update_xaxes(title="往坏的方向变了多少（正常波动的倍数）", range=[low - 0.6, top + 1.2], zeroline=True)
        fig.update_yaxes(categoryorder="array", categoryarray=[ui.DIMENSION[d] for d in order], range=[-0.5, len(order) - 0.3])
        ui.chart(fig, 390, "lab_dots", top=48)


# ---------------------------------------------------------------- fool the checker
CONFIG, TASK = "E_routed_parallel_agent", "ATTR_01_EAST_CHINA_GMV"


@st.cache_data(show_spinner=False)
def original() -> Tuple[str, Dict[str, Any]]:
    log = next(r for r in ui.agent_results()["task_logs_by_config"][CONFIG] if r["task_id"] == TASK)
    paragraphs = [re.sub(r"\*\*", "", p) for p in log["report"].split("\n") if p.strip()]
    text = "\n\n".join(paragraphs[:4])
    for raw, plain in ui._FIELD_NAMES.items():
        text = re.sub(rf"`?(?<![A-Za-z0-9_]){raw}(?![A-Za-z0-9_])`?", plain, text)
    return text, evidence_pool(log, ui.evidence()[CONFIG][TASK])


def change_figure() -> None:
    text, pool = st.session_state["draft"], original()[1]
    marks = [m for m in annotate(text, pool) if m["ok"] and re.search(r"\d\.\d", m["text"])]
    if marks:
        m = random.choice(marks)
        new = re.sub(r"\d[\d,]*\.\d+", lambda x: f"{float(x.group(0).replace(',', '')) * random.uniform(1.05, 1.6):.{len(x.group(0).split('.')[1])}f}", m["text"], count=1)
        st.session_state["draft"] = text[: m["start"]] + new + text[m["end"]:]


def flip_direction() -> None:
    text = st.session_state["draft"]
    words = list(re.finditer(rf"({'|'.join(_OPPOSITE)}|下降|上升|升至|降至)(?=\s*[（(]?[-\d])", text))
    if words:
        m = random.choice(words)
        flipped = {"下降": "上升", "上升": "下降", "升至": "降至", "降至": "升至"}.get(m.group(1)) or _OPPOSITE[m.group(1)]
        st.session_state["draft"] = text[: m.start()] + flipped + text[m.end():]


def swap_slice() -> None:
    st.session_state["draft"] = st.session_state["draft"].replace("智能家电", "食品生鲜")


def restore() -> None:
    st.session_state["draft"] = original()[0]


def fool() -> None:
    text, pool = original()
    st.session_state.setdefault("draft", text)
    st.html('<p class="lead">左边是 AI 写的归因报告，随便改。右边会马上告诉你哪个数字没有依据。</p>')
    a, b, c, d = st.columns(4)
    a.button("改一个数字", on_click=change_figure, width="stretch", type="primary")
    b.button("把涨跌写反", on_click=flip_direction, width="stretch")
    c.button("换掉品类名", on_click=swap_slice, width="stretch", help="数字没错，但说错了对象")
    d.button("还原", on_click=restore, width="stretch")
    left, right = st.columns(2, gap="large")
    with left:
        st.text_area("报告（改完点一下空白处）", key="draft", height=430)
    with right:
        draft = st.session_state["draft"]
        marks = annotate(draft, pool)
        wrong = [m for m in marks if not m["ok"]]
        old = _flat_bag_check(draft, pool)
        ui.verdicts([
            (f"{len(marks)} 个数字都有依据" if not wrong else f"拦下 {len(wrong)} 个", "good" if not wrong else "bad"),
            (f"第一版核验器：{'没发现问题' if not old else f'拦下 {old} 个'}", "plain"),
        ])  # fmt: skip
        ui.report(draft, marks)
        if wrong:
            st.html('<p class="legend">' + "；".join(f"“{m['text']}” {m['reason']}" for m in wrong[:4]) + "</p>")
        elif "食品生鲜" in draft and "食品生鲜" not in text:
            st.html('<p class="legend">没拦住。数字本身都对，只是安到了错的品类上。这是核验器目前的盲区。</p>')
        else:
            st.html(ui.LEGEND)


def render() -> None:
    st.title("出题考它", anchor=False)
    one, two = st.tabs(["造一个异常", "骗过核验器"])
    with one:
        plant()
    with two:
        fool()
