"""Shared pieces of the app: saved results, colours, chart style and small HTML blocks."""
from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
P1 = ROOT / "project1_uplift_subsidy" / "outputs"
P2 = ROOT / "project2_analytics_copilot" / "outputs"
REPO = "https://github.com/superwayne66/copilot-and-uplift"

TEAL, ORANGE, OCHRE = "#008069", "#C2410C", "#B7791F"  # ours, wrong or misleading, the simple alternative
GREY, INK, MUTED, LINE = "#9AA8A5", "#14211F", "#5F6D6A", "#DCE3E1"
FONT = "-apple-system, 'Segoe UI', 'PingFang SC', 'Microsoft YaHei', 'Noto Sans SC', 'Noto Sans CJK SC', sans-serif"

DIMENSION = {"category": "品类", "channel": "渠道", "device": "设备", "user_segment": "用户分层", "merchant_id": "商家", "region": "区域"}


@st.cache_data(show_spinner=False)
def load(path: str) -> Any:
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def project1() -> Dict[str, Any]:
    return load(str(P1 / "project1_results.json"))


def lazada() -> Dict[str, Any]:
    return load(str(P1 / "lazada_debiasing_results.json"))


def holdout() -> Dict[str, Any]:
    return load(str(P1 / "lazada_data_fusion_results.json"))


def agent_results() -> Dict[str, Any]:
    return load(str(P2 / "project2_eval_results.json"))


def multi_trial() -> Dict[str, Any]:
    return load(str(P2 / "multi_trial_eval_results.json"))


def evidence() -> Dict[str, Any]:
    return load(str(P2 / "run_evidence.json"))


def tasks() -> List[Dict[str, Any]]:
    return load(str(P2.parent / "eval" / "benchmark_tasks.json"))


def olist() -> Dict[str, Any]:
    return load(str(P2 / "olist_zero_shot_results.json"))


@st.cache_data(show_spinner=False)
def coupon_users() -> pd.DataFrame:
    return pd.read_parquet(P1 / "trackB_test_predictions.parquet")


def facts(items: Iterable[Tuple[str, str, str]]) -> None:
    """A row of key figures: value, what it is, and a note."""
    st.html(
        '<div class="facts">'
        + "".join(f'<div class="fact"><b>{html.escape(v)}</b><span>{html.escape(label)}</span><em>{html.escape(note)}</em></div>' for v, label, note in items)
        + "</div>"
    )


def verdicts(items: Iterable[Tuple[str, str]]) -> None:
    """Small labels: (text, good | bad | plain)."""
    st.html("".join(f'<span class="verdict {kind}">{html.escape(text)}</span>' for text, kind in items))


def chart(fig: go.Figure, height: int, key: str, left: int = 8, right: int = 24, top: int = 8, bottom: int = 40) -> None:
    fig.update_layout(
        height=height,
        margin=dict(l=left, r=right, t=top, b=bottom),
        font=dict(family=FONT, size=14, color=INK),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=LINE, font=dict(family=FONT, size=13, color=INK)),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, title=None),
        dragmode=False,
    )
    fig.update_xaxes(gridcolor=LINE, zerolinecolor=LINE, fixedrange=True, title_font=dict(size=13, color=MUTED), tickfont=dict(size=13, color=MUTED))
    fig.update_yaxes(gridcolor=LINE, zerolinecolor=LINE, fixedrange=True, title_font=dict(size=13, color=MUTED), automargin=True)
    st.plotly_chart(fig, width="stretch", key=key, config={"displayModeBar": False})


# ---------------------------------------------------------------- reports with every number checked
_SECTION = {
    "headline_kpis": "整体指标",
    "statistical_tests": "显著性检验",
    "gmv_4factor_lmdi": "GMV 四因子拆解",
    "gmv_4factor_shapley": "GMV 四因子拆解",
    "verified_root_causes": "归因引擎找到的原因",
    "temporal_causality": "下单前后时序",
    "simpsons_paradox_check": "用户分层检验",
    "funnel_by_device": "各端漏斗",
    "sql": "查询结果",
    "sql_difference": "查询结果两行相减",
}
_FIELD_NAMES = {  # the model quotes field names of its evidence; the reader sees plain words
    "temporal_causality": "时序检验",
    "post_order_cooccurring_symptoms": "下单后症状",
    "pre_order_causal_mechanisms": "下单前机制",
    "is_true_simpsons_paradox": "辛普森悖论检验",
    "simpsons_paradox_check": "辛普森悖论检验",
    "User_CVR": "用户转化率",
    "Order_Freq": "下单频次",
    "pdp_eta_days": "承诺送达天数",
    "avg_pdp_eta_days": "承诺送达天数",
    "avg_pdp_eta": "承诺送达天数",
    "pdp_eta": "承诺送达天数",
    "fdr_q": "q",
    "sql_success": "查询状态",
}


def source_text(source: str, value: float | None) -> str:
    if source in ("document", "sql_threshold"):
        return {"document": "来自口径文档", "sql_threshold": "来自 SQL 里的阈值"}[source]
    head, _, rest = source.partition("/")
    shown = f"{value:,.4f}".rstrip("0").rstrip(".") if value is not None else ""
    return f"依据：{_SECTION.get(head, head)} {rest.replace('/', ' › ')} = {shown}"


def report(text: str, marks: Sequence[Dict[str, Any]], short: bool = False) -> None:
    """The report with supported numbers underlined and unsupported ones highlighted. Hover shows the evidence."""
    out, pos = [], 0
    for m in sorted(marks, key=lambda x: x["start"]):
        if m["start"] < pos:
            continue
        out.append(html.escape(text[pos: m["start"]]))
        tip = source_text(m["evidence_source"], m["evidence_value"]) if m["ok"] else m["reason"]
        out.append(f'<span class="num-{"ok" if m["ok"] else "bad"}" title="{html.escape(tip, quote=True)}">{html.escape(m["text"])}</span>')
        pos = m["end"]
    out.append(html.escape(text[pos:]))
    body = re.sub(r"```json.*?(```|$)", "", "".join(out), flags=re.DOTALL)
    body = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", body)
    for raw, plain in _FIELD_NAMES.items():
        body = re.sub(rf"(?<![A-Za-z0-9_]){raw}(?![A-Za-z0-9_])", plain, body)
    body = body.replace("`", "")
    lines = []
    for line in body.splitlines():
        line = line.strip()
        if not line:
            continue
        line = re.sub(r"^#+\s*(.+)$", r"<b>\1</b>", line)
        line = re.sub(r"^[-*]\s+", "• ", line)
        lines.append(f"<p>{line}</p>")
    st.html(f'<div class="report{" short" if short else ""}">{"".join(lines)}</div>')


LEGEND = '<p class="legend"><span class="num-ok">绿色下划线</span>：能在查询结果或归因引擎的输出里找到依据，鼠标悬停可以看来源。&nbsp; <span class="num-bad">橙色</span>：找不到依据。&nbsp; 周次、编号和 20 以内不带单位的整数不核对。</p>'
