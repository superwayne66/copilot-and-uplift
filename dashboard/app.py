"""Interactive companion to the two projects.

  streamlit run dashboard/app.py

Everything runs without an API key. With the Claude CLI installed, the agent page also takes new questions.
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard import ui  # noqa: E402
from dashboard.views import agent, budget, coupons, home, lab, results  # noqa: E402

st.set_page_config(page_title="模型给出了答案，但它对吗？", page_icon=":material/fact_check:", layout="wide")
st.html(Path(__file__).with_name("style.css"))

PAGES = {
    "home": st.Page(home.render, title="首页", icon=":material/home:", url_path="home", default=True),
    "coupons": st.Page(coupons.render, title="发券有没有用", icon=":material/confirmation_number:", url_path="coupons"),
    "budget": st.Page(budget.render, title="预算怎么花", icon=":material/tune:", url_path="budget"),
    "agent": st.Page(agent.render, title="AI 分析师", icon=":material/forum:", url_path="agent"),
    "lab": st.Page(lab.render, title="出题考它", icon=":material/science:", url_path="lab"),
    "results": st.Page(results.render, title="评测与局限", icon=":material/checklist:", url_path="results"),
}
st.session_state["pages"] = PAGES
st.navigation(list(PAGES.values()), position="top").run()

st.divider()
st.html(
    '<p class="small">数据：Hillstrom、Criteo、阿里 Lazada、Olist 都是公开的真实数据；AI 分析师用的电商数仓和优惠券面额由脚本模拟。'
    f'&nbsp; 代码和全部结果：<a href="{ui.REPO}">GitHub</a></p>'
)
