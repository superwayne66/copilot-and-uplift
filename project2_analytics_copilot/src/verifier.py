"""Evidence check for the numbers in a generated report.

A number in the report passes only if some number the agent actually saw supports it:
  1. Same unit. Percentages match percentages, money matches money, and so on.
  2. Same value at the precision written. "22.0%" needs evidence that rounds (or truncates) to 22.0;
     there is no flat tolerance that lets nearby numbers through.
  3. Same direction. "GMV up 22.0%" fails when the evidence says -22.0.
  4. Same metric, when both sides name one. A margin figure does not support a sentence about GMV.

Evidence = executed SQL rows + every attribution section shown to the LLM + thresholds written in the SQL
(e.g. `shipping_delay_hours > 48`) or in the retrieved SOPs + plain differences between comparable SQL cells.

Skipped: week numbers, list numbers, names with digits, and whole numbers up to 20 without a unit ("3 reasons").
Not covered: a correct number attached to the wrong slice (e.g. South China's figure quoted for East China),
and conclusions that no number supports.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

from .knowledge_base import get_knowledge_documents

# Attribution sections included in the prompt's evidence JSON (see agent._node_report).
ATTRIBUTION_SECTIONS = (
    "headline_kpis",
    "statistical_tests",
    "gmv_4factor_lmdi",
    "gmv_4factor_shapley",
    "verified_root_causes",
    "temporal_causality",
    "simpsons_paradox_check",
    "funnel_by_device",
)


@dataclass(frozen=True)
class Evidence:
    value: float
    unit: str  # percent | currency | count | duration | stat
    metrics: FrozenSet[str] = frozenset()  # empty when the source name does not say
    direction: int = 0  # +1 / -1 for a signed change, 0 for a level or an unsigned difference
    source: str = field(default="", compare=False)  # where it came from, shown to the reader by annotate()


@dataclass(frozen=True)
class Claim:
    raw: str
    value: float
    unit: str  # as above; "stat" when the report gives no unit
    decimals: int
    approx: bool = False
    direction: int = 0
    metric: Optional[str] = None
    scale: float = 1.0  # 10,000 for figures written in 万
    start: int = field(default=0, compare=False)  # position in the report
    end: int = field(default=0, compare=False)


# ---------------------------------------------------------------- evidence side
_METRIC_IN_KEY = (
    ("cart_to_pay", ("cart_to_pay", "c2p")),
    ("margin", ("margin", "gross_profit_rate")),
    ("refund", ("refund",)),
    ("discount", ("discount", "disc_")),
    ("complaint", ("complaint",)),
    ("delay", ("delay",)),
    ("aov", ("aov",)),
    ("cvr", ("cvr", "conversion_rate", "conv_rate")),
    ("gmv", ("gmv",)),
)


def _metrics_of(path: str) -> FrozenSet[str]:
    """Metrics named by the innermost key that names any ('gmv_4factor_lmdi/AOV/pct_change' -> aov)."""
    for part in reversed(path.lower().split("/")):
        named = frozenset(metric for metric, words in _METRIC_IN_KEY if any(w in part for w in words))
        if named:
            return named
    return frozenset()


def _unit_of(key: str, value: float) -> Tuple[str, bool]:
    """(unit, known). known=False means the name says nothing and the unit is a guess."""
    k = key.lower()
    if re.search(r"pct|percent|_pp\b|_pp_|rate|cvr|share|cart_to_pay", k):
        return "percent", True
    if re.search(r"orders?\b|orders?_|cnt|count|num_|sessions?|users?\b|_uv|\buv\b|qty|refunds\b", k):
        return "count", True
    if re.search(r"gmv|aov|amount|cost|profit|price|budget|loss|contribution|revenue|\bgp\b|gp_", k):
        return "currency", True
    if re.search(r"day|eta|hour|delay_h", k):
        return "duration", True
    if re.search(r"p_val|pvalue|_p\b|\bp\b|z_|_z\b|stat|fdr|freq|_t\b", k):
        return "stat", True
    if re.search(r"margin|refund|discount|delay|wow|growth|change", k):
        return "percent", True
    return ("count" if float(value).is_integer() else "stat"), False


def _is_change(key: str) -> bool:
    k = key.lower()
    return bool(re.search(r"wow|delta|change|growth|_diff|diff_", k)) or ("contribution" in k and "share" not in k)


def _sign(v: float) -> int:
    return (v > 0) - (v < 0)


def _is_number(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _attribution_evidence(attribution: Dict[str, object]) -> List[Evidence]:
    out: List[Evidence] = []
    factor_unit = {"UV": "count", "User_CVR": "percent", "Order_Freq": "stat", "AOV": "currency"}

    def walk(obj: object, path: str) -> None:
        if isinstance(obj, dict):
            tag = str(obj.get("symptom") or "")  # {"symptom": "shipping_delay_spike", "base_pct": ...}
            for k, v in obj.items():
                walk(v, f"{path}/{tag}/{k}" if tag else f"{path}/{k}")
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                walk(v, path)
        elif _is_number(obj):
            v, parts = float(obj), path.split("/")
            leaf, parent = parts[-1], parts[-2] if len(parts) > 1 else ""
            if "shapley" in path:
                out.append(Evidence(v, "currency", _metrics_of(leaf), _sign(v), path))
                return
            unit, _ = _unit_of(leaf, v)
            if parent in factor_unit and leaf in ("base", "curr"):
                unit = factor_unit[parent]
                if parent == "User_CVR":
                    out.append(Evidence(v, "stat", frozenset({"cvr"}), 0, path))
                    v *= 100.0
            out.append(Evidence(v, unit, _metrics_of(path), _sign(v) if _is_change(leaf) else 0, path))

    for name in ATTRIBUTION_SECTIONS:
        walk(attribution.get(name) or {}, name)
    return out


_WEEK_COLS = ("week_num", "week", "wk")
_WEEK_TOKEN = re.compile(r"(?:w(?:eek)?_?)?(\d{1,2})\b|base|prev|last|curr(?:ent)?|this", re.IGNORECASE)


def _period_rank(col: str) -> Optional[int]:
    """Order of the period a column refers to: gmv_w15 -> 15, aov_base -> 0, aov_curr -> 1."""
    m = re.search(r"w(?:eek)?_?(\d{1,2})\b", col, re.IGNORECASE)
    if m:
        return int(m.group(1))
    if re.search(r"base|prev|last", col, re.IGNORECASE):
        return 0
    if re.search(r"curr|this", col, re.IGNORECASE):
        return 1
    return None


def _sql_evidence(rows: List[Dict[str, object]]) -> List[Evidence]:
    out: List[Evidence] = []

    def add(v: float, col: str, direction: int = 0, how: str = "sql") -> None:
        unit, known = _unit_of(col, v)
        metrics, source = _metrics_of(col), f"{how}/{col}"
        out.append(Evidence(v, unit, metrics, direction, source))
        if 0.0 < abs(v) <= 1.0 and (unit == "percent" or not known):  # a rate stored as a fraction
            out.append(Evidence(v * 100.0, "percent", metrics, direction, source))
            out.append(Evidence(v, "stat", metrics, direction, source))
        elif not known and not float(v).is_integer() and abs(v) <= 100.0:  # unlabelled % column
            out.append(Evidence(v, "percent", metrics, direction, source))

    numeric_cols = [c for c in (rows[0].keys() if rows else []) if any(_is_number(r.get(c)) for r in rows)]
    week_col = next((c for c in numeric_cols if str(c).lower() in _WEEK_COLS), None)
    data_cols = [c for c in numeric_cols if str(c).lower() not in _WEEK_COLS]
    for r in rows:
        for c in data_cols:
            if _is_number(r.get(c)):
                v = float(r[c])
                add(v, str(c), _sign(v) if _is_change(str(c)) else 0)

    # Differences a reader would take between comparable cells: same column across a few rows, signed when the
    # rows are the same slice in two weeks ...
    if 2 <= len(rows) <= 8:
        for x, y in combinations(rows, 2):
            wx, wy = (x.get(week_col), y.get(week_col)) if week_col is not None else (None, None)
            if wx != wy and any(isinstance(v, str) and y.get(k) != v for k, v in x.items()):
                continue  # different slice and different week: nobody subtracts those
            if wx != wy and wx > wy:  # type: ignore[operator]
                x, y = y, x
            for c in data_cols:
                if _is_number(x.get(c)) and _is_number(y.get(c)):
                    d = float(y[c]) - float(x[c])
                    add(d, str(c), _sign(d) if wx != wy else 0, "sql_difference")
    # ... and the same measure in two periods within a row (signed, plus its % change).
    pairs: Dict[str, List[str]] = {}
    for c in data_cols:
        if _period_rank(str(c)) is not None:
            pairs.setdefault(_WEEK_TOKEN.sub("#", str(c)), []).append(str(c))
    for cols in pairs.values():
        if len(cols) != 2:
            continue
        old, new = sorted(cols, key=lambda c: _period_rank(c) or 0)
        for r in rows:
            if _is_number(r.get(old)) and _is_number(r.get(new)):
                a, b = float(r[old]), float(r[new])
                add(b - a, old, _sign(b - a), "sql_difference")
                if a:
                    pct = (b - a) / abs(a) * 100.0
                    out.append(Evidence(pct, "percent", _metrics_of(old), _sign(pct), f"sql_difference/{old}"))
    return out


def evidence_pool(log: Dict[str, Any], saved: Dict[str, Any]) -> Dict[str, Any]:
    """Rebuild the pool agent._node_verify used, from a task log and its entry in outputs/run_evidence.json."""
    docs = {d.doc_id: d.content for d in get_knowledge_documents()}
    return {
        "sql_rows": saved["sql_rows"],
        "attribution": saved["attribution"] or None,
        "sql": log["sql_executed"],
        "context": "\n".join(docs[i] for i in saved["retrieved_doc_ids"] if i in docs),
    }


def collect_evidence(evidence_pool: Dict[str, object]) -> List[Evidence]:
    ev = _sql_evidence(list(evidence_pool.get("sql_rows") or [])[:50])
    if evidence_pool.get("attribution"):
        ev += _attribution_evidence(evidence_pool["attribution"])  # type: ignore[arg-type]
    for num in re.findall(r"[<>]=?\s*(\d+(?:\.\d+)?)", str(evidence_pool.get("sql") or "")):
        ev += [Evidence(float(num), u, source="sql_threshold") for u in ("stat", "duration", "count", "currency")]
    for c in extract_claims(str(evidence_pool.get("context") or "")):  # e.g. an SOP's 30% red-card threshold
        ev.append(Evidence(c.value * c.scale, c.unit, source="document"))
    return ev


# ---------------------------------------------------------------- report side
_UP = r"上涨|上升|增长|提升|提高|增加|回升|走高|抬升|扩大|暴涨|飙升|激增|涨幅|增幅|升幅|上浮|多出|涨|升|增"
_DOWN = r"下降|下滑|下跌|减少|降低|回落|走低|骤降|暴跌|缩水|收窄|降幅|跌幅|拉低|下挫|少了|跌|降|减"
_METRIC_IN_TEXT = (  # first match wins, so "加购到支付转化率" is not read as CVR
    ("cart_to_pay", r"(?:加购到支付|加购→支付|cart_to_pay)(?:环节)?(?:的)?(?:转化率)?"),
    ("margin", r"毛利率|margin"),
    ("refund", r"退款率|refund_rate"),
    ("discount", r"折扣率|折扣补贴率|discount"),
    ("complaint", r"客诉率|投诉率"),
    ("delay", r"延迟率|延误率"),
    ("aov", r"客单价|AOV"),
    ("cvr", r"转化率|CVR"),
    ("gmv", r"GMV"),
)
_NUMBER = re.compile(
    r"(?P<cur>[¥￥$])?\s*(?P<num>[+\-−]?\d[\d,]*(?:\.\d+)?(?:[eE][+\-]?\d+)?)\s*"
    r"(?P<unit>%|％|pp\b|个百分点|万元|万|元|单|笔|人|次|倍|天|小时|h\b)?",
    re.IGNORECASE,
)
_CLAUSE_END = re.compile(r"[，。；;：:！？\n]|,(?!\d)")
_JOINER = re.compile(r"\s*(?:[/、~～–—\-]|至|到|和|与)\s*")  # "1.13/1.14pp": the unit is written once


def _clean(text: str) -> str:
    """Blank out digits that are names, dates or list markers rather than findings. Positions stay the same."""
    blank = lambda m: re.sub(r"[^\n]", " ", m.group(0))  # noqa: E731
    t = text or ""
    # "每100元让利16.56元" is 16.56%
    t = re.sub(
        r"每\s*100\s*元([^。；\n]{0,30}?\d+(?:\.\d+)?)(\s*元)",
        lambda m: " " * (m.start(1) - m.start()) + m.group(1) + "%".ljust(len(m.group(2))),
        re.sub(r"[*`]|~~", blank, re.sub(r"```.*?```", blank, t, flags=re.DOTALL)),  # structured root-cause block
    )
    for pattern, flags in (
        (r"\b20\d{2}[-/]\d{1,2}[-/]\d{1,2}\b", 0),
        (r"第\s*\d+\s*周|week_num\s*=\s*\d+|\bW\d{1,2}\b", re.IGNORECASE),
        (r"^\s*(?:#+|\d+[\.、\)])\s+", re.MULTILINE),
        # delay_rate_48h, M_3C_04, 智能家电_SKU_19 (\b would not split 电_SKU, because 电 counts as a letter)
        (r"(?<![A-Za-z0-9_])[A-Za-z_][A-Za-z0-9_]*\d[A-Za-z0-9_]*(?![A-Za-z0-9_])", 0),
        (r"\[\d+\]|LIMIT\s+\d+|数码3C|3C", re.IGNORECASE),
        (r"(?:(?<![此以之目当])前|\bTop)\s*\d+(?![\d.%％])\s*(?:行|名|个|位)?", re.IGNORECASE),  # 前 30 行, Top 3
        (r"每\s*\d+(?![\d.%％])\s*(?:个|元|单|人|次)?", 0),  # 每 100 个会话
    ):
        t = re.sub(pattern, blank, t, flags=flags)
    return t


def _metric_before(clause: str) -> Optional[str]:
    """The metric named closest before a number, within its clause."""
    best: Tuple[int, Optional[str]] = (-1, None)
    for name, pat in _METRIC_IN_TEXT:
        for m in re.finditer(pat, clause, re.IGNORECASE):
            best = max(best, (m.end(), name), key=lambda x: x[0])
        clause = re.sub(pat, lambda m: " " * len(m.group(0)), clause, flags=re.IGNORECASE)
    return best[1]


def extract_claims(report_text: str) -> List[Claim]:
    text = _clean(report_text)
    given_as_percent = set(re.findall(r"(\d+\.\d+)\s*[%％]", text))
    claims: List[Claim] = []
    clause_start, prev_end = 0, 0
    ends = [m.end() for m in _CLAUSE_END.finditer(text)]
    found = list(_NUMBER.finditer(text))
    for i, m in enumerate(found):
        while ends and ends[0] <= m.start("num"):
            clause_start = ends.pop(0)
        num, unit_txt = m.group("num").replace(",", "").replace("−", "-"), (m.group("unit") or "").lower()
        if not unit_txt and i + 1 < len(found) and _JOINER.fullmatch(text[m.end(): found[i + 1].start()]):
            unit_txt = (found[i + 1].group("unit") or "").lower()
        before = text[max(clause_start, prev_end): m.start()]
        prev_end = m.end()
        signed = num[0] in "+-"
        if signed and re.search(r"[\d%％]\s*$", text[: m.start("num")]):  # a range such as 5%-8%
            num, signed = num[1:], False
        try:
            val = float(num)
        except ValueError:
            continue
        mantissa = re.split(r"[eE]", num)[0]
        decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
        if re.search(r"[eE]", num):
            decimals -= int(re.split(r"[eE]", num)[1])
        if not m.group("cur") and not unit_txt and "." not in num and abs(val) <= 20:
            continue  # "3 个方面"
        if (unit_txt in ("%", "％") and abs(val) == 100.0) or (unit_txt in ("小时", "h") and val == 48.0):
            continue

        if unit_txt in ("%", "％", "pp", "个百分点"):
            unit = "percent"
        elif m.group("cur") or unit_txt in ("万元", "万", "元"):
            unit = "currency"
        elif unit_txt in ("天", "小时", "h"):
            unit = "duration"
        elif unit_txt in ("单", "笔", "人", "次"):
            unit = "count"
        elif num.lstrip("+-") in given_as_percent:
            unit = "percent"  # "8.11%", repeated further down as "late_rate_pct = 8.11"
        else:
            unit = "stat"

        direction = 0
        moves = list(re.finditer(rf"(?P<up>{_UP})|(?P<down>{_DOWN})", before))
        if moves:
            last = moves[-1]
            # "降至 6.66%" states a level, not a change
            if not re.match(r"\s*(?:了)?\s*(?:至|到|为)", before[last.end():]):
                direction = 1 if last.group("up") else -1
        if signed:
            literal = -1 if num[0] == "-" else 1
            direction = direction if (direction and literal == -1) else literal  # "下降 -22%" means down

        claims.append(
            Claim(
                raw=m.group(0).strip(),
                value=val,
                unit=unit,
                decimals=decimals,
                approx=bool(re.search(r"(?:约|近|超过|逾|大约|将近)\s*$", before)),
                direction=direction,
                metric=_metric_before(text[clause_start: m.start()]),
                scale=10000.0 if "万" in unit_txt else 1.0,
                start=m.start("cur") if m.group("cur") else m.start("num"),
                end=m.end("unit") if m.group("unit") else m.end("num"),
            )
        )
    return claims


# ---------------------------------------------------------------- matching
def _tolerance(c: Claim) -> float:
    """What the written precision allows: rounding, or truncation when decimals are shown."""
    ulp = 10.0 ** (-c.decimals)
    tol = ulp if c.decimals >= 1 else 0.5
    if c.approx:
        tol = max(tol, 0.01 * abs(c.value))
    return max(tol * c.scale, 1e-6 * abs(c.value) * c.scale) + 1e-9


def _unit_ok(c: Claim, e: Evidence) -> bool:
    if c.unit == e.unit:
        return True
    if c.unit == "count":
        return e.unit == "stat"
    if c.unit == "stat":  # no unit written
        return e.unit != "percent" or c.decimals >= 3 or 0.0 < abs(c.value) <= 1.0
    return False


def match_claim(c: Claim, evidence: List[Evidence]) -> Tuple[Optional[str], Optional[Evidence]]:
    """(None, supporting evidence), or (reason, closest evidence): 'no_evidence' | 'wrong_direction' | 'wrong_metric'."""
    target, tol = abs(c.value) * c.scale, _tolerance(c)
    hits = [e for e in evidence if _unit_ok(c, e) and abs(abs(e.value) - target) <= tol]
    if not hits:
        return "no_evidence", None
    if c.metric and c.unit != "stat" and any(c.metric in e.metrics and e.unit == c.unit for e in evidence):
        same = [e for e in hits if not e.metrics or c.metric in e.metrics]
        if not same:
            return "wrong_metric", hits[0]
        hits = same
    if c.direction and all(e.direction == -c.direction for e in hits):
        return "wrong_direction", hits[0]
    return None, min(hits, key=lambda e: (bool(c.metric) and c.metric not in e.metrics, e.direction != c.direction, abs(abs(e.value) - target)))


def check_claim(c: Claim, evidence: List[Evidence]) -> Optional[str]:
    """None if supported, else the reason."""
    return match_claim(c, evidence)[0]


_REASON_CN = {"no_evidence": "证据中没有这个数", "wrong_direction": "涨跌方向与证据相反", "wrong_metric": "这个数属于别的指标"}


def verify_numerical_accuracy(report_text: str, evidence_pool: Dict[str, object]) -> Dict[str, object]:
    """Check every number in the report. evidence_pool: sql_rows, attribution, and optionally the SQL text."""
    evidence = collect_evidence(evidence_pool)
    claims = extract_claims(report_text)
    sizes = {u: len({round(abs(e.value), 4) for e in evidence if e.unit == u}) for u in ("percent", "currency", "count", "duration", "stat")}
    flagged = [(c, why) for c in claims if (why := check_claim(c, evidence))]
    ok = len(claims) - len(flagged)
    return {
        "total_claims": len(claims),
        "verified_claims": ok,
        "numerical_accuracy": round(ok / len(claims), 4) if claims else (1.0 if evidence else 0.0),
        "unverified_claims": [c.raw for c, _ in flagged[:10]],
        "unverified_details": [f"{c.raw}（{_REASON_CN[why]}）" for c, why in flagged[:10]],
        "evidence_bucket_sizes": sizes,
    }


def annotate(report_text: str, evidence_pool: Dict[str, object]) -> List[Dict[str, object]]:
    """Every checked number with its position in the report, the verdict and the evidence behind it."""
    evidence, out = collect_evidence(evidence_pool), []
    for c in extract_claims(report_text):
        why, hit = match_claim(c, evidence)
        out.append({
            "start": c.start,
            "end": c.end,
            "text": report_text[c.start: c.end],
            "ok": why is None,
            "reason": _REASON_CN[why] if why else "",
            "evidence_value": hit.value if hit else None,
            "evidence_source": hit.source if hit else "",
        })  # fmt: skip
    return out


def evaluate_faithfulness(
    report_text: str,
    evidence_pool: Dict[str, object],
) -> Dict[str, object]:
    """Numbers (75%) plus whether the slices named in the report appear in the evidence (25%)."""
    num_check = verify_numerical_accuracy(report_text, evidence_pool)
    attr = evidence_pool.get("attribution") or {}
    scoped_str = str(evidence_pool.get("sql_rows", [])) + "".join(
        str(attr.get(k, "")) for k in ("verified_root_causes", "scope", "simpsons_paradox_check", "temporal_causality", "funnel_by_device")
    )

    known_entities = [
        "华东", "华南", "华北", "西南", "华中",
        "智能家电", "美妆个护", "服饰鞋包", "食品生鲜", "数码3C",
        "新客", "高价值老客", "普通老客", "沉睡召回客",
        "信息流广告", "搜索广告", "自然流量", "社交裂变", "直播带货",
        "iOS", "Android", "小程序", "M_3C_04",
    ]
    mentioned = [e for e in known_entities if e in report_text]
    entity_grounding = (
        sum(1 for e in mentioned if e in scoped_str) / len(mentioned) if mentioned else 1.0
    )

    if num_check["total_claims"] > 0:
        faithfulness = 0.75 * num_check["numerical_accuracy"] + 0.25 * entity_grounding
    else:
        faithfulness = entity_grounding

    return {
        "faithfulness_score": round(float(faithfulness), 4),
        "numerical_accuracy": num_check["numerical_accuracy"],
        "entity_grounding": round(float(entity_grounding), 4),
        "unverified_claims": num_check["unverified_claims"],
        "unverified_details": num_check["unverified_details"],
        "total_numeric_claims": num_check["total_claims"],
        "verified_numeric_claims": num_check["verified_claims"],
    }
