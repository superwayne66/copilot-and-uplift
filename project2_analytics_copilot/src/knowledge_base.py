"""The 42 documents the agent retrieves from: metric definitions, table schemas, governance rules, SQL patterns, SOPs.

No document contains a benchmark week, region or slice. Some SOPs describe the same kind of problem as a planted
anomaly (for example livestream sales lowering order value), and GOV_SCOPE_BOUNDARY names the topics of the
unanswerable and near-miss questions. See "Limits" in the README.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass
class KnowledgeDoc:
    doc_id: str
    doc_type: str  # "metric_glossary" | "table_schema" | "sql_pattern" | "governance_rule" | "domain_sop"
    title: str
    content: str
    tags: List[str]


def get_knowledge_documents() -> List[KnowledgeDoc]:
    return [
        # ---- 1. STRICT METRIC GLOSSARY (口径字典, 11 docs) ----
        KnowledgeDoc(
            doc_id="METRIC_GMV",
            doc_type="metric_glossary",
            title="指标口径：有效GMV (Net GMV / Valid GMV)",
            content=(
                "【强制口径】统计有效GMV（成交额）必须使用 fact_orders.net_gmv（扣除折扣后的净成交额，严禁使用 gross_amount），"
                "并严格过滤有效状态 order_status IN ('completed', 'paid')，严禁计入 cancelled 和 refunded 订单。"
                "按品类或商家聚合时，需 JOIN fact_order_items 聚合 SUM(oi.item_gmv) 且保留主表状态过滤。"
            ),
            tags=["GMV", "有效GMV", "成交额", "net_gmv", "item_gmv", "order_status", "fact_orders"],
        ),
        KnowledgeDoc(
            doc_id="METRIC_AOV",
            doc_type="metric_glossary",
            title="指标口径：客单价 (AOV / Average Order Value)",
            content=(
                "【强制口径】客单价 AOV = SUM(net_gmv) / NULLIF(COUNT(DISTINCT order_id), 0)，"
                "仅统计 fact_orders 中 order_status IN ('completed', 'paid') 的有效订单，切勿用 AVG(gross_amount) 或含取消/退款单。"
            ),
            tags=["客单价", "AOV", "net_gmv", "order_id", "order_status", "fact_orders"],
        ),
        KnowledgeDoc(
            doc_id="METRIC_CVR",
            doc_type="metric_glossary",
            title="指标口径：会话转化率、用户转化率与加购支付转化率 (CVR & Funnel)",
            content=(
                "【强制口径】基于 fact_sessions 计算：会话转化率 Session CVR = SUM(is_converted) * 1.0 / NULLIF(COUNT(*), 0)；"
                "用户转化率 User CVR = COUNT(DISTINCT CASE WHEN is_converted = 1 THEN user_id END) * 1.0 / NULLIF(COUNT(DISTINCT user_id), 0)；"
                "加购到支付转化率 Cart-to-Pay = SUM(is_converted) * 1.0 / NULLIF(SUM(cart_add_cnt), 0)。"
                "漏斗字段顺序：exposed_cnt -> clicked_cnt -> pdp_view_cnt -> cart_add_cnt -> is_converted。"
            ),
            tags=["转化率", "CVR", "漏斗", "加购", "is_converted", "cart_add_cnt", "fact_sessions"],
        ),
        KnowledgeDoc(
            doc_id="METRIC_REFUND_RATE",
            doc_type="metric_glossary",
            title="指标口径：退款率 (Refund Rate)",
            content=(
                "【强制口径】退款率分母必须是「已支付订单数」（必须排除未支付 cancelled 订单）："
                "SUM(CASE WHEN order_status = 'refunded' THEN 1 ELSE 0 END) * 1.0 / "
                "NULLIF(SUM(CASE WHEN order_status != 'cancelled' THEN 1 ELSE 0 END), 0)。"
                "切勿以全部订单 COUNT(*) 为分母。"
            ),
            tags=["退款率", "refunded", "cancelled", "order_status", "fact_orders"],
        ),
        KnowledgeDoc(
            doc_id="METRIC_GROSS_MARGIN",
            doc_type="metric_glossary",
            title="指标口径：实际成交毛利额与毛利率 (Realized Gross Margin)",
            content=(
                "【强制口径】实际成交毛利率必须由 fact_orders 关联 fact_order_items 计算，且过滤 o.order_status IN ('completed', 'paid')："
                "毛利率 = SUM(oi.item_gmv - oi.item_cost) * 1.0 / NULLIF(SUM(oi.item_gmv), 0)。"
                "严禁直接平均 dim_products.gross_margin_rate（该字段为标价毛利，未扣除促销折扣补贴）。"
            ),
            tags=["毛利率", "毛利", "item_gmv", "item_cost", "fact_order_items", "折扣"],
        ),
        KnowledgeDoc(
            doc_id="METRIC_DISCOUNT_RATE",
            doc_type="metric_glossary",
            title="指标口径：平均折扣补贴率 (Discount / Subsidy Rate)",
            content=(
                "【强制口径】折扣补贴率 = SUM(discount_amount) * 1.0 / NULLIF(SUM(gross_amount), 0)，"
                "仅统计 fact_orders 中有效订单 order_status IN ('completed', 'paid')。"
            ),
            tags=["折扣率", "补贴率", "discount_amount", "gross_amount", "fact_orders"],
        ),
        KnowledgeDoc(
            doc_id="METRIC_LOGISTICS_DELAY",
            doc_type="metric_glossary",
            title="指标口径：履约延迟率、商详预计时效与客诉率 (Logistics SLA & ETA)",
            content=(
                "【强制口径】平台履约 SLA 为 48 小时：履约延迟率 = AVG(CASE WHEN shipping_delay_hours > 48 THEN 1.0 ELSE 0.0 END)，"
                "客诉率 = AVG(CAST(is_complaint AS DOUBLE))，均在 fact_orders 排除 cancelled 订单后计算。"
                "下单前商详页展示的承诺时效字段位于 fact_sessions.pdp_eta_days（预计送达天数）。"
            ),
            tags=["履约延迟", "延迟率", "shipping_delay_hours", "pdp_eta_days", "客诉率", "is_complaint", "SLA"],
        ),
        KnowledgeDoc(
            doc_id="METRIC_REPEAT_AND_FREQ",
            doc_type="metric_glossary",
            title="指标口径：人均购买频次与复购率 (Order Frequency & Repeat Rate)",
            content=(
                "【强制口径】人均购买频次 = COUNT(DISTINCT order_id) * 1.0 / NULLIF(COUNT(DISTINCT user_id), 0)，"
                "统计范围仅限 fact_orders 中 order_status IN ('completed', 'paid') 的有效订单。"
            ),
            tags=["购买频次", "复购率", "user_id", "order_id", "fact_orders"],
        ),
        KnowledgeDoc(
            doc_id="METRIC_GMV_DECOMP",
            doc_type="metric_glossary",
            title="指标口径：GMV 四因子拆解与辛普森悖论检验",
            content=(
                "【分析规范】GMV = UV × User_CVR × Order_Freq × AOV，应采用零残差 LMDI 或 Exact Shapley 分解贡献。"
                "当大盘转化率平稳或上涨但怀疑结构掩盖时，必须按 user_segment / channel 分层检验是否存在辛普森悖论"
                "（各细分人群全部下跌但高基线人群占比飙升拉高大盘均值）。"
            ),
            tags=["GMV拆解", "归因", "LMDI", "Shapley", "辛普森悖论", "UV", "CVR", "AOV"],
        ),
        KnowledgeDoc(
            doc_id="METRIC_TEMPORAL_CAUSALITY",
            doc_type="governance_rule",
            title="归因严谨性规范：区分「下单前因果机制」与「下单后伴随症状」",
            content=(
                "【时间因果红线】实际发货延迟（fact_orders.shipping_delay_hours）和售后客诉发生在用户下单之后，"
                "因此在逻辑上不能直接作为同一周内「下单前转化率(CVR)下滑」的直接原因，只能表述为「同期伴随的仓配履约恶化症状」"
                "（或驱动退款/客诉飙升的直接原因）。若要解释同周下单前 CVR 下滑，必须核查下单前用户可见指标，"
                "例如商详页承诺送达天数 fact_sessions.pdp_eta_days 是否显著拉长，或漏斗加购/支付环节是否异常。"
            ),
            tags=["时间因果", "pdp_eta_days", "shipping_delay_hours", "伴随症状", "归因", "CVR"],
        ),
        KnowledgeDoc(
            doc_id="GOV_SCOPE_BOUNDARY",
            doc_type="governance_rule",
            title="数据仓库覆盖边界与不可答拒答规范 (Data Scope & Abstention Policy)",
            content=(
                "【严禁编造红线】仅可基于当前数据库物理表中实际存在的表和字段回答业务问题（本站内数仓共 6 张表："
                "dim_users, dim_products, dim_campaigns, fact_sessions, fact_orders, fact_order_items）。"
                "若用户询问的核心指标或业务实体在物理表中完全不存在（例如站外第三方媒体投放花费、外部竞争对手价格、"
                "企业内部人事/薪酬数据或未建表的仓库实时余量），必须直接拒答并说明缺失字段，严禁编造表名或估算数字。"
                "反之，凡站内表字段可直接支撑的合法需求（如站内渠道成交、站内活动预算 budget_rmb、商品标价 unit_price、履约延迟），"
                "必须正常生成只读 SQL 作答，不得误拒。"
            ),
            tags=["边界", "拒答", "数据覆盖", "物理表", "不可答", "防误拒"],
        ),
        KnowledgeDoc(
            doc_id="CALENDAR_WEEKS",
            doc_type="governance_rule",
            title="业务时间周期定义：week_num 与自然周对照表",
            content=(
                "【时间基准】数仓涵盖 2026-08-31 至 2026-12-20 共 16 个完整自然周（week_num 整数 1..16）。"
                "当前分析基准日为 2026-12-22：「上周/最新一周」为 week_num = 16 (12/14-12/20)，"
                "环比基期为 week_num = 15 (12/07-12/13)。第14周(11/30-12/06)、第13周(11/23-11/29)、"
                "第12周(11/16-11/22)、第11周(11/09-11/15)、第10周(11/02-11/08)、第9周(10/26-11/01)。"
            ),
            tags=["上周", "week_num", "环比", "时间", "日期", "自然周"],
        ),
        # ---- 2. TABLE SCHEMAS (6 docs) ----
        KnowledgeDoc(
            doc_id="SCHEMA_FACT_ORDERS",
            doc_type="table_schema",
            title="表结构：fact_orders (订单事实表)",
            content=(
                "表名: fact_orders | 主键: order_id\n"
                "字段: order_id, order_date, week_num (1..16), user_id, region ('华东','华南','华北','西南','华中'), "
                "user_segment ('新客','普通老客','高价值老客','沉睡召回客'), "
                "channel ('信息流广告','搜索广告','自然流量','社交裂变','直播带货'), "
                "device ('iOS','Android','小程序'), order_status ('completed','paid','cancelled','refunded'), "
                "gross_amount, discount_amount, net_gmv, shipping_delay_hours, is_complaint (0/1)。"
            ),
            tags=["fact_orders", "schema", "order_status", "net_gmv", "region", "channel", "device"],
        ),
        KnowledgeDoc(
            doc_id="SCHEMA_FACT_ORDER_ITEMS",
            doc_type="table_schema",
            title="表结构：fact_order_items (订单商品明细表)",
            content=(
                "表名: fact_order_items | 主键: order_item_id | 关联键: order_id -> fact_orders, product_id -> dim_products\n"
                "字段: order_item_id, order_id, product_id, category ('智能家电','数码3C','美妆个护','服饰鞋包','食品生鲜'), "
                "merchant_id (M_HA_01..04, M_3C_01..04 等), qty, unit_price, item_gmv, item_cost。"
            ),
            tags=["fact_order_items", "schema", "category", "merchant_id", "item_gmv", "item_cost"],
        ),
        KnowledgeDoc(
            doc_id="SCHEMA_FACT_SESSIONS",
            doc_type="table_schema",
            title="表结构：fact_sessions (流量与漏斗会话表)",
            content=(
                "表名: fact_sessions | 主键: session_id\n"
                "字段: session_id, session_date, week_num (1..16), user_id, region, user_segment, channel, device, category, "
                "pdp_eta_days (商详页预计送达天数), exposed_cnt, clicked_cnt, pdp_view_cnt, cart_add_cnt, is_converted (0/1)。"
            ),
            tags=["fact_sessions", "schema", "pdp_eta_days", "CVR", "漏斗", "cart_add_cnt", "is_converted"],
        ),
        KnowledgeDoc(
            doc_id="SCHEMA_DIM_USERS",
            doc_type="table_schema",
            title="表结构：dim_users (用户维度表)",
            content=(
                "表名: dim_users | 主键: user_id\n"
                "字段: user_id, register_date, region, city_tier ('一线','新一线','二线','三线及以下'), "
                "user_segment, acquisition_channel。"
            ),
            tags=["dim_users", "schema", "city_tier", "register_date", "user_id"],
        ),
        KnowledgeDoc(
            doc_id="SCHEMA_DIM_PRODUCTS",
            doc_type="table_schema",
            title="表结构：dim_products (商品维度表)",
            content=(
                "表名: dim_products | 主键: product_id\n"
                "字段: product_id, sku_name, category, merchant_id, unit_price, unit_cost, gross_margin_rate。"
            ),
            tags=["dim_products", "schema", "sku_name", "category", "merchant_id"],
        ),
        KnowledgeDoc(
            doc_id="SCHEMA_DIM_CAMPAIGNS",
            doc_type="table_schema",
            title="表结构：dim_campaigns (站内活动维度表)",
            content=(
                "表名: dim_campaigns | 主键: campaign_id\n"
                "字段: campaign_id, campaign_name, channel, discount_type, budget_rmb, start_date, end_date。"
            ),
            tags=["dim_campaigns", "schema", "活动", "budget_rmb"],
        ),
        # ---- 3. Generic SQL patterns (no benchmark weeks or regions) ----
        KnowledgeDoc(
            doc_id="SQL_TEMPLATE_WOW_GENERIC",
            doc_type="sql_pattern",
            title="通用 SQL 模板：按维度对比相邻两周有效指标环比",
            content=(
                "通用写法（将 <dim_col>, <w_prev>, <w_curr> 替换为实际查询参数）：\n"
                "SELECT <dim_col>,\n"
                "  ROUND(SUM(CASE WHEN o.week_num = <w_prev> THEN oi.item_gmv ELSE 0 END), 2) AS gmv_prev,\n"
                "  ROUND(SUM(CASE WHEN o.week_num = <w_curr> THEN oi.item_gmv ELSE 0 END), 2) AS gmv_curr,\n"
                "  ROUND((SUM(CASE WHEN o.week_num = <w_curr> THEN oi.item_gmv ELSE 0 END) - "
                "SUM(CASE WHEN o.week_num = <w_prev> THEN oi.item_gmv ELSE 0 END)) * 100.0 / "
                "NULLIF(SUM(CASE WHEN o.week_num = <w_prev> THEN oi.item_gmv ELSE 0 END), 0), 2) AS wow_pct\n"
                "FROM fact_orders o JOIN fact_order_items oi ON o.order_id = oi.order_id\n"
                "WHERE o.order_status IN ('completed', 'paid') AND o.week_num IN (<w_prev>, <w_curr>)\n"
                "GROUP BY <dim_col> ORDER BY wow_pct ASC;"
            ),
            tags=["SQL模板", "环比", "GMV", "通用"],
        ),
        KnowledgeDoc(
            doc_id="SQL_TEMPLATE_FUNNEL_GENERIC",
            doc_type="sql_pattern",
            title="通用 SQL 模板：分维度转化漏斗与商详时效",
            content=(
                "通用写法（将 <dim_col>, <week> 替换为实际参数）：\n"
                "SELECT <dim_col>, COUNT(*) AS sessions, ROUND(AVG(pdp_eta_days), 2) AS avg_eta_days,\n"
                "  ROUND(SUM(is_converted) * 100.0 / NULLIF(SUM(cart_add_cnt), 0), 2) AS cart_to_pay_pct,\n"
                "  ROUND(SUM(is_converted) * 100.0 / NULLIF(COUNT(*), 0), 2) AS cvr_pct\n"
                "FROM fact_sessions WHERE week_num = <week> GROUP BY <dim_col>;"
            ),
            tags=["SQL模板", "漏斗", "CVR", "pdp_eta_days", "通用"],
        ),
        # ---- 4. REALISTIC ENTERPRISE DOMAIN SOP & GOVERNANCE DOCS (20+ docs -> realistic RAG corpus!) ----
        KnowledgeDoc("SOP_FIN_01", "domain_sop", "财务对账规范：权责发生制与收付实现制差异", "财务月结报表以订单 completed 签收时间确认收入，而周度业务快报采用 paid+completed 口径评估即时交易规模，两者存在约 3–5 天在途差异。", ["财务", "对账", "月结", "签收"]),
        KnowledgeDoc("SOP_FIN_02", "domain_sop", "财务费用归集：平台券与商家券分摊规则", "平台出资补贴计入营销费用科目，商家出资满减直接冲减商品成交价；fact_orders.discount_amount 为合并优惠金额，分析毛利时直接以 item_gmv - item_cost 衡量净毛利贡献。", ["财务", "平台券", "商家券", "分摊"]),
        KnowledgeDoc("SOP_FIN_03", "domain_sop", "税率与含税口径说明", "平台订单金额 net_gmv 与 item_gmv 均为含税成交价；品类间增值税率差异（生鲜9% vs 家电/3C 13%）仅在财务净利核算中调整，周度经营毛利分析统一采用含税毛利率。", ["税率", "增值税", "含税", "财务"]),
        KnowledgeDoc("SOP_SCM_01", "domain_sop", "供应链仓配分级：区域中心仓与前置仓 SLA", "一线及新一线城市常规采用区域中心仓次日达（承诺时效 1–2 天）；大家电品类依赖大件干线仓，若单一区域仓爆仓会首先在商详页触发预计送达天数 pdp_eta_days 自动拉长。", ["供应链", "中心仓", "大家电", "SLA"]),
        KnowledgeDoc("SOP_SCM_02", "domain_sop", "商家履约考核红黄牌机制", "单个商家单周退款率超过 15% 或履约延迟率超过 25% 将触发黄牌预警；超过 30% 触发红牌限流与批次质检抽查，需关联 fact_order_items.merchant_id 定位责任主体。", ["商家", "红黄牌", "质检", "merchant_id"]),
        KnowledgeDoc("SOP_SCM_03", "domain_sop", "退换货逆向物流成本估算", "逆向物流与二次质检成本约占退单金额的 8%–12%，其中数码3C与大家电品类逆向损耗率最高，因此监控退款率异动优先级高于短期流量波动。", ["逆向物流", "退换货", "损耗"]),
        KnowledgeDoc("SOP_MKT_01", "domain_sop", "站内营销渠道归因模型（Last-Click）", "fact_orders.channel 与 fact_sessions.channel 均采用 7 天窗口末次点击归因（Last-Click），其中自然流量包含直接打开App与品牌词搜索。", ["渠道归因", "Last-Click", "自然流量"]),
        KnowledgeDoc("SOP_MKT_02", "domain_sop", "大促活动透支效应与长尾监测", "双十一/双十二等满减大促后次周常伴随 5%–8% 的需求前置回落，归因分析需先通过历史同比或分品类对比排除普适性大促回落，再定位异常下跌切片。", ["大促", "透支效应", "双十二", "回落"]),
        KnowledgeDoc("SOP_MKT_03", "domain_sop", "社交裂变补贴的羊毛党识别指引", "社交裂变与高额直降活动容易吸引低客单价新客，表现为短期 GMV 与 UV 上涨但毛利率显著受挤压，需同时监控毛利率与次月留存护栏。", ["社交裂变", "羊毛党", "毛利率", "护栏"]),
        KnowledgeDoc("SOP_MKT_04", "domain_sop", "直播带货专场结构化影响说明", "直播专场常以低单价爆款引流并叠加主播专属券，容易拉低品类平均客单价（AOV）并推高折扣补贴率，分析 AOV 异动需拆解 SKU 结构迁移与折扣率变化。", ["直播带货", "引流款", "AOV", "结构迁移"]),
        KnowledgeDoc("SOP_CRM_01", "domain_sop", "用户生命周期分层标准（新客/老客/高价值/沉睡）", "新客指首单或注册90天内未复购用户；高价值老客指近12个月消费额位于前20%的活跃复购人群；沉睡召回客指超180天未活跃经触达回流的用户。", ["生命周期", "高价值老客", "沉睡召回客", "新客"]),
        KnowledgeDoc("SOP_CRM_02", "domain_sop", "会员日与积分翻倍活动对流量结构的影响", "会员日活动会定向拉升老客与高价值老客回访占比，可能造成整体转化率被高基线人群结构拉高，分析大盘指标时需防备辛普森悖论。", ["会员日", "流量结构", "高价值老客", "辛普森悖论"]),
        KnowledgeDoc("SOP_PRD_01", "domain_sop", "多端版本发布与埋点监控规范（iOS/Android/小程序）", "移动端分为 iOS、Android 与微信小程序三端；若某一端出现支付 SDK 或网关故障，通常表现为加购率平稳但加购到支付转化率（cart_to_pay）断崖下跌。", ["版本发布", "小程序", "支付SDK", "加购"]),
        KnowledgeDoc("SOP_PRD_02", "domain_sop", "商详页改版与转化率护栏指标体系", "商详页迭代核心观测指标（OEC）为商详到加购率与 Session CVR，护栏指标包括页面首屏加载时长、承诺送达时效展示准确率与取消单率。", ["商详页", "OEC", "护栏指标"]),
        KnowledgeDoc("SOP_GOV_01", "governance_rule", "数据质量监控：异常值、重复单与状态流转规则", "fact_orders 中每笔订单仅对应唯一最终状态（completed/paid/cancelled/refunded），严禁在未去重 JOIN fact_order_items 时对 fact_orders.net_gmv 直接求和（一对多会放大订单金额，品类聚合应使用 oi.item_gmv）。", ["数据质量", "一对多", "去重", "item_gmv"]),
        KnowledgeDoc("SOP_GOV_02", "governance_rule", "SQL 查询性能与只读安全规范", "所有自助分析与 AI Copilot 仅允许执行只读 SELECT / WITH CTE 查询，严禁执行任何 DDL/DML 语句；明细查询默认限制返回不超过 200 行以保护计算资源。", ["只读", "安全规范", "DDL", "DML", "LIMIT"]),
        KnowledgeDoc("SOP_GOV_03", "governance_rule", "统计显著性门控与误报控制规范", "周度经营异动归因严禁仅按绝对跌幅排序报出 Top-1 维度，必须经过留一相对变化 Z 检验（|Z|>=3.0）及 Benjamini-Hochberg FDR 校正（q<0.05），防止在正常波动周产生虚假归因。", ["显著性", "Z检验", "FDR", "误报控制", "归因"]),
        KnowledgeDoc("SOP_CAT_01", "domain_sop", "品类经营特征：智能家电与数码3C", "智能家电与数码3C属于高客单（400–1400元）、低频、强履约时效敏感品类，商详承诺时效与物流口碑对转化率影响极大。", ["智能家电", "数码3C", "高客单", "时效敏感"]),
        KnowledgeDoc("SOP_CAT_02", "domain_sop", "品类经营特征：美妆个护与服饰鞋包", "美妆个护与服饰鞋包毛利率高（42%–60%），但对大促折扣、直播间机制与退货尺码问题敏感，需兼顾成交额与退货率。", ["美妆个护", "服饰鞋包", "高毛利"]),
        KnowledgeDoc("SOP_CAT_03", "domain_sop", "品类经营特征：食品生鲜", "食品生鲜客单价低（65–195元）、复购频次高、毛利率偏薄（22%–31%），过度补贴极易导致单单毛利转负。", ["食品生鲜", "低客单", "高频", "补贴"]),
        KnowledgeDoc("SOP_GEO_01", "domain_sop", "五大区域市场划分：华东、华南、华北、西南、华中", "平台业务按五大地理大区（华东、华南、华北、西南、华中）归集区域仓配与经营报表，区域口径以 fact_orders.region 与 fact_sessions.region 为准，同比与环比分析应保证同一区域统计边界一致。", ["华东", "华南", "华北", "西南", "华中", "区域"]),
        KnowledgeDoc("SOP_INC_01", "domain_sop", "历史复盘案例索引：异常排查五步法", "标准异动排查流程：① 确认数据完整性与口径一致；② 检验总体波动统计显著性；③ GMV 四因子乘法拆解定位核心因子；④ 留一显著性门控多维下钻定位异常切片；⑤ 核实下单前/后时间因果并给出分层止损建议。", ["异动排查", "五步法", "SOP"]),
    ]


def inspect_live_schema(db_path) -> str:
    """Introspect any DuckDB database dynamically via SHOW TABLES + DESCRIBE (zero hardcoded schema)."""
    import duckdb

    con = duckdb.connect(str(db_path), read_only=True, config={"enable_external_access": "false"})
    try:
        tables = [r[0] for r in con.execute("SHOW TABLES;").fetchall()]
        lines = ["Live DuckDB Database Schema (introspected via SHOW TABLES / DESCRIBE):"]
        for tbl in tables:
            cols = con.execute(f"DESCRIBE {tbl};").fetchall()
            col_spec = ", ".join(f"{c[0]} ({c[1]})" for c in cols)
            n_rows = con.execute(f"SELECT COUNT(*) FROM {tbl};").fetchone()[0]
            lines.append(f"- {tbl} [{n_rows:,} rows]: {col_spec}")
        if "fact_orders" in tables:
            wk_bounds = con.execute("SELECT MIN(week_num), MAX(week_num) FROM fact_orders;").fetchone()
            if wk_bounds and wk_bounds[1] is not None:
                lines.append(
                    f"Calendar note: week_num ranges from {wk_bounds[0]} to {wk_bounds[1]}; "
                    f"'上周/最新一周' corresponds to week_num = {wk_bounds[1]}."
                )
        return "\n".join(lines)
    finally:
        con.close()


def get_raw_schema_only_prompt(db_path=None) -> str:
    """Live raw table/column DDL without business metric glossary — used for Baseline Config A
    and generic unseen DuckDB databases (e.g., Olist)."""
    if db_path is not None:
        return inspect_live_schema(db_path)
    return (
        "Tables in DuckDB:\n"
        "- dim_users(user_id, register_date, region, city_tier, user_segment, acquisition_channel)\n"
        "- dim_products(product_id, sku_name, category, merchant_id, unit_price, unit_cost, gross_margin_rate)\n"
        "- dim_campaigns(campaign_id, campaign_name, channel, discount_type, budget_rmb, start_date, end_date)\n"
        "- fact_sessions(session_id, session_date, week_num, user_id, region, user_segment, channel, device, category, pdp_eta_days, exposed_cnt, clicked_cnt, pdp_view_cnt, cart_add_cnt, is_converted)\n"
        "- fact_orders(order_id, order_date, week_num, user_id, region, user_segment, channel, device, order_status, gross_amount, discount_amount, net_gmv, shipping_delay_hours, is_complaint)\n"
        "- fact_order_items(order_item_id, order_id, product_id, category, merchant_id, qty, unit_price, item_gmv, item_cost)\n"
    )
