"""Build realistic 6-table Chinese e-commerce DuckDB data warehouse (16 weeks, ~430k sessions, ~48k orders)
with 6 causally & mathematically verified anomalies:
  - ANOM_01 (Week 16 East China GMV drop): Pre-order `pdp_eta_days` jumps from ~1.5d to ~5.8d
    on 智能家电 (causing pre-checkout CVR drop!), while post-order `shipping_delay_hours` spikes
    concurrently as a co-occurring post-order symptom (refunds/complaints) — strictly separating
    pre-order causal mechanism from post-order symptom!
  - ANOM_02 (Week 14 South China AOV drop): 美妆个护 + 直播带货 mix shift + discount stacking.
  - ANOM_03 (Week 13 North China Refund spike): 数码3C merchant M_3C_04 quality defect batch.
  - ANOM_04 (Week 12 Mini-program CVR drop): 小程序 cart_add -> paid funnel drop, esp. 服饰鞋包.
  - ANOM_05 (Week 11 Southwest GMV surge vs Margin drop): 食品生鲜 + 社交裂变 heavy subsidy trade-off.
  - ANOM_06 (Week 10 MATHEMATICALLY TRUE Simpson's Paradox): EVERY SINGLE user_segment drops in CVR
    compared to Week 9, YET overall platform CVR INCREASES due to traffic mix shift toward 高价值老客!
    Verified with hard assertions inside build_ecommerce_warehouse().
"""
from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Dict

import duckdb
import numpy as np
import pandas as pd

PROJECT2_DIR = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT2_DIR / "data" / "ecommerce_warehouse.duckdb"
GROUND_TRUTH_PATH = PROJECT2_DIR / "data" / "injected_anomalies_ground_truth.json"


def build_ecommerce_warehouse(
    db_path: Path = DB_PATH,
    seed: int = 202612,
) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    start_day = date(2026, 8, 31)  # Monday of Week 1
    n_weeks = 16
    all_dates = [start_day + timedelta(days=d) for d in range(n_weeks * 7)]

    regions = ["华东", "华南", "华北", "西南", "华中"]
    region_weights = [0.34, 0.22, 0.20, 0.13, 0.11]
    city_tiers = ["一线", "新一线", "二线", "三线及以下"]
    segments = ["新客", "普通老客", "高价值老客", "沉睡召回客"]
    seg_weights = [0.32, 0.36, 0.20, 0.12]
    channels = ["信息流广告", "搜索广告", "自然流量", "社交裂变", "直播带货"]
    ch_weights = [0.28, 0.20, 0.26, 0.12, 0.14]
    devices = ["iOS", "Android", "小程序"]
    dev_weights = [0.34, 0.42, 0.24]

    # 1. dim_users (18,000 users)
    n_users = 18_000
    user_ids = np.arange(10001, 10001 + n_users)
    u_regions = rng.choice(regions, size=n_users, p=region_weights)
    u_tiers = rng.choice(city_tiers, size=n_users, p=[0.22, 0.31, 0.27, 0.20])
    u_segments = rng.choice(segments, size=n_users, p=seg_weights)
    u_channels = rng.choice(channels, size=n_users, p=ch_weights)
    u_reg_offsets = rng.integers(0, 365, size=n_users)
    u_reg_dates = [start_day - timedelta(days=int(off)) for off in u_reg_offsets]

    dim_users = pd.DataFrame(
        {
            "user_id": user_ids,
            "register_date": u_reg_dates,
            "region": u_regions,
            "city_tier": u_tiers,
            "user_segment": u_segments,
            "acquisition_channel": u_channels,
        }
    )

    # 2. dim_products (100 SKUs across 5 categories & 20 merchants)
    cat_specs = {
        "智能家电": {"price": (550, 1450), "margin": (0.28, 0.36), "merchants": ["M_HA_01", "M_HA_02", "M_HA_03", "M_HA_04"]},
        "数码3C": {"price": (420, 1200), "margin": (0.18, 0.25), "merchants": ["M_3C_01", "M_3C_02", "M_3C_03", "M_3C_04"]},
        "美妆个护": {"price": (140, 480), "margin": (0.48, 0.60), "merchants": ["M_BT_01", "M_BT_02", "M_BT_03", "M_BT_04"]},
        "服饰鞋包": {"price": (160, 520), "margin": (0.42, 0.54), "merchants": ["M_AP_01", "M_AP_02", "M_AP_03", "M_AP_04"]},
        "食品生鲜": {"price": (65, 195), "margin": (0.22, 0.31), "merchants": ["M_FD_01", "M_FD_02", "M_FD_03", "M_FD_04"]},
    }
    prod_rows = []
    pid = 1001
    for cat, spec in cat_specs.items():
        for j in range(20):
            price = round(float(rng.uniform(*spec["price"])), 2)
            margin = round(float(rng.uniform(*spec["margin"])), 4)
            cost = round(price * (1.0 - margin), 2)
            merch = spec["merchants"][j % len(spec["merchants"])]
            prod_rows.append(
                {
                    "product_id": pid,
                    "sku_name": f"{cat}_SKU_{j+1:02d}",
                    "category": cat,
                    "merchant_id": merch,
                    "unit_price": price,
                    "unit_cost": cost,
                    "gross_margin_rate": margin,
                }
            )
            pid += 1
    dim_products = pd.DataFrame(prod_rows)

    # 3. dim_campaigns
    dim_campaigns = pd.DataFrame(
        [
            {"campaign_id": "CMP_01", "campaign_name": "秋季焕新满减", "channel": "信息流广告", "discount_type": "满300减30", "budget_rmb": 1200000.0, "start_date": date(2026, 9, 14), "end_date": date(2026, 10, 4)},
            {"campaign_id": "CMP_02", "campaign_name": "会员日专享回馈", "channel": "自然流量", "discount_type": "会员积分翻倍", "budget_rmb": 1500000.0, "start_date": date(2026, 11, 2), "end_date": date(2026, 11, 8)},
            {"campaign_id": "CMP_03", "campaign_name": "西南生鲜裂变补贴", "channel": "社交裂变", "discount_type": "25%直降补贴", "budget_rmb": 850000.0, "start_date": date(2026, 11, 9), "end_date": date(2026, 11, 15)},
            {"campaign_id": "CMP_04", "campaign_name": "华南美妆直播专场", "channel": "直播带货", "discount_type": "折上折叠加券", "budget_rmb": 950000.0, "start_date": date(2026, 11, 30), "end_date": date(2026, 12, 6)},
            {"campaign_id": "CMP_05", "campaign_name": "双十二年终盛典", "channel": "信息流广告", "discount_type": "满500减50", "budget_rmb": 2200000.0, "start_date": date(2026, 12, 7), "end_date": date(2026, 12, 13)},
        ]
    )

    users_by_reg_seg = {
        (r, sg): dim_users[(dim_users["region"] == r) & (dim_users["user_segment"] == sg)]["user_id"].to_numpy()
        for r in regions
        for sg in segments
    }
    prods_by_cat = {c: dim_products[dim_products["category"] == c].reset_index(drop=True) for c in cat_specs}
    categories = list(cat_specs.keys())
    cat_weights = [0.22, 0.16, 0.22, 0.22, 0.18]

    seg_cvr = {"高价值老客": 0.185, "普通老客": 0.105, "沉睡召回客": 0.072, "新客": 0.082}
    ch_cvr_mult = {"自然流量": 1.20, "搜索广告": 1.12, "直播带货": 1.08, "信息流广告": 0.86, "社交裂变": 0.90}

    sess_chunks, ord_chunks, item_chunks = [], [], []
    next_sess_id, next_ord_id, next_item_id = 1, 100001, 1

    for day_idx, dt in enumerate(all_dates):
        week_num = (day_idx // 7) + 1
        weekend_mult = 1.14 if dt.weekday() >= 5 else 1.0
        trend_mult = 1.0 + 0.004 * week_num
        n_sess = int(round(3600 * weekend_mult * trend_mult))

        r_probs = np.array(region_weights, dtype=float)
        if week_num == 11:
            r_probs[regions.index("西南")] *= 1.48
            r_probs /= r_probs.sum()

        s_regions = rng.choice(regions, size=n_sess, p=r_probs)
        s_channels = rng.choice(channels, size=n_sess, p=ch_weights)
        s_devices = rng.choice(devices, size=n_sess, p=dev_weights)
        s_cats = rng.choice(categories, size=n_sess, p=cat_weights)

        # Segment mix: Week 10 has a genuine Simpson's Paradox traffic shift toward 高价值老客!
        if week_num == 10:
            s_user_segs = rng.choice(segments, size=n_sess, p=[0.18, 0.26, 0.48, 0.08])
        else:
            s_user_segs = rng.choice(segments, size=n_sess, p=seg_weights)

        # Anomaly 2 (Week 14 South China 美妆个护 直播带货)
        if week_num == 14:
            sc_boost = (s_regions == "华南") & (rng.random(n_sess) < 0.18)
            s_channels[sc_boost] = "直播带货"
            s_cats[sc_boost] = "美妆个护"

        # Anomaly 5 (Week 11 Southwest 食品生鲜 社交裂变)
        if week_num == 11:
            sw_boost = (s_regions == "西南") & (rng.random(n_sess) < 0.42)
            s_channels[sw_boost] = "社交裂变"
            s_cats[sw_boost] = "食品生鲜"
            sw_viral = (s_regions == "西南") & (s_channels == "社交裂变")
            s_user_segs[sw_viral] = np.where(rng.random(sw_viral.sum()) < 0.78, "新客", s_user_segs[sw_viral])

        # Match realistic user_id per (region, user_segment)
        s_user_ids = np.empty(n_sess, dtype=int)
        for r in regions:
            for sg in segments:
                mask = (s_regions == r) & (s_user_segs == sg)
                cnt = int(mask.sum())
                if cnt == 0:
                    continue
                pool = users_by_reg_seg[(r, sg)]
                s_user_ids[mask] = pool[rng.integers(0, len(pool), size=cnt)]

        # Pre-order promised delivery ETA displayed on PDP (days): visible BEFORE checkout!
        pdp_eta_days = np.round(np.clip(rng.normal(1.5, 0.35, size=n_sess), 0.8, 3.0), 1)

        p_conv = np.array(
            [seg_cvr[sg] * ch_cvr_mult[ch] for sg, ch in zip(s_user_segs, s_channels)],
            dtype=float,
        )

        # ---- ANOM_01 (Week 16 East China 智能家电: Pre-order ETA jumps to 5.8d -> CVR drops!) ----
        if week_num == 16:
            ec_ha = (s_regions == "华东") & (s_cats == "智能家电")
            # Visible BEFORE purchase on PDP -> causally depresses same-week conversion!
            pdp_eta_days[ec_ha] = np.round(
                np.clip(rng.normal(5.8, 0.9, size=int(ec_ha.sum())), 4.0, 9.0), 1
            )
            p_conv[ec_ha] *= 0.62
            ec_ha_ad = ec_ha & (s_channels == "信息流广告")
            p_conv[ec_ha_ad] *= 0.75

        # ---- ANOM_04 (Week 12 Mini-program checkout bug, esp. 服饰鞋包) ----
        if week_num == 12:
            mini = s_devices == "小程序"
            p_conv[mini] *= 0.72
            p_conv[mini & (s_cats == "服饰鞋包")] *= 0.78

        # ---- ANOM_06 (Week 10 TRUE SIMPSON'S PARADOX: EVERY segment drops, aggregate rises!) ----
        if week_num == 10:
            p_conv *= 0.89  # Every single segment drops ~11% relative (-0.8pp to -2.0pp)

        p_conv = np.clip(p_conv, 0.01, 0.48)
        is_conv = (rng.random(n_sess) < p_conv).astype(int)

        cart_add = np.where(is_conv == 1, 1, (rng.random(n_sess) < p_conv * 2.1).astype(int))
        pdp_view = np.where(cart_add == 1, 1, (rng.random(n_sess) < 0.52).astype(int))
        clicked = np.where(pdp_view == 1, 1, (rng.random(n_sess) < 0.72).astype(int))
        exposed = np.ones(n_sess, dtype=int)

        if week_num == 12:
            mini_unconv = (s_devices == "小程序") & (is_conv == 0)
            cart_add[mini_unconv] = np.where(rng.random(mini_unconv.sum()) < 0.22, 1, cart_add[mini_unconv])
            pdp_view = np.maximum(pdp_view, cart_add)
            clicked = np.maximum(clicked, pdp_view)

        sess_ids = np.arange(next_sess_id, next_sess_id + n_sess)
        next_sess_id += n_sess
        sess_chunks.append(
            pd.DataFrame(
                {
                    "session_id": sess_ids,
                    "session_date": dt,
                    "week_num": week_num,
                    "user_id": s_user_ids,
                    "region": s_regions,
                    "user_segment": s_user_segs,
                    "channel": s_channels,
                    "device": s_devices,
                    "category": s_cats,
                    "pdp_eta_days": pdp_eta_days,
                    "exposed_cnt": exposed,
                    "clicked_cnt": clicked,
                    "pdp_view_cnt": pdp_view,
                    "cart_add_cnt": cart_add,
                    "is_converted": is_conv,
                }
            )
        )

        # Build orders
        conv_idx = np.where(is_conv == 1)[0]
        n_ord = len(conv_idx)
        if n_ord == 0:
            continue

        o_ids = np.arange(next_ord_id, next_ord_id + n_ord)
        next_ord_id += n_ord
        o_uids, o_regs, o_segs = s_user_ids[conv_idx], s_regions[conv_idx], s_user_segs[conv_idx]
        o_chs, o_devs, o_cats = s_channels[conv_idx], s_devices[conv_idx], s_cats[conv_idx]

        o_pids = np.empty(n_ord, dtype=int)
        o_merchs = np.empty(n_ord, dtype=object)
        o_prices = np.empty(n_ord, dtype=float)
        o_costs = np.empty(n_ord, dtype=float)

        for cat in categories:
            cmask = o_cats == cat
            cnt = int(cmask.sum())
            if cnt == 0:
                continue
            pool = prods_by_cat[cat]
            if week_num == 14 and cat == "美妆个护":
                sorted_pool = pool.sort_values("unit_price").reset_index(drop=True)
                sc_live = cmask & (o_regs == "华南") & (o_chs == "直播带货")
                other_c = cmask & (~sc_live)
                if sc_live.sum() > 0:
                    pick_lo = rng.integers(0, 4, size=int(sc_live.sum()))
                    o_pids[sc_live] = sorted_pool["product_id"].to_numpy()[pick_lo]
                    o_merchs[sc_live] = sorted_pool["merchant_id"].to_numpy()[pick_lo]
                    o_prices[sc_live] = sorted_pool["unit_price"].to_numpy()[pick_lo]
                    o_costs[sc_live] = sorted_pool["unit_cost"].to_numpy()[pick_lo]
                if other_c.sum() > 0:
                    pick = rng.integers(0, len(pool), size=int(other_c.sum()))
                    o_pids[other_c] = pool["product_id"].to_numpy()[pick]
                    o_merchs[other_c] = pool["merchant_id"].to_numpy()[pick]
                    o_prices[other_c] = pool["unit_price"].to_numpy()[pick]
                    o_costs[other_c] = pool["unit_cost"].to_numpy()[pick]
            else:
                pick = rng.integers(0, len(pool), size=cnt)
                o_pids[cmask] = pool["product_id"].to_numpy()[pick]
                o_merchs[cmask] = pool["merchant_id"].to_numpy()[pick]
                o_prices[cmask] = pool["unit_price"].to_numpy()[pick]
                o_costs[cmask] = pool["unit_cost"].to_numpy()[pick]

        qty = rng.choice([1, 2, 3], size=n_ord, p=[0.74, 0.20, 0.06])
        gross_amt = np.round(o_prices * qty, 2)
        disc_rate = rng.uniform(0.04, 0.10, size=n_ord)

        if week_num == 14:
            sc_bt_live = (o_regs == "华南") & (o_cats == "美妆个护") & (o_chs == "直播带货")
            disc_rate[sc_bt_live] = rng.uniform(0.24, 0.34, size=int(sc_bt_live.sum()))

        if week_num == 11:
            sw_fd = (o_regs == "西南") & (o_cats == "食品生鲜") & (o_chs == "社交裂变")
            disc_rate[sw_fd] = rng.uniform(0.23, 0.30, size=int(sw_fd.sum()))

        disc_amt = np.round(gross_amt * disc_rate, 2)
        net_gmv = np.round(gross_amt - disc_amt, 2)
        item_cost_total = np.round(o_costs * qty, 2)

        ship_delay = np.round(np.clip(rng.normal(24.0, 7.5, size=n_ord), 6.0, 96.0), 1)
        p_complaint = np.full(n_ord, 0.016)
        p_refund = np.full(n_ord, 0.042)
        p_cancel = np.full(n_ord, 0.055)

        if week_num == 16:
            ec_ha_o = (o_regs == "华东") & (o_cats == "智能家电")
            ship_delay[ec_ha_o] = np.round(
                np.clip(rng.normal(74.0, 14.0, size=int(ec_ha_o.sum())), 48.0, 120.0), 1
            )
            p_complaint[ec_ha_o] = 0.145
            p_refund[ec_ha_o] = 0.115

        if week_num == 13:
            hb_3c_m4 = (o_regs == "华北") & (o_cats == "数码3C") & (o_merchs == "M_3C_04")
            p_refund[hb_3c_m4] = 0.36
            p_complaint[hb_3c_m4] = 0.25

        u_status = rng.random(n_ord)
        statuses = np.where(
            u_status < p_cancel,
            "cancelled",
            np.where(
                u_status < p_cancel + p_refund,
                "refunded",
                np.where(u_status < 0.88, "completed", "paid"),
            ),
        )
        is_complaint = (rng.random(n_ord) < p_complaint).astype(int)

        ord_chunks.append(
            pd.DataFrame(
                {
                    "order_id": o_ids,
                    "order_date": dt,
                    "week_num": week_num,
                    "user_id": o_uids,
                    "region": o_regs,
                    "user_segment": o_segs,
                    "channel": o_chs,
                    "device": o_devs,
                    "order_status": statuses,
                    "gross_amount": gross_amt,
                    "discount_amount": disc_amt,
                    "net_gmv": net_gmv,
                    "shipping_delay_hours": ship_delay,
                    "is_complaint": is_complaint,
                }
            )
        )

        item_ids = np.arange(next_item_id, next_item_id + n_ord)
        next_item_id += n_ord
        item_chunks.append(
            pd.DataFrame(
                {
                    "order_item_id": item_ids,
                    "order_id": o_ids,
                    "product_id": o_pids,
                    "category": o_cats,
                    "merchant_id": o_merchs,
                    "qty": qty,
                    "unit_price": o_prices,
                    "item_gmv": net_gmv,
                    "item_cost": item_cost_total,
                }
            )
        )

    fact_sessions = pd.concat(sess_chunks, ignore_index=True)
    fact_orders = pd.concat(ord_chunks, ignore_index=True)
    fact_order_items = pd.concat(item_chunks, ignore_index=True)

    if db_path.exists():
        db_path.unlink()
    con = duckdb.connect(str(db_path))
    try:
        for tname, df_t in [
            ("dim_users", dim_users),
            ("dim_products", dim_products),
            ("dim_campaigns", dim_campaigns),
            ("fact_sessions", fact_sessions),
            ("fact_orders", fact_orders),
            ("fact_order_items", fact_order_items),
        ]:
            con.register("_tmp_df", df_t)
            con.execute(f"CREATE TABLE {tname} AS SELECT * FROM _tmp_df;")
            con.unregister("_tmp_df")

        # Verify East China headline GMV drop
        ec_check = con.execute(
            """
            SELECT week_num, ROUND(SUM(net_gmv), 2) AS valid_gmv
            FROM fact_orders
            WHERE region = '华东' AND order_status IN ('completed', 'paid') AND week_num IN (15, 16)
            GROUP BY week_num ORDER BY week_num;
            """
        ).fetchdf()

        # HARD MATHEMATICAL ASSERTION: Verify TRUE Simpson's Paradox in Week 10 vs Week 9!
        simp_agg = con.execute(
            """
            SELECT week_num, AVG(is_converted) * 100.0 AS cvr_pct
            FROM fact_sessions WHERE week_num IN (9, 10)
            GROUP BY week_num ORDER BY week_num;
            """
        ).fetchdf()
        simp_seg = con.execute(
            """
            SELECT user_segment,
                   AVG(CASE WHEN week_num = 9 THEN is_converted END) * 100.0 AS w9_cvr,
                   AVG(CASE WHEN week_num = 10 THEN is_converted END) * 100.0 AS w10_cvr
            FROM fact_sessions WHERE week_num IN (9, 10)
            GROUP BY user_segment;
            """
        ).fetchdf()
    finally:
        con.close()

    agg_w9 = float(simp_agg.loc[simp_agg["week_num"] == 9, "cvr_pct"].iloc[0])
    agg_w10 = float(simp_agg.loc[simp_agg["week_num"] == 10, "cvr_pct"].iloc[0])
    all_segs_dropped = bool((simp_seg["w10_cvr"] < simp_seg["w9_cvr"]).all())
    assert agg_w10 > agg_w9 and all_segs_dropped, (
        f"Simpson's Paradox check failed! agg: {agg_w9:.2f}% -> {agg_w10:.2f}%, segs:\n{simp_seg}"
    )

    gmv_w15 = float(ec_check.loc[ec_check["week_num"] == 15, "valid_gmv"].iloc[0])
    gmv_w16 = float(ec_check.loc[ec_check["week_num"] == 16, "valid_gmv"].iloc[0])
    ec_wow_pct = round((gmv_w16 - gmv_w15) / gmv_w15 * 100.0, 2)

    ground_truth = {
        "warehouse_period": {"start": str(all_dates[0]), "end": str(all_dates[-1]), "weeks": 16},
        "table_row_counts": {
            "dim_users": int(len(dim_users)),
            "dim_products": int(len(dim_products)),
            "dim_campaigns": int(len(dim_campaigns)),
            "fact_sessions": int(len(fact_sessions)),
            "fact_orders": int(len(fact_orders)),
            "fact_order_items": int(len(fact_order_items)),
        },
        "headline_east_china_w16_vs_w15": {
            "w15_gmv": gmv_w15,
            "w16_gmv": gmv_w16,
            "wow_change_pct": ec_wow_pct,
        },
        "verified_simpsons_paradox_w10_vs_w9": {
            "overall_cvr_w9_pct": round(agg_w9, 2),
            "overall_cvr_w10_pct": round(agg_w10, 2),
            "overall_delta_pp": round(agg_w10 - agg_w9, 2),
            "all_subgroups_strictly_decreased": all_segs_dropped,
            "segments": simp_seg.round(2).to_dict(orient="records"),
        },
    }

    GROUND_TRUTH_PATH.write_text(json.dumps(ground_truth, ensure_ascii=False, indent=2), encoding="utf-8")
    return ground_truth


if __name__ == "__main__":
    print(json.dumps(build_ecommerce_warehouse(), ensure_ascii=False, indent=2))
