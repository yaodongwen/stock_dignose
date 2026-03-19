# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import Dict

import pandas as pd

from data.fetch_spot import fetch_spot_dataframe


def get_market_context() -> Dict:
    df = fetch_spot_dataframe()
    if df is None or df.empty or "涨跌幅" not in df.columns:
        return {
            "状态": "未知",
            "备注": "未拿到实时市场宽度，按中性环境处理",
            "短线修正": 0,
            "买入门槛修正": 0,
        }

    tmp = df.copy()
    tmp["涨跌幅"] = pd.to_numeric(tmp["涨跌幅"], errors="coerce")
    tmp = tmp.dropna(subset=["涨跌幅"])
    if tmp.empty:
        return {
            "状态": "未知",
            "备注": "市场宽度为空，按中性环境处理",
            "短线修正": 0,
            "买入门槛修正": 0,
        }

    median_change = float(tmp["涨跌幅"].median())
    advance_ratio = float((tmp["涨跌幅"] > 0).mean())
    strong_ratio = float((tmp["涨跌幅"] > 2).mean())
    weak_ratio = float((tmp["涨跌幅"] < -2).mean())

    if median_change <= -0.8 or advance_ratio < 0.38 or weak_ratio > 0.2:
        status = "偏弱"
        note = "市场偏弱，超短线只做更低位、更抗跌的标的"
        short_adj = -8
        buy_threshold_adj = 6
    elif median_change >= 0.8 and advance_ratio > 0.58 and strong_ratio > 0.12:
        status = "偏强"
        note = "市场偏强，可适度放宽超短线试错条件"
        short_adj = 3
        buy_threshold_adj = -2
    else:
        status = "中性"
        note = "市场中性，优先低位且不过热的机会"
        short_adj = 0
        buy_threshold_adj = 0

    return {
        "状态": status,
        "备注": note,
        "短线修正": short_adj,
        "买入门槛修正": buy_threshold_adj,
        "中位涨跌幅": round(median_change, 2),
        "上涨占比": round(advance_ratio * 100, 1),
        "强势占比": round(strong_ratio * 100, 1),
        "弱势占比": round(weak_ratio * 100, 1),
    }


def classify_weak_market_setup(
    market_context: Dict,
    current_price: float,
    ma5: float,
    ma10: float,
    ma20: float,
    ret10: float,
    rsi14: float,
    j: float,
    volume_ratio,
) -> Dict:
    if market_context.get("状态") != "偏弱":
        return {"类型": "", "分值": 0, "备注": ""}

    supports = [x for x in [ma5, ma10, ma20] if x and x > 0]
    nearest_support = min(supports, key=lambda x: abs(current_price - x)) if supports else current_price
    support_gap = (current_price - nearest_support) / nearest_support if nearest_support else 0
    low_absorb = (
        support_gap <= 0.015
        and -8 <= ret10 <= 3
        and rsi14 <= 55
        and j <= 35
        and (volume_ratio is None or volume_ratio <= 1.2)
    )
    continuation_risk = (
        current_price < ma10 * 0.995 if ma10 else False
    ) and (
        ret10 <= -8 or rsi14 < 35 or j < 15 or (volume_ratio is not None and volume_ratio > 1.5)
    )

    if low_absorb:
        return {
            "类型": "弱市低吸机会",
            "分值": 8,
            "备注": "指数偏弱，但个股缩量回踩支撑且未明显破位",
        }
    if continuation_risk:
        return {
            "类型": "弱市下跌中继",
            "分值": -10,
            "备注": "指数偏弱且个股仍在下破支撑，警惕继续补跌",
        }
    return {"类型": "", "分值": 0, "备注": ""}
