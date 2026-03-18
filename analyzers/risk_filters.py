# -*- coding: utf-8 -*-
"""
analyzers/risk_filter.py

作用：
1. 风险否决与风险标签识别（在打分前/后进行过滤或提示）
2. 当前实现：
   - ST 风险识别
   - 趋势走坏（中期弱势）
   - 量能不足（缩量下跌）
   - 技术过热（J值/RSI过高）
   - 估值过高
   - 量价异常（复用 volume_price 结果）
3. 输出：
   - veto: 是否一票否决（建议直接回避）
   - veto_reason: 否决原因（若有）
   - risk_tags: 风险标签列表（用于展示）
   - score_adjust: 对综合评分的修正（轻度风险加减分）

说明：
- 这里不做“最终打分”，只做“过滤 + 标注 + 轻度修正”
- 后续可扩展：
  - 公告风险（减持、解禁、立案等）
  - 财务风险（亏损、现金流异常、商誉）
  - 行业风险（政策打压）
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import pandas as pd

from utils.helpers import safe_float, is_st_stock
from analyzers.volume_price import analyze_volume_price


def apply_risk_filter(
    symbol: str,
    name: str,
    df: pd.DataFrame,
    spot: Dict,
    short_score: float = 0.0,
    long_score: float = 0.0,
) -> Tuple[bool, str, List[str], int]:
    """
    风险过滤主函数

    返回：
        veto: 是否一票否决
        veto_reason: 否决原因
        risk_tags: 风险标签
        score_adjust: 对综合评分的修正值
    """

    veto = False
    veto_reason = ""
    risk_tags: List[str] = []
    score_adjust = 0

    if df is None or len(df) < 3:
        return True, "数据不足，无法评估风险", ["数据不足"], -20

    last = df.iloc[-1]
    prev = df.iloc[-2]

    close = safe_float(last.get("close"))
    prev_close = safe_float(prev.get("close"))

    ma20 = safe_float(last.get("MA20"))
    ma60 = safe_float(last.get("MA60"))

    j = safe_float(last.get("J"))
    rsi14 = safe_float(last.get("RSI14"))

    volume = safe_float(last.get("volume"))
    vma5 = safe_float(last.get("VMA5"))

    pe_dynamic = spot.get("市盈率_动态")

    # ===== 1. ST 一票否决 =====
    if is_st_stock(name):
        veto = True
        veto_reason = "ST标的：基本面与交易风险较高"
        risk_tags.append("ST风险")
        return veto, veto_reason, risk_tags, -50

    # ===== 2. 中期趋势破坏（强否决项）=====
    if ma20 and ma60 and close:
        if close < ma20 < ma60:
            risk_tags.append("中期弱势")
            score_adjust -= 10

            # 若短线也弱，直接否决
            if short_score < 0:
                veto = True
                veto_reason = "趋势走坏（MA20下穿MA60且价格在下方）"
                return veto, veto_reason, risk_tags, score_adjust

    # ===== 3. 技术过热 =====
    if j and j > 95:
        risk_tags.append("短线过热")
        score_adjust -= 6

    if rsi14 and rsi14 > 75:
        risk_tags.append("RSI超买")
        score_adjust -= 6

    # ===== 4. 量能不足 =====
    if volume and vma5 and prev_close:
        if volume < vma5 and close < prev_close:
            risk_tags.append("量能不足")
            score_adjust -= 5

    # ===== 5. 估值风险 =====
    if pe_dynamic is not None:
        try:
            pe = float(pe_dynamic)
            if pe > 40:
                risk_tags.append("估值偏高")
                score_adjust -= 6
        except Exception:
            pass

    # ===== 6. 量价异常（复用模块）=====
    vp_warnings, vp_adjust = analyze_volume_price(df, spot)

    for w in vp_warnings:
        if "滞涨" in w or "出货" in w:
            risk_tags.append("资金分歧/出货迹象")

    score_adjust += int(vp_adjust * 0.6)  # 风险层只部分继承影响

    # ===== 7. 极端风险组合（组合否决）=====
    # 情况：放量下跌 + 趋势向下
    if any("放量下跌" in w for w in vp_warnings) and ma20 and close and close < ma20:
        veto = True
        veto_reason = "放量下跌且跌破中期均线，风险较高"
        return veto, veto_reason, risk_tags, score_adjust

    # 情况：放量长阴 + RSI高位（可能见顶）
    if any("放量长阴" in w for w in vp_warnings) and rsi14 and rsi14 > 65:
        veto = True
        veto_reason = "高位放量长阴，疑似阶段性见顶"
        return veto, veto_reason, risk_tags, score_adjust

    # ===== 默认不否决 =====
    if not risk_tags:
        risk_tags.append("风险可控")

    return veto, veto_reason, risk_tags, score_adjust


if __name__ == "__main__":
    from data.fetch_kline import get_kline
    from indicators.technicals import add_technicals
    from data.fetch_spot import get_spot_metrics

    symbol = "600309"
    name = "万华化学"

    df = get_kline(symbol)
    df = add_technicals(df)
    spot = get_spot_metrics(symbol)

    veto, reason, tags, adj = apply_risk_filter(
        symbol=symbol,
        name=name,
        df=df,
        spot=spot,
        short_score=20,
        long_score=10,
    )

    print("是否否决:", veto)
    print("否决原因:", reason)
    print("风险标签:", tags)
    print("评分修正:", adj)