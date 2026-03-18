# -*- coding: utf-8 -*-
"""
analyzers/volume_price.py

作用：
1. 分析量价关系
2. 识别关键交易信号（巨量、缩量、滞涨等）
3. 输出：
   - 预警信号列表
   - 对短线评分的修正值
"""

from __future__ import annotations

from typing import List, Tuple, Dict

import pandas as pd

from utils.helpers import safe_float, pct_change, ratio


def analyze_volume_price(df: pd.DataFrame, spot: Dict) -> Tuple[List[str], int]:
    """
    量价分析主函数

    返回：
        warnings_list: 预警/信号列表
        score_adjust: 对短线评分的修正值
    """

    if df is None or len(df) < 3:
        return [], 0

    last = df.iloc[-1]
    prev = df.iloc[-2]

    close = safe_float(last.get("close"))
    prev_close = safe_float(prev.get("close"))
    open_ = safe_float(last.get("open"))
    high = safe_float(last.get("high"))
    low = safe_float(last.get("low"))

    volume = safe_float(last.get("volume"))
    vma5 = safe_float(last.get("VMA5"))
    atr = safe_float(last.get("ATR14"))

    # ===== 核心比值 =====
    ratio_vol = ratio(volume, vma5, default=1.0)
    price_change = pct_change(close, prev_close)

    body = abs(close - open_)
    upper_shadow = high - max(open_, close)

    volume_ratio = spot.get("量比")

    warnings_list: List[str] = []
    score_adjust = 0

    # ========= 巨量 =========
    if ratio_vol >= 2.2 or (volume_ratio is not None and volume_ratio >= 2.5):
        warnings_list.append("巨量波动：成交量显著放大，分歧加剧")
        score_adjust += 2

    # ========= 缩量 =========
    if ratio_vol <= 0.7:
        warnings_list.append("缩量运行：资金参与度较低")
        score_adjust -= 3

    # ========= 放量上涨 =========
    if price_change > 2 and ratio_vol > 1.5:
        warnings_list.append("放量上涨：上涨得到量能确认")
        score_adjust += 8

    # ========= 放量下跌 =========
    if price_change < -2 and ratio_vol > 1.5:
        warnings_list.append("放量下跌：抛压较重")
        score_adjust -= 10

    # ========= 放量滞涨（重点） =========
    if abs(price_change) < 1 and ratio_vol > 1.8:
        warnings_list.append("放量滞涨：上方抛压较大，警惕出货")
        score_adjust -= 8

    # ========= 缩量上涨 =========
    if price_change > 1 and ratio_vol < 0.85:
        warnings_list.append("缩量上涨：上涨力度存疑")
        score_adjust -= 2

    # ========= 缩量下跌 =========
    if price_change < -1 and ratio_vol < 0.85:
        warnings_list.append("缩量下跌：抛压有限，可能止跌")
        score_adjust += 1

    # ========= 长上影（出货信号） =========
    if atr > 0 and upper_shadow > 0.8 * atr and ratio_vol > 1.5:
        warnings_list.append("长上影放量：冲高回落，资金兑现")
        score_adjust -= 8

    # ========= 放量长阴 =========
    if price_change < -3 and body > 0.8 * atr and ratio_vol > 1.5:
        warnings_list.append("放量长阴：短线情绪明显转弱")
        score_adjust -= 10

    # ========= 放量长阳 =========
    if price_change > 3 and body > 0.8 * atr and ratio_vol > 1.5:
        warnings_list.append("放量长阳：趋势强化，但不宜追高")
        score_adjust += 6

    # ========= 量比提示 =========
    if volume_ratio is not None:
        if volume_ratio >= 2.5:
            warnings_list.append(f"量比{volume_ratio:.2f}：明显放量")
        elif volume_ratio <= 0.7:
            warnings_list.append(f"量比{volume_ratio:.2f}：明显缩量")

    return warnings_list, score_adjust


# ========== 单项信号（可扩展） ==========
def is_volume_spike(volume: float, vma: float) -> bool:
    return ratio(volume, vma) >= 2.0


def is_volume_shrink(volume: float, vma: float) -> bool:
    return ratio(volume, vma) <= 0.7


# ========== 测试 ==========
if __name__ == "__main__":
    from data.fetch_kline import get_kline
    from indicators.technicals import add_technicals
    from data.fetch_spot import get_spot_metrics

    symbol = "600309"

    df = get_kline(symbol)
    df = add_technicals(df)

    spot = get_spot_metrics(symbol)

    signals, score = analyze_volume_price(df, spot)

    print("信号：")
    for s in signals:
        print("-", s)

    print("评分修正：", score)