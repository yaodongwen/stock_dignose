# -*- coding: utf-8 -*-
"""
analyzers/valuation.py

作用：
1. 评估估值水平（动态PE / PB）
2. 评估股息率
3. 为长期持有模型提供估值与红利打分
4. 输出：
   - score: 长期模型估值维度得分
   - reasons: 估值与红利理由列表

说明：
- 这是朴素规则模型，不替代行业横向比较
- 后续可以继续扩展为：
  1. 行业分位估值
  2. 历史分位估值
  3. 分红连续性
"""

from __future__ import annotations

from typing import Optional, Tuple, List

from config import VALUATION_THRESHOLDS
from utils.helpers import safe_float


def evaluate_valuation_and_dividend(
    pe_dynamic: Optional[float],
    pb: Optional[float],
    dividend_yield: Optional[float],
    is_bank_like: bool = False,
) -> Tuple[int, List[str]]:
    """
    估值 + 股息综合评价

    参数：
        pe_dynamic: 动态市盈率
        pb: 市净率
        dividend_yield: 股息率（%）
        is_bank_like: 是否银行/类银行标的（预留参数，后续可扩展）

    返回：
        score: 综合得分
        reasons: 文字理由
    """

    score = 0
    reasons: List[str] = []

    pe_dynamic = safe_float(pe_dynamic, None)
    pb = safe_float(pb, None)
    dividend_yield = safe_float(dividend_yield, None)

    score += _score_pe(pe_dynamic, reasons, is_bank_like=is_bank_like)
    score += _score_pb(pb, reasons, is_bank_like=is_bank_like)
    score += _score_dividend(dividend_yield, reasons)

    return score, reasons


def _score_pe(pe_dynamic: Optional[float], reasons: List[str], is_bank_like: bool = False) -> int:
    """
    动态PE打分
    """

    if pe_dynamic is None:
        reasons.append("未获取到动态PE，估值维度暂不参与判断")
        return 0

    pe_low_1 = VALUATION_THRESHOLDS["pe_low_1"]
    pe_low_2 = VALUATION_THRESHOLDS["pe_low_2"]
    pe_mid = VALUATION_THRESHOLDS["pe_mid"]
    pe_high = VALUATION_THRESHOLDS["pe_high"]

    if pe_dynamic <= 0:
        reasons.append("动态PE为负或异常，盈利质量需谨慎")
        return -8

    if pe_dynamic < pe_low_1:
        reasons.append("动态PE较低，估值相对有吸引力")
        return 14

    if pe_dynamic < pe_low_2:
        reasons.append("动态PE处于合理偏低区间")
        return 10

    if pe_dynamic < pe_mid:
        reasons.append("动态PE处于中性区间")
        return 4

    if pe_dynamic < pe_high:
        reasons.append("动态PE偏高，长期回报空间受压")
        return -4

    reasons.append("动态PE较高，长期持有对业绩兑现要求较高")
    return -10


def _score_pb(pb: Optional[float], reasons: List[str], is_bank_like: bool = False) -> int:
    """
    PB打分
    """

    if pb is None:
        reasons.append("未获取到PB，资产定价维度暂不参与判断")
        return 0

    pb_low = VALUATION_THRESHOLDS["pb_low"]
    pb_mid = VALUATION_THRESHOLDS["pb_mid"]
    pb_high = VALUATION_THRESHOLDS["pb_high"]

    if pb <= 0:
        reasons.append("PB异常，需结合财务报表进一步核实")
        return -3

    if pb < pb_low:
        reasons.append("PB较低，安全边际相对更好")
        return 8

    if pb < pb_mid:
        reasons.append("PB处于可接受区间")
        return 3

    if pb > pb_high:
        reasons.append("PB较高，估值消化压力偏大")
        return -6

    reasons.append("PB处于中性偏高区间")
    return 0


def _score_dividend(dividend_yield: Optional[float], reasons: List[str]) -> int:
    """
    股息率打分
    """

    if dividend_yield is None:
        reasons.append("未获取到股息率，红利维度暂不参与判断")
        return 0

    div_high = VALUATION_THRESHOLDS["dividend_high"]
    div_mid = VALUATION_THRESHOLDS["dividend_mid"]
    div_low = VALUATION_THRESHOLDS["dividend_low"]

    if dividend_yield >= div_high:
        reasons.append("股息率较高，适合偏收息思路")
        return 16

    if dividend_yield >= div_mid:
        reasons.append("股息率尚可，对长期持有有一定支撑")
        return 10

    if dividend_yield >= div_low:
        reasons.append("存在一定股息收益")
        return 3

    reasons.append("股息率较低，对长期持有吸引力一般")
    return -2


def classify_valuation_style(
    pe_dynamic: Optional[float],
    pb: Optional[float],
    dividend_yield: Optional[float],
) -> str:
    """
    给股票做一个估值风格标签
    """

    pe_dynamic = safe_float(pe_dynamic, None)
    pb = safe_float(pb, None)
    dividend_yield = safe_float(dividend_yield, None)

    if dividend_yield is not None and dividend_yield >= VALUATION_THRESHOLDS["dividend_high"]:
        return "高股息型"

    if pe_dynamic is not None and pe_dynamic > VALUATION_THRESHOLDS["pe_high"]:
        return "高估值成长型"

    if pb is not None and pb < VALUATION_THRESHOLDS["pb_low"]:
        return "低PB价值型"

    if pe_dynamic is not None and pe_dynamic < VALUATION_THRESHOLDS["pe_low_2"]:
        return "低估值型"

    return "中性估值型"


if __name__ == "__main__":
    test_cases = [
        {"pe": 6.5, "pb": 0.9, "div": 6.2},
        {"pe": 18.0, "pb": 2.1, "div": 2.5},
        {"pe": 45.0, "pb": 6.8, "div": 0.5},
        {"pe": None, "pb": None, "div": None},
    ]

    for i, case in enumerate(test_cases, 1):
        score, reasons = evaluate_valuation_and_dividend(
            pe_dynamic=case["pe"],
            pb=case["pb"],
            dividend_yield=case["div"],
        )
        style = classify_valuation_style(
            pe_dynamic=case["pe"],
            pb=case["pb"],
            dividend_yield=case["div"],
        )

        print(f"\n样例{i}")
        print("score =", score)
        print("style =", style)
        for r in reasons:
            print("-", r)