# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import Dict, List

from config import (
    BACKTEST_COMMISSION_RATE,
    BACKTEST_MIN_COMMISSION,
    BACKTEST_STAMP_DUTY_RATE,
    CURRENT_HOLDINGS,
    DEFAULT_MAX_NEW_POSITION_PCT,
    LONG_ONLY_IN_STRONG_MARKET,
    MIN_TAKE_PROFIT_PCT,
    PORTFOLIO_TOTAL_CAPITAL,
)


def _estimate_round_trip_net_profit_pct(cost: float, price: float, shares: int) -> float:
    if cost <= 0 or price <= 0 or shares <= 0:
        return 0.0

    buy_amount = cost * shares
    sell_amount = price * shares
    buy_fee = max(buy_amount * BACKTEST_COMMISSION_RATE, BACKTEST_MIN_COMMISSION)
    sell_fee = max(sell_amount * BACKTEST_COMMISSION_RATE, BACKTEST_MIN_COMMISSION) + sell_amount * BACKTEST_STAMP_DUTY_RATE
    pnl = sell_amount - sell_fee - buy_amount - buy_fee
    base = buy_amount + buy_fee
    if base <= 0:
        return 0.0
    return round((pnl / base) * 100, 2)


def _infer_candidate_type(result: Dict) -> str:
    if result.get("可买入"):
        return "可买"
    return result.get("候选类型", "观察")


def recommend_position_size(result: Dict) -> Dict:
    total_capital = float(PORTFOLIO_TOTAL_CAPITAL)
    max_pct = float(DEFAULT_MAX_NEW_POSITION_PCT)
    market_state = result.get("市场状态", "未知")
    short_score = float(result.get("短线评分", 0))
    entry_score = float(result.get("进场时机分", 0))
    rr = float(result.get("风险收益比", 0))
    expected_profit_pct = float(result.get("预期收益率%", 0) or 0)
    candidate_type = _infer_candidate_type(result)

    pct = 0.0
    if expected_profit_pct < MIN_TAKE_PROFIT_PCT:
        candidate_type = "观察"

    if candidate_type == "可买":
        pct = 0.10
        if short_score >= 50 and entry_score >= 20 and rr >= 1.8:
            pct = 0.18
        elif short_score >= 42 and entry_score >= 16 and rr >= 1.5:
            pct = 0.12
    elif candidate_type == "可观察":
        pct = 0.05

    if LONG_ONLY_IN_STRONG_MARKET and result.get("策略类型") == "长期" and market_state != "偏强":
        pct = 0.0
    if market_state == "偏弱":
        pct *= 0.6
    elif market_state == "偏强":
        pct *= 1.1

    pct = min(pct, max_pct)
    amount = round(total_capital * pct, 2)
    return {
        "建议仓位占比": round(pct * 100, 1),
        "建议买入金额": amount,
        "建议仓位": "不新增" if pct <= 0 else f"{round(pct * 100, 1)}%",
    }


def enrich_results_with_position_size(results: List[Dict]) -> List[Dict]:
    enriched = []
    for item in results:
        row = dict(item)
        row.update(recommend_position_size(row))
        enriched.append(row)
    return enriched


def evaluate_current_holding(holding: Dict, result: Dict) -> Dict:
    symbol = holding.get("symbol") or holding.get("代码")
    name = holding.get("name") or holding.get("名称") or result.get("名称", symbol)
    shares = int(holding.get("shares", 0) or 0)
    cost = float(holding.get("cost", 0) or 0)
    current_price = float(result.get("现价", 0) or 0)
    stop_loss = float(result.get("止损点", 0) or 0)
    take_profit_1 = float(result.get("止盈1", 0) or 0)
    short_score = float(result.get("短线评分", 0) or 0)
    long_score = float(result.get("长期评分", 0) or 0)
    entry_score = float(result.get("进场时机分", 0) or 0)
    risk_tags = str(result.get("风险标签", ""))
    market_state = str(result.get("市场状态", "未知"))

    market_value = round(current_price * shares, 2)
    pnl_amount = round((current_price - cost) * shares, 2)
    pnl_pct = round(((current_price / cost) - 1) * 100, 2, ) if cost > 0 else 0.0

    plan = holding_sell_plan(holding, result)

    return {
        "代码": symbol,
        "名称": name,
        "持股数": shares,
        "成本价": round(cost, 2),
        "现价": round(current_price, 2),
        "持仓市值": market_value,
        "浮盈亏": pnl_amount,
        "浮盈亏%": round(pnl_pct, 2),
        "短线评分": round(short_score, 1),
        "长期评分": round(long_score, 1),
        "今天操作": plan["今天操作"],
        "明天计划": plan["明天计划"],
        "参考止损": round(stop_loss, 2),
        "参考止盈": round(take_profit_1, 2),
        "判断依据": plan["判断依据"],
        "备注": holding.get("note", ""),
    }


def holding_sell_plan(holding: Dict, result: Dict) -> Dict:
    current_price = float(result.get("现价", 0) or 0)
    stop_loss = float(result.get("止损点", 0) or 0)
    take_profit_1 = float(result.get("止盈1", 0) or 0)
    short_score = float(result.get("短线评分", 0) or 0)
    long_score = float(result.get("长期评分", 0) or 0)
    entry_score = float(result.get("进场时机分", 0) or 0)
    risk_tags = str(result.get("风险标签", ""))
    market_state = str(result.get("市场状态", "未知"))
    shares = int(holding.get("shares", 0) or 0)
    cost = float(holding.get("cost", 0) or 0)
    net_profit_pct = _estimate_round_trip_net_profit_pct(cost, current_price, shares)

    today_action = "继续持有"
    tomorrow_action = "观察"
    reason = []
    sell_ratio = 0.0

    if current_price <= stop_loss or short_score < 0 or "中期弱势" in risk_tags:
        today_action = "今天优先卖出"
        tomorrow_action = "不再隔夜"
        sell_ratio = 1.0
        reason.append("跌破风控位或短线转弱")
    elif ("短线过热" in risk_tags or "RSI超买" in risk_tags or current_price >= take_profit_1) and net_profit_pct >= MIN_TAKE_PROFIT_PCT:
        today_action = "今天可分批止盈"
        tomorrow_action = "若冲高乏力则卖出"
        sell_ratio = 0.5
        reason.append("达到阶段止盈或技术过热")
    elif "短线过热" in risk_tags or "RSI超买" in risk_tags or current_price >= take_profit_1:
        today_action = "继续持有"
        tomorrow_action = "等待利润覆盖成本后再止盈"
        reason.append("当前利润偏薄，卖出后可能被手续费明显侵蚀")
    elif market_state == "偏弱" and short_score < 20 and entry_score < 10:
        today_action = "今天减仓"
        tomorrow_action = "明天不转强就继续降仓"
        sell_ratio = 0.33
        reason.append("弱市中持仓缺乏进攻性")
    elif long_score >= 20 and short_score >= 10:
        today_action = "继续持有"
        tomorrow_action = "回踩不破再看"
        reason.append("趋势尚未走坏")
    else:
        today_action = "继续观察"
        tomorrow_action = "明天看量价决定"
        reason.append("信号中性，暂不急于动作")

    return {
        "今天操作": today_action,
        "明天计划": tomorrow_action,
        "判断依据": "；".join(reason),
        "卖出比例": sell_ratio,
    }


def get_configured_holdings() -> List[Dict]:
    normalized = []
    for item in CURRENT_HOLDINGS:
        if not item:
            continue
        symbol = str(item.get("symbol", "") or item.get("代码", "")).strip()
        if not symbol:
            continue
        normalized.append(
            {
                "symbol": symbol,
                "name": item.get("name") or item.get("名称") or symbol,
                "shares": int(item.get("shares", 0) or 0),
                "cost": float(item.get("cost", 0) or 0),
                "note": item.get("note", ""),
            }
        )
    return normalized
