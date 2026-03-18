# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from rich.console import Console

from analyzers.risk_filters import apply_risk_filter
from analyzers.valuation import classify_valuation_style, evaluate_valuation_and_dividend
from analyzers.volume_price import analyze_volume_price
from config import FINAL_RANK_WEIGHTS, LONG_SCORE_WEIGHTS, MIN_ANALYZE_REQUIRED, MIN_RISK_REWARD_RATIO, SHORT_SCORE_WEIGHTS
from data.fetch_dividend import get_dividend_yield
from data.fetch_kline import get_kline
from data.fetch_spot import get_spot_metrics
from indicators.technicals import add_technicals
from utils.helpers import clamp, get_stock_name, top_n_unique_texts

console = Console()

BUYABLE_SHORT_SCORE = 35
BUYABLE_LONG_SCORE = -5
BUYABLE_MIN_RR = 1.3


def analyze_stock(symbol: str, force_refresh_kline: bool = False) -> Optional[Dict]:
    df = get_kline(symbol, force_refresh=force_refresh_kline)
    if df is None:
        return None

    try:
        df = add_technicals(df).dropna()
        if len(df) < MIN_ANALYZE_REQUIRED:
            return None

        name = get_stock_name(symbol)
        spot = get_spot_metrics(symbol)
        dividend_yield = get_dividend_yield(symbol)

        last = df.iloc[-1]
        prev = df.iloc[-2]

        close = float(last["close"])
        volume = float(last["volume"])

        ma5 = float(last.get("MA5", 0))
        ma10 = float(last.get("MA10", 0))
        ma20 = float(last.get("MA20", 0))
        ma60 = float(last.get("MA60", 0))
        ma120 = float(last.get("MA120", 0))

        macd = float(last.get("MACD", 0))
        macd_signal = float(last.get("MACD_SIGNAL", 0))
        macd_hist = float(last.get("MACD_HIST", 0))
        prev_macd_hist = float(prev.get("MACD_HIST", 0))

        k = float(last.get("K", 0))
        d = float(last.get("D", 0))
        j = float(last.get("J", 0))
        prev_k = float(prev.get("K", 0))
        prev_d = float(prev.get("D", 0))

        rsi14 = float(last.get("RSI14", 0))
        boll_up = float(last.get("BOLL_UP", 0))
        boll_mid = float(last.get("BOLL_MID", 0))
        boll_low = float(last.get("BOLL_LOW", 0))
        atr = float(last.get("ATR14", 0))
        adx = float(last.get("ADX", 0))
        vma20 = float(last.get("VMA20", 0))
        ret10 = float(last.get("RET10", 0))
        ret20 = float(last.get("RET20", 0))
        hhv20 = float(last.get("HHV20", 0))
        llv20 = float(last.get("LLV20", 0))

        volume_ratio = spot.get("量比")
        pe_dynamic = spot.get("市盈率_动态")
        pb = spot.get("市净率")
        turnover = spot.get("换手率")
        realtime_price = spot.get("最新价")
        display_price = float(realtime_price) if realtime_price is not None else close

        short_score, short_reasons = _score_short(
            close=close,
            ma5=ma5,
            ma10=ma10,
            ma20=ma20,
            ma60=ma60,
            macd=macd,
            macd_signal=macd_signal,
            macd_hist=macd_hist,
            prev_macd_hist=prev_macd_hist,
            k=k,
            d=d,
            j=j,
            prev_k=prev_k,
            prev_d=prev_d,
            rsi14=rsi14,
            boll_up=boll_up,
            boll_low=boll_low,
            adx=adx,
            volume_ratio=volume_ratio,
            ret10=ret10,
            hhv20=hhv20,
            llv20=llv20,
            name=name,
        )

        long_score, long_reasons = _score_long(
            close=close,
            ma60=ma60,
            ma120=ma120,
            atr=atr,
            vma20=vma20,
            volume=volume,
            ret20=ret20,
            pe_dynamic=pe_dynamic,
            pb=pb,
            dividend_yield=dividend_yield,
            name=name,
        )

        vp_warnings, vp_adjust = analyze_volume_price(df, spot)
        short_score = clamp(short_score + vp_adjust, -100, 100)

        veto, veto_reason, risk_tags, risk_adjust = apply_risk_filter(
            symbol=symbol,
            name=name,
            df=df,
            spot=spot,
            short_score=short_score,
            long_score=long_score,
        )
        short_score = clamp(short_score + risk_adjust, -100, 100)

        if veto:
            short_score = min(short_score, -25)
            long_score = min(long_score, -10)
            risk_tags = top_n_unique_texts([*risk_tags, veto_reason], n=6)

        short_signal, short_action = _interpret_short(short_score)
        long_signal, long_action = _interpret_long(long_score)
        final_action, style_tag = _build_final_action(short_score, long_score, pe_dynamic, pb, dividend_yield)

        buy_low, buy_high, stop_loss, take_profit_1, take_profit_2, rr, long_buy_low, long_buy_high = _build_trade_plan(
            close=close,
            ma5=ma5,
            ma10=ma10,
            ma20=ma20,
            ma60=ma60,
            boll_mid=boll_mid,
            boll_up=boll_up,
            atr=atr,
            hhv20=hhv20,
            llv20=llv20,
            short_score=short_score,
        )

        buy_reasons, sell_reasons = _build_reason_summary(
            short_reasons=short_reasons,
            long_reasons=long_reasons,
            volume_price_warnings=vp_warnings,
            risk_tags=risk_tags,
            veto_reason=veto_reason,
            rr=rr,
        )

        if rr < MIN_RISK_REWARD_RATIO:
            short_score = clamp(short_score - 5, -100, 100)
            short_signal, short_action = _interpret_short(short_score)

        buy_candidate, buy_flags = _evaluate_buy_candidate(
            symbol=symbol,
            name=name,
            close=display_price,
            buy_low=buy_low,
            buy_high=buy_high,
            short_score=short_score,
            long_score=long_score,
            rr=rr,
            veto=veto,
            risk_tags=risk_tags,
            volume_ratio=volume_ratio,
            turnover=turnover,
        )

        return {
            "代码": symbol,
            "名称": name,
            "现价": round(display_price, 2),
            "K线收盘价": round(close, 2),
            "短线评分": round(short_score, 1),
            "短线信号": short_signal,
            "短线建议": short_action,
            "长期评分": round(long_score, 1),
            "长期信号": long_signal,
            "长期建议": long_action,
            "综合风格": style_tag,
            "综合建议": final_action,
            "短线买点区间": f"{buy_low:.2f} - {buy_high:.2f}",
            "长期参考买点": f"{long_buy_low:.2f} - {long_buy_high:.2f}",
            "止损点": round(stop_loss, 2),
            "止盈1": round(take_profit_1, 2),
            "止盈2": round(take_profit_2, 2),
            "风险收益比": round(rr, 2),
            "量比": round(volume_ratio, 2) if volume_ratio is not None else None,
            "换手率": round(turnover, 2) if turnover is not None else None,
            "动态PE": round(pe_dynamic, 2) if pe_dynamic is not None else None,
            "PB": round(pb, 2) if pb is not None else None,
            "股息率": round(dividend_yield, 2) if dividend_yield is not None else None,
            "MACD柱": round(macd_hist, 4),
            "K": round(k, 2),
            "D": round(d, 2),
            "J": round(j, 2),
            "RSI14": round(rsi14, 2),
            "ADX": round(adx, 2),
            "MA20": round(ma20, 2),
            "MA60": round(ma60, 2),
            "风险标签": "、".join(top_n_unique_texts(risk_tags, n=6)),
            "预警信号": "；".join(top_n_unique_texts(vp_warnings, n=6)) if vp_warnings else "暂无明显量价预警",
            "买入原因": "；".join(buy_reasons),
            "卖出原因": "；".join(sell_reasons),
            "估值风格": classify_valuation_style(pe_dynamic, pb, dividend_yield),
            "是否否决": veto,
            "否决原因": veto_reason,
            "综合得分": round(
                short_score * FINAL_RANK_WEIGHTS["short_term"] + long_score * FINAL_RANK_WEIGHTS["long_term"],
                1,
            ),
            "可买入": buy_candidate,
            "候选标签": "、".join(buy_flags) if buy_flags else "观察",
            "实时价来源": "实时行情" if realtime_price is not None else "K线收盘价",
            "df": df,
        }
    except Exception as e:
        console.print(f"[red]❌ 分析 {symbol} 失败：{e}[/red]")
        return None


def _score_short(**kwargs) -> Tuple[int, List[str]]:
    close = kwargs["close"]
    ma5 = kwargs["ma5"]
    ma10 = kwargs["ma10"]
    ma20 = kwargs["ma20"]
    ma60 = kwargs["ma60"]
    macd = kwargs["macd"]
    macd_signal = kwargs["macd_signal"]
    macd_hist = kwargs["macd_hist"]
    prev_macd_hist = kwargs["prev_macd_hist"]
    k = kwargs["k"]
    d = kwargs["d"]
    j = kwargs["j"]
    prev_k = kwargs["prev_k"]
    prev_d = kwargs["prev_d"]
    rsi14 = kwargs["rsi14"]
    boll_up = kwargs["boll_up"]
    boll_low = kwargs["boll_low"]
    adx = kwargs["adx"]
    volume_ratio = kwargs["volume_ratio"]
    ret10 = kwargs["ret10"]
    hhv20 = kwargs["hhv20"]
    llv20 = kwargs["llv20"]
    name = kwargs["name"]

    score = 0
    reasons: List[str] = []
    w = SHORT_SCORE_WEIGHTS

    if close > ma20 > ma60:
        score += w["trend_major"]
        reasons.append("价格位于MA20和MA60上方，短中期趋势偏强")
    elif close > ma20:
        score += w["trend_minor"]
        reasons.append("价格站上MA20，短线环境尚可")
    elif close < ma20 < ma60:
        score -= w["trend_major"]
        reasons.append("价格位于MA20和MA60下方，短线环境偏弱")

    if ma5 > ma10 > ma20:
        score += 4
        reasons.append("短期均线多头排列")
    elif ma5 < ma10 < ma20:
        score -= 4
        reasons.append("短期均线空头排列")

    if macd > macd_signal and macd_hist > prev_macd_hist:
        score += w["macd_strong"]
        reasons.append("MACD金叉区且红柱放大")
    elif macd > macd_signal:
        score += w["macd_mid"]
        reasons.append("MACD位于强势区")
    elif macd < macd_signal and macd_hist < prev_macd_hist:
        score -= w["macd_strong"]
        reasons.append("MACD死叉且绿柱扩大")

    kdj_golden = (prev_k <= prev_d) and (k > d)
    kdj_dead = (prev_k >= prev_d) and (k < d)
    if j < 15 and kdj_golden:
        score += w["kdj_strong"]
        reasons.append("KDJ低位金叉，存在反弹交易机会")
    elif j < 20:
        score += w["kdj_mid"]
        reasons.append("KDJ处于低位区域")
    elif j > 95:
        score -= w["kdj_mid"]
        reasons.append("J值偏高，短线过热")
    elif j > 85 and kdj_dead:
        score -= w["kdj_strong"]
        reasons.append("KDJ高位死叉，回调风险增加")

    if rsi14 < 30:
        score += w["rsi_oversold"]
        reasons.append("RSI14进入超卖区域")
    elif 35 <= rsi14 <= 65:
        score += w["rsi_healthy"]
        reasons.append("RSI14处于相对健康区间")
    elif rsi14 > 75:
        score -= w["rsi_oversold"]
        reasons.append("RSI14偏高，追高风险增加")

    if boll_low > 0 and close <= boll_low * 1.02:
        score += w["boll_edge"]
        reasons.append("价格接近布林下轨，适合观察低吸")
    elif boll_up > 0 and close >= boll_up * 0.98:
        score -= w["boll_edge"]
        reasons.append("价格接近布林上轨，不宜激进追高")

    if adx >= 25:
        score += w["adx_strong"]
        reasons.append("ADX较高，当前趋势具备一定延续性")

    if volume_ratio is not None:
        if 1.2 <= volume_ratio <= 2.5:
            score += w["volume_ratio_good"]
            reasons.append(f"量比{volume_ratio:.2f}，活跃度较好")
        elif volume_ratio > 3:
            score -= 3
            reasons.append(f"量比{volume_ratio:.2f}过高，分歧增大")
        elif volume_ratio < 0.8:
            score -= 3
            reasons.append(f"量比{volume_ratio:.2f}偏低，活跃度不足")

    if hhv20 > 0 and close >= hhv20 * 0.98:
        score += w["breakout_near"]
        reasons.append("接近20日高点，若放量突破可看强势延续")
    elif llv20 > 0 and close <= llv20 * 1.03:
        score += w["pullback_near"]
        reasons.append("接近20日低位，适合观察反弹交易")

    if ret10 > 8:
        score += w["momentum_good"]
        reasons.append("10日动量较强")
    elif ret10 < -8:
        score += w["momentum_bad"]
        reasons.append("10日动量偏弱")

    if "ST" in name.upper():
        score += w["st_penalty"]
        reasons.append("ST标的短线交易风险更高")

    return int(clamp(score, -100, 100)), reasons


def _score_long(**kwargs) -> Tuple[int, List[str]]:
    close = kwargs["close"]
    ma60 = kwargs["ma60"]
    ma120 = kwargs["ma120"]
    atr = kwargs["atr"]
    vma20 = kwargs["vma20"]
    volume = kwargs["volume"]
    ret20 = kwargs["ret20"]
    pe_dynamic = kwargs["pe_dynamic"]
    pb = kwargs["pb"]
    dividend_yield = kwargs["dividend_yield"]
    name = kwargs["name"]

    score = 0
    reasons: List[str] = []
    w = LONG_SCORE_WEIGHTS

    if close > ma60 > ma120:
        score += w["trend_good"]
        reasons.append("价格位于MA60和MA120上方，中长期趋势较好")
    elif close > ma60:
        score += w["trend_mid"]
        reasons.append("价格站上MA60，中期仍有支撑")
    elif close < ma60 < ma120:
        score += w["trend_bad"]
        reasons.append("价格位于MA60和MA120下方，中长期趋势偏弱")

    val_score, val_reasons = evaluate_valuation_and_dividend(
        pe_dynamic=pe_dynamic,
        pb=pb,
        dividend_yield=dividend_yield,
        is_bank_like=("银行" in name),
    )
    score += val_score
    reasons.extend(val_reasons)

    if close > 0 and atr / close < 0.03:
        score += w["low_volatility_bonus"]
        reasons.append("波动相对温和，更适合中长期配置")
    elif close > 0 and atr / close > 0.06:
        score += w["high_volatility_penalty"]
        reasons.append("ATR相对较高，波动较大")

    if volume < vma20 and close > ma60:
        score += w["stable_volume_bonus"]
        reasons.append("缩量但仍在中期均线上方，筹码相对稳定")

    if ret20 < -15:
        score += w["ret20_bad"]
        reasons.append("20日跌幅较大，中长期仍需确认企稳")

    if "ST" in name.upper():
        score += w["st_penalty"]
        reasons.append("ST标的不适合作为长期稳健持有品种")

    return int(clamp(score, -100, 100)), reasons


def _interpret_short(score: float) -> Tuple[str, str]:
    if score >= 55:
        return "短线偏强", "可分批低吸 / 回踩参与做T"
    if score >= 35:
        return "短线观察偏多", "小仓位试错"
    if score >= 10:
        return "短线中性", "观察为主"
    if score >= -10:
        return "短线偏弱震荡", "不追高，等待信号"
    if score >= -35:
        return "短线偏空", "减仓或回避"
    return "短线明显转弱", "回避为主"


def _interpret_long(score: float) -> Tuple[str, str]:
    if score >= 55:
        return "适合中长期跟踪/持有", "可考虑趋势持有 + 逢回调配置"
    if score >= 35:
        return "长期价值一般偏可接受", "适合观察，不宜重仓"
    if score >= 10:
        return "长期中性", "仅作备选"
    if score >= -10:
        return "长期性价比一般", "暂不作为长期核心仓"
    return "不适合长期持有", "长期配置回避"


def _build_final_action(short_score: float, long_score: float, pe_dynamic, pb, dividend_yield) -> Tuple[str, str]:
    valuation_style = classify_valuation_style(pe_dynamic, pb, dividend_yield)
    if short_score >= 45 and long_score >= 35:
        return "短线可做T，中线可持有", f"短中兼顾型 / {valuation_style}"
    if short_score >= 45:
        return "更适合短线，不适合长期死拿", f"短线交易型 / {valuation_style}"
    if long_score >= 45:
        return "更适合长期跟踪，短线不宜频繁折腾", f"中长期配置型 / {valuation_style}"
    return "观望为主", f"观望型 / {valuation_style}"


def _build_trade_plan(**kwargs) -> Tuple[float, float, float, float, float, float, float, float]:
    close = kwargs["close"]
    ma5 = kwargs["ma5"]
    ma10 = kwargs["ma10"]
    ma20 = kwargs["ma20"]
    ma60 = kwargs["ma60"]
    boll_mid = kwargs["boll_mid"]
    boll_up = kwargs["boll_up"]
    atr = kwargs["atr"]
    hhv20 = kwargs["hhv20"]
    llv20 = kwargs["llv20"]
    short_score = kwargs["short_score"]

    support_candidates = [x for x in [ma5, ma10, ma20, boll_mid, llv20] if x and x > 0]
    resistance_candidates = [x for x in [boll_up, hhv20] if x and x > 0]

    nearest_support = min(support_candidates, key=lambda x: abs(close - x)) if support_candidates else close * 0.97
    nearest_resistance = max(resistance_candidates) if resistance_candidates else close * 1.08

    if short_score >= 35:
        buy_low = min(close, nearest_support * 1.005)
        buy_high = max(close, nearest_support * 1.03)
    else:
        buy_low = nearest_support * 0.98
        buy_high = nearest_support * 1.01

    stop_loss = min(nearest_support - 1.2 * atr, close - 1.5 * atr)
    stop_loss = max(stop_loss, llv20 * 0.97 if llv20 > 0 else close * 0.92)

    take_profit_1 = max(close + 1.5 * atr, nearest_resistance * 0.98)
    take_profit_2 = max(close + 3.0 * atr, nearest_resistance * 1.03)

    risk = max(close - stop_loss, 0.01)
    reward = max(take_profit_1 - close, 0.01)
    rr = reward / risk

    long_buy_low = ma60 * 0.98 if ma60 > 0 else close * 0.92
    long_buy_high = ma20 * 1.01 if ma20 > 0 else close * 0.98

    return buy_low, buy_high, stop_loss, take_profit_1, take_profit_2, rr, long_buy_low, long_buy_high


def _build_reason_summary(
    short_reasons: List[str],
    long_reasons: List[str],
    volume_price_warnings: List[str],
    risk_tags: List[str],
    veto_reason: str,
    rr: float,
) -> Tuple[List[str], List[str]]:
    positive_pool = [
        *[x for x in short_reasons if any(k in x for k in ["偏强", "金叉", "低位", "健康", "突破", "活跃", "延续"])],
        *[x for x in long_reasons if any(k in x for k in ["较好", "支撑", "吸引力", "高股息", "安全边际", "稳定"])],
    ]
    negative_pool = [
        *[x for x in short_reasons if any(k in x for k in ["偏弱", "死叉", "回调", "过热", "追高", "不足", "分歧", "风险"])],
        *[x for x in long_reasons if any(k in x for k in ["偏弱", "较高", "压力", "谨慎", "不适合", "波动"])],
        *volume_price_warnings,
        *risk_tags,
    ]

    if veto_reason:
        negative_pool.append(veto_reason)
    if rr < MIN_RISK_REWARD_RATIO:
        negative_pool.append("当前短线风险收益比一般，不宜追高")

    buy_reasons = top_n_unique_texts(positive_pool or short_reasons or long_reasons, n=5)
    sell_reasons = top_n_unique_texts(negative_pool or ["暂无特别突出的卖出理由"], n=5)

    if not buy_reasons:
        buy_reasons = ["暂无特别突出的买入优势"]
    if not sell_reasons:
        sell_reasons = ["暂无特别突出的卖出理由"]
    return buy_reasons, sell_reasons


def _evaluate_buy_candidate(
    symbol: str,
    name: str,
    close: float,
    buy_low: float,
    buy_high: float,
    short_score: float,
    long_score: float,
    rr: float,
    veto: bool,
    risk_tags: List[str],
    volume_ratio,
    turnover,
) -> Tuple[bool, List[str]]:
    del symbol
    flags: List[str] = []

    in_buy_zone = buy_low * 0.995 <= close <= buy_high * 1.015
    not_overheat = not any(tag in "、".join(risk_tags) for tag in ["短线过热", "RSI超买"])
    liquidity_ok = volume_ratio is None or volume_ratio >= 0.9
    turnover_ok = turnover is None or turnover >= 0.8

    if short_score >= 55:
        flags.append("短线强")
    elif short_score >= BUYABLE_SHORT_SCORE:
        flags.append("短线达标")

    if long_score >= 20:
        flags.append("中线加分")
    elif long_score >= BUYABLE_LONG_SCORE:
        flags.append("长期不拖后腿")

    if in_buy_zone:
        flags.append("在买点附近")
    if rr >= BUYABLE_MIN_RR:
        flags.append("盈亏比合格")
    if liquidity_ok and turnover_ok:
        flags.append("活跃度尚可")

    is_buyable = all(
        [
            not veto,
            "ST" not in name.upper(),
            short_score >= BUYABLE_SHORT_SCORE,
            long_score >= BUYABLE_LONG_SCORE,
            rr >= BUYABLE_MIN_RR,
            in_buy_zone,
            not_overheat,
            liquidity_ok,
            turnover_ok,
        ]
    )

    return is_buyable, flags
