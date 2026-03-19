# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from rich.console import Console

from analyzers.event_signals import score_event_bias_as_of
from analyzers.risk_filters import apply_risk_filter
from analyzers.valuation import classify_valuation_style, evaluate_valuation_and_dividend
from analyzers.volume_price import analyze_volume_price
from config import (
    CAPITAL_INTENT_ENTRY_WEIGHT,
    CAPITAL_INTENT_LONG_WEIGHT,
    CAPITAL_INTENT_SHORT_WEIGHT,
    EVENT_ENRICH_ENABLED,
    EVENT_SCORE_ENTRY_WEIGHT,
    EVENT_SCORE_LONG_WEIGHT,
    EVENT_SCORE_SHORT_WEIGHT,
    EVENT_SCORE_STRONG_NEGATIVE,
    EVENT_SCORE_STRONG_POSITIVE,
    FINAL_RANK_WEIGHTS,
    LONG_SCORE_WEIGHTS,
    MIN_ANALYZE_REQUIRED,
    MIN_RISK_REWARD_RATIO,
    SHORT_SCORE_WEIGHTS,
)
from data.fetch_dividend import get_dividend_yield
from data.fetch_events import get_recent_stock_events, get_recent_stock_notices
from data.fetch_kline import get_kline, get_last_kline_fetch_mode
from data.fetch_spot import get_spot_metrics
from indicators.technicals import add_technicals, finalize_technical_rows
from services.market_context import classify_weak_market_setup
from utils.helpers import clamp, get_stock_name, top_n_unique_texts

console = Console()

BUYABLE_SHORT_SCORE = 35
BUYABLE_LONG_SCORE = -5
BUYABLE_MIN_RR = 1.3


def analyze_stock(symbol: str, force_refresh_kline: bool = False, market_context: Optional[Dict] = None) -> Optional[Dict]:
    df = get_kline(symbol, force_refresh=force_refresh_kline)
    if df is None:
        return None
    kline_fetch_mode = get_last_kline_fetch_mode(symbol)

    try:
        df = finalize_technical_rows(add_technicals(df))
        if len(df) < MIN_ANALYZE_REQUIRED:
            console.print(
                f"[yellow]⚠️ {symbol} 技术指标有效K线不足：{len(df)}/{MIN_ANALYZE_REQUIRED}（K线：{kline_fetch_mode}）[/yellow]"
            )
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
        amount = float(last.get("amount", 0))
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

        entry_score, entry_reasons = _score_entry_timing(
            current_price=display_price,
            close=close,
            ma5=ma5,
            ma10=ma10,
            ma20=ma20,
            boll_low=boll_low,
            atr=atr,
            rsi14=rsi14,
            j=j,
            ret10=ret10,
            volume_ratio=volume_ratio,
        )
        short_setup = _analyze_short_setups(
            df=df,
            close=close,
            ma5=ma5,
            ma10=ma10,
            ma20=ma20,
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
            volume=volume,
            vma20=vma20,
            ret10=ret10,
            hhv20=hhv20,
        )
        short_score = clamp(short_score + short_setup["score_adjust"], -100, 100)
        short_reasons.extend(short_setup["reasons"])
        event_info = {
            "news_summary": "暂无可用事件新闻",
            "notice_summary": "暂无可用公告事件",
            "news_tags": [],
            "notice_tags": [],
            "notice_types": [],
            "event_bias": 0.0,
            "news_bias": 0.0,
            "notice_bias": 0.0,
        }
        if EVENT_ENRICH_ENABLED:
            try:
                event_info = score_event_bias_as_of(
                    get_recent_stock_events(symbol),
                    get_recent_stock_notices(symbol),
                    df.index[-1],
                )
            except Exception:
                pass
        event_bias = float(event_info.get("event_bias", 0) or 0)
        short_score = clamp(short_score + event_bias * EVENT_SCORE_SHORT_WEIGHT, -100, 100)
        long_score = clamp(long_score + event_bias * EVENT_SCORE_LONG_WEIGHT, -100, 100)
        entry_score = clamp(entry_score + event_bias * EVENT_SCORE_ENTRY_WEIGHT, -40, 40)
        capital_intent_score, capital_intent_reasons = _score_capital_intent(
            df=df,
            close=close,
            volume=volume,
            vma20=vma20,
            amount=amount,
            event_bias=event_bias,
            rs5=float(short_setup.get("ret5", 0) or 0),
            rs10=ret10,
            volume_ratio=volume_ratio,
            turnover=turnover,
        )
        short_score = clamp(short_score + capital_intent_score * CAPITAL_INTENT_SHORT_WEIGHT, -100, 100)
        long_score = clamp(long_score + capital_intent_score * CAPITAL_INTENT_LONG_WEIGHT, -100, 100)
        entry_score = clamp(entry_score + capital_intent_score * CAPITAL_INTENT_ENTRY_WEIGHT, -40, 40)
        short_reasons.extend(capital_intent_reasons)
        if event_bias >= 2:
            short_reasons.append("近期消息面/公告面偏利多，主力博弈意愿增强")
        elif event_bias <= -2:
            short_reasons.append("近期消息面/公告面偏利空，主力承接意愿偏弱")
        if event_bias <= EVENT_SCORE_STRONG_NEGATIVE:
            risk_tags = top_n_unique_texts([*risk_tags, "强事件利空"], n=6)
        elif event_bias >= EVENT_SCORE_STRONG_POSITIVE:
            short_reasons.append("强事件利多正在强化交易逻辑")
        market_context = market_context or {}
        weak_market_setup = classify_weak_market_setup(
            market_context=market_context,
            current_price=display_price,
            ma5=ma5,
            ma10=ma10,
            ma20=ma20,
            ret10=ret10,
            rsi14=rsi14,
            j=j,
            volume_ratio=volume_ratio,
        )
        entry_score = clamp(entry_score + weak_market_setup.get("分值", 0), -40, 40)
        short_score, market_notes = _apply_market_context(
            short_score=short_score,
            entry_score=entry_score,
            market_context=market_context,
        )
        if market_notes:
            risk_tags = top_n_unique_texts([*risk_tags, *market_notes], n=6)
        weak_setup_type = weak_market_setup.get("类型", "")
        if weak_setup_type:
            if weak_market_setup.get("分值", 0) > 0:
                buy_relevant_tag = weak_setup_type
            else:
                buy_relevant_tag = weak_setup_type
            risk_tags = top_n_unique_texts([*risk_tags, buy_relevant_tag], n=6)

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
        expected_profit_pct = max(((take_profit_1 / display_price) - 1) * 100, 0) if display_price > 0 else 0.0

        buy_reasons, sell_reasons = _build_reason_summary(
            short_reasons=[*short_reasons, *entry_reasons],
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
            entry_score=entry_score,
            market_context=market_context,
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
            "预期收益率%": round(expected_profit_pct, 2),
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
            "进场时机分": round(entry_score, 1),
            "短线形态": short_setup["setup_label"],
            "突破强度": round(short_setup["breakout_strength"], 2),
            "相对动能5日": round(short_setup["ret5"], 2),
            "综合事件分": round(event_bias, 2),
            "新闻事件分": round(float(event_info.get("news_bias", 0) or 0), 2),
            "公告事件分": round(float(event_info.get("notice_bias", 0) or 0), 2),
            "主力意图分": round(capital_intent_score, 2),
            "事件标签": "、".join(top_n_unique_texts([*event_info.get("news_tags", []), *event_info.get("notice_tags", [])], n=6))
            if (event_info.get("news_tags") or event_info.get("notice_tags"))
            else "暂无明确事件标签",
            "公告类型": "、".join(event_info.get("notice_types", [])) if event_info.get("notice_types") else "暂无明确公告类型",
            "新闻摘要": event_info.get("news_summary", "暂无可用事件新闻"),
            "公告摘要": event_info.get("notice_summary", "暂无可用公告事件"),
            "市场状态": market_context.get("状态", "未知"),
            "市场备注": market_context.get("备注", "按中性环境处理"),
            "弱市形态": weak_setup_type or "无",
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
            "K线获取方式": kline_fetch_mode,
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


def _score_entry_timing(
    current_price: float,
    close: float,
    ma5: float,
    ma10: float,
    ma20: float,
    boll_low: float,
    atr: float,
    rsi14: float,
    j: float,
    ret10: float,
    volume_ratio,
) -> Tuple[int, List[str]]:
    score = 0
    reasons: List[str] = []

    reference_supports = [x for x in [ma5, ma10, ma20, boll_low] if x and x > 0]
    nearest_support = min(reference_supports, key=lambda x: abs(current_price - x)) if reference_supports else close
    support_gap = (current_price - nearest_support) / nearest_support if nearest_support else 0

    if support_gap <= 0.01:
        score += 12
        reasons.append("价格贴近短期支撑，更符合低位进场思路")
    elif support_gap <= 0.03:
        score += 6
        reasons.append("价格距离支撑不远，可等待更好切入点")
    elif support_gap >= 0.06:
        score -= 10
        reasons.append("价格已明显偏离支撑，不符合低位进场")

    if current_price <= ma5 * 1.01:
        score += 6
        reasons.append("当前价格没有明显脱离5日线")
    elif current_price >= ma5 * 1.05:
        score -= 8
        reasons.append("当前价格偏离5日线较多，短线追高性价比较差")

    if 35 <= rsi14 <= 58:
        score += 8
        reasons.append("RSI位于偏低到中性的可进场区间")
    elif rsi14 < 32:
        score += 4
        reasons.append("RSI偏低，存在低吸博弈空间")
    elif rsi14 >= 68:
        score -= 12
        reasons.append("RSI偏高，短线不宜追入")

    if j <= 25:
        score += 8
        reasons.append("KDJ处于低位区域，更符合超短线低位切入")
    elif j >= 85:
        score -= 12
        reasons.append("KDJ高位过热，回避追高")

    if ret10 >= 12:
        score -= 10
        reasons.append("近10日涨幅偏大，一周内再冲高的赔率下降")
    elif -6 <= ret10 <= 6:
        score += 5
        reasons.append("近10日涨幅适中，位置不算拥挤")

    if volume_ratio is not None:
        if 1.0 <= volume_ratio <= 2.2:
            score += 4
            reasons.append("量能处于可参与区间")
        elif volume_ratio > 3:
            score -= 5
            reasons.append("量比过高，短线分歧大")

    if atr and current_price > 0 and atr / current_price > 0.055:
        score -= 4
        reasons.append("波动偏大，超短线容错较低")

    return int(clamp(score, -40, 40)), reasons


def _analyze_short_setups(
    df,
    close: float,
    ma5: float,
    ma10: float,
    ma20: float,
    macd: float,
    macd_signal: float,
    macd_hist: float,
    prev_macd_hist: float,
    k: float,
    d: float,
    j: float,
    prev_k: float,
    prev_d: float,
    rsi14: float,
    volume: float,
    vma20: float,
    ret10: float,
    hhv20: float,
) -> Dict:
    score_adjust = 0
    reasons: List[str] = []

    ret3 = float(df["RET3"].iloc[-1]) if "RET3" in df.columns else 0.0
    ret5 = float(df["RET5"].iloc[-1]) if "RET5" in df.columns else 0.0
    prev_hhv20 = float(df["high"].shift(1).rolling(20).max().iloc[-1]) if len(df) >= 21 else hhv20
    prev_hhv10 = float(df["high"].shift(1).rolling(10).max().iloc[-1]) if len(df) >= 11 else close
    volume_expand = volume >= (vma20 * 1.0) if vma20 > 0 else False
    macd_improving = macd >= macd_signal or macd_hist >= prev_macd_hist
    kdj_golden = (prev_k <= prev_d) and (k > d)

    breakout_strength = 0.0
    if prev_hhv20 > 0:
        breakout_strength = (close / prev_hhv20 - 1) * 100

    breakout_ready = (
        (
            prev_hhv20 > 0
            and close >= prev_hhv20 * 0.99
        )
        or (
            prev_hhv10 > 0
            and close >= prev_hhv10 * 0.995
            and ret3 >= 1.0
        )
    ) and ret5 >= 0.5 and macd_improving and rsi14 <= 68 and j <= 82 and ma5 >= ma10 * 0.995
    breakout_confirmed = breakout_ready and (
        (prev_hhv20 > 0 and close > prev_hhv20)
        or (prev_hhv10 > 0 and close > prev_hhv10)
    ) and volume_expand

    dip_zone = (
        ma20 > 0
        and close <= max(ma10 * 1.02, ma20 * 1.03)
        and close >= ma20 * 0.97
    )
    dip_ready = (
        dip_zone
        and ma10 >= ma20 * 0.99
        and rsi14 <= 52
        and ret10 <= 5
        and ret5 >= -1.0
        and (j <= 32 or kdj_golden)
        and macd_hist >= prev_macd_hist
        and close >= ma20 * 0.99
    )

    if breakout_confirmed:
        score_adjust += 8
        reasons.append("放量突破近期高点，强势延续信号更明确")
        setup_label = "强势突破"
    elif breakout_ready:
        score_adjust += 4
        reasons.append("接近前高且动能改善，可跟踪突破确认")
        setup_label = "突破待确认"
    elif dip_ready:
        score_adjust += 6
        reasons.append("缩量回踩支撑后转强，更符合低吸反转")
        setup_label = "低吸反转"
    else:
        setup_label = "中性"

    if ret5 >= 6 and close >= max(prev_hhv10, ma5 * 1.03 if ma5 else close):
        score_adjust += 2
        reasons.append("近5日强势抬升，短线资金偏主动")
    elif ret5 <= -5 and not dip_ready:
        score_adjust -= 4
        reasons.append("近5日相对偏弱，延续性一般")

    return {
        "score_adjust": score_adjust,
        "reasons": reasons,
        "setup_label": setup_label,
        "ret3": ret3,
        "ret5": ret5,
        "breakout_strength": breakout_strength,
        "breakout_confirmed": breakout_confirmed,
        "dip_ready": dip_ready,
    }


def _score_capital_intent(
    *,
    df,
    close: float,
    volume: float,
    vma20: float,
    amount: float,
    event_bias: float,
    rs5: float = 0.0,
    rs10: float = 0.0,
    volume_ratio=None,
    turnover=None,
) -> Tuple[float, List[str]]:
    score = 0.0
    reasons: List[str] = []
    last = df.iloc[-1] if df is not None and len(df) > 0 else None

    amount_ma20 = 0.0
    if df is not None and len(df) >= 20 and "amount" in df.columns:
        amount_ma20 = float(df["amount"].rolling(20).mean().iloc[-1] or 0)
    vma5 = float(df["VMA5"].iloc[-1]) if df is not None and "VMA5" in df.columns and len(df) > 0 else 0.0
    prev_hhv20 = float(df["high"].shift(1).rolling(20).max().iloc[-1]) if df is not None and len(df) >= 21 else 0.0
    ret3 = float(df["RET3"].iloc[-1]) if df is not None and "RET3" in df.columns and len(df) > 0 else 0.0
    ret5 = float(df["RET5"].iloc[-1]) if df is not None and "RET5" in df.columns and len(df) > 0 else 0.0
    open_ = float(last.get("open", close)) if last is not None else close
    low = float(last.get("low", close)) if last is not None else close
    high = float(last.get("high", close)) if last is not None else close
    close_near_high = high > 0 and close >= high * 0.985
    close_pos = ((close - low) / (high - low)) if high > low else 0.5
    upper_shadow_pct = ((high - max(open_, close)) / close * 100) if close > 0 else 0.0

    vol_expand = volume >= vma20 * 1.2 if vma20 > 0 else False
    amt_expand = amount >= amount_ma20 * 1.2 if amount_ma20 > 0 else False
    active_turnover = turnover is not None and turnover >= 3.0
    tradable_turnover = turnover is not None and turnover >= 1.5
    active_ratio = volume_ratio is not None and volume_ratio >= 1.5
    breakout_near = prev_hhv20 > 0 and close >= prev_hhv20 * 0.99

    accumulation_ready = False
    accumulation_strong = False
    if df is not None and len(df) >= 7:
        recent = df.tail(7).copy()
        if "VMA5" in recent.columns:
            vol_cond = ((recent["volume"] >= recent["VMA5"] * 1.08).fillna(False)).sum() >= 4
        else:
            vol_cond = False
        if "amount" in recent.columns and amount_ma20 > 0:
            amt_cond = (recent["amount"] >= amount_ma20 * 1.10).sum() >= 4
        else:
            amt_cond = False
        base_close = float(recent["close"].iloc[0]) if float(recent["close"].iloc[0]) > 0 else 0.0
        ret7_total = (float(recent["close"].iloc[-1]) / base_close - 1) * 100 if base_close > 0 else 0.0
        range_pct = ((float(recent["high"].max()) / float(recent["low"].min())) - 1) * 100 if float(recent["low"].min()) > 0 else 0.0
        body_hold_days = (
            (
                (recent["close"] >= recent["open"] * 0.995)
                | (((recent["close"] - recent["low"]) / (recent["high"] - recent["low"]).replace(0, 1)) >= 0.55)
            )
            .fillna(False)
            .sum()
        )
        recent_high = float(recent["high"].max()) if len(recent) > 0 else close
        pressed_not_drop = recent_high > 0 and close >= recent_high * 0.95
        accumulation_ready = vol_cond and amt_cond and -2.0 <= ret7_total <= 4.0 and range_pct <= 10.0 and body_hold_days >= 4
        accumulation_strong = accumulation_ready and pressed_not_drop and close_pos >= 0.55 and rs5 >= -0.2 and ret5 <= 3.5

    if event_bias >= 2 and (vol_expand or amt_expand):
        score += 2.5
        reasons.append("近期利多事件叠加放量放额，主力进攻意图较强")
    elif event_bias <= -2 and (vol_expand or amt_expand):
        score -= 2.5
        reasons.append("近期利空事件伴随放量，疑似资金兑现")

    if accumulation_strong:
        score += 3.6
        reasons.append("连续大额成交但价格被压着不涨，且收盘承接稳定，疑似吸筹锁仓")
    elif accumulation_ready and rs5 >= -0.5:
        score += 2.6
        reasons.append("连续大额成交但价格并未明显拉升，存在吸筹迹象")

    if active_turnover and breakout_near and close_near_high and rs5 >= 0.5:
        score += 2.4
        reasons.append("高换手突破且收盘靠近高位，主力进攻更坚决")
    elif active_turnover and abs(ret3) <= 2.0 and upper_shadow_pct >= 1.5 and (vol_expand or amt_expand):
        score -= 2.6
        reasons.append("高换手滞涨并伴随上影，疑似冲高派发")
    elif active_turnover and abs(ret3) <= 1.2 and close_pos <= 0.45 and (vol_expand or amt_expand):
        score -= 1.8
        reasons.append("高换手但收盘偏弱，筹码交换后承接一般")

    if rs5 >= 1.0 and rs10 >= 1.0 and (vol_expand or active_ratio):
        score += 2.0
        reasons.append("相对强弱领先且量能活跃，短线资金更主动")
    elif rs5 <= -1.5 and rs10 <= -1.0 and vol_expand:
        score -= 2.0
        reasons.append("相对强弱落后且放量，承接质量一般")

    if active_turnover:
        score += 1.5
        reasons.append("换手充分，筹码交换活跃")
    elif tradable_turnover:
        score += 0.6
    elif turnover is not None and turnover < 0.8:
        score -= 1.0
        reasons.append("换手不足，主力发动意愿偏弱")

    if active_ratio:
        score += 0.8
    elif volume_ratio is not None and volume_ratio < 0.8:
        score -= 0.8

    return round(score, 2), reasons


def _apply_market_context(short_score: float, entry_score: float, market_context: Dict) -> Tuple[float, List[str]]:
    status = market_context.get("状态", "未知")
    short_adj = market_context.get("短线修正", 0)
    notes: List[str] = []

    adjusted = clamp(short_score + short_adj, -100, 100)
    if status == "偏弱":
        notes.append("大盘偏弱")
        if entry_score >= 18:
            adjusted = clamp(adjusted + 4, -100, 100)
            notes.append("弱市低位承接较好")
        elif entry_score < 10:
            adjusted = clamp(adjusted - 6, -100, 100)
            notes.append("弱市下进场位置不够低")
    elif status == "偏强":
        notes.append("大盘偏强")
    elif status == "中性":
        notes.append("大盘中性")

    return adjusted, notes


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
    entry_score: float,
    market_context: Optional[Dict],
) -> Tuple[bool, List[str]]:
    del symbol
    flags: List[str] = []
    market_context = market_context or {}

    in_buy_zone = buy_low * 0.995 <= close <= buy_high * 1.015
    not_overheat = not any(tag in "、".join(risk_tags) for tag in ["短线过热", "RSI超买"])
    liquidity_ok = volume_ratio is None or volume_ratio >= 0.9
    turnover_ok = turnover is None or turnover >= 0.8
    entry_ok = entry_score >= 12
    weak_market = market_context.get("状态") == "偏弱"
    short_threshold = BUYABLE_SHORT_SCORE + int(market_context.get("买入门槛修正", 0))
    rr_threshold = BUYABLE_MIN_RR + (0.2 if weak_market else 0)

    if short_score >= 55:
        flags.append("短线强")
    elif short_score >= short_threshold:
        flags.append("短线达标")

    if long_score >= 20:
        flags.append("中线加分")
    elif long_score >= BUYABLE_LONG_SCORE:
        flags.append("长期不拖后腿")

    if in_buy_zone:
        flags.append("在买点附近")
    if rr >= rr_threshold:
        flags.append("盈亏比合格")
    if liquidity_ok and turnover_ok:
        flags.append("活跃度尚可")
    if entry_ok:
        flags.append("低位切入")
    if weak_market:
        flags.append("弱市从严")

    is_buyable = all(
        [
            not veto,
            "ST" not in name.upper(),
            short_score >= short_threshold,
            long_score >= BUYABLE_LONG_SCORE,
            rr >= rr_threshold,
            in_buy_zone,
            not_overheat,
            liquidity_ok,
            turnover_ok,
            entry_ok,
        ]
    )

    return is_buyable, flags
