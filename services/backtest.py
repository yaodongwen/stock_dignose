# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import pandas as pd

from analyzers.risk_filters import apply_risk_filter
from analyzers.event_signals import extract_event_themes, score_event_bias_as_of
from analyzers.volume_price import analyze_volume_price
from config import (
    BACKTEST_BENCHMARK_NAME,
    BACKTEST_BENCHMARK_SYMBOL,
    BACKTEST_BREAKOUT_MAX_RET10,
    BACKTEST_BREAKOUT_MAX_J,
    BACKTEST_BREAKOUT_MAX_RSI,
    BACKTEST_BREAKOUT_MIN_RR,
    BACKTEST_BREAKOUT_MIN_RS5,
    BACKTEST_BREAKOUT_MIN_RS10,
    BACKTEST_BREAKOUT_MIN_SHORT_SCORE,
    BACKTEST_BREAKOUT_MIN_VOLUME_RATIO,
    BACKTEST_COMMISSION_RATE,
    BACKTEST_DIP_MAX_RET10,
    BACKTEST_DIP_MAX_RSI,
    BACKTEST_DIP_MIN_ENTRY_SCORE,
    BACKTEST_DIP_MIN_RR,
    BACKTEST_DIP_MIN_RS10,
    BACKTEST_DIP_MIN_RS5,
    BACKTEST_DIP_MIN_SHORT_SCORE,
    BACKTEST_INITIAL_CAPITAL,
    BACKTEST_LONG_MAX_RET10,
    BACKTEST_LONG_MAX_RSI,
    BACKTEST_LONG_MIN_ENTRY_SCORE,
    BACKTEST_LONG_MIN_LONG_SCORE,
    BACKTEST_LONG_MIN_SHORT_SCORE,
    BACKTEST_LONG_MIN_HOLD_DAYS,
    BACKTEST_LONG_PROFIT_PROTECT_PCT,
    BACKTEST_LONG_TRAILING_STOP_PCT,
    BACKTEST_MARKET_STRONG_MIN_MEDIAN_CHANGE,
    BACKTEST_MARKET_STRONG_MIN_UP_RATIO,
    BACKTEST_MARKET_VERY_WEAK_MAX_MEDIAN_CHANGE,
    BACKTEST_MARKET_WEAK_MAX_MEDIAN_CHANGE,
    BACKTEST_MARKET_WEAK_MAX_UP_RATIO,
    BACKTEST_MAX_POSITIONS,
    BACKTEST_MAX_NEW_TRADES_PER_DAY,
    BACKTEST_MIN_EXPECTED_PROFIT_PCT,
    BACKTEST_MIN_COMMISSION,
    BACKTEST_SHORT_MIN_HOLD_DAYS,
    BACKTEST_SHORT_MIN_ENTRY_SCORE,
    BACKTEST_SHORT_PROFIT_PROTECT_PCT,
    BACKTEST_SHORT_MIN_RR,
    BACKTEST_SHORT_MIN_SHORT_SCORE,
    BACKTEST_SHORT_TRAILING_STOP_PCT,
    BACKTEST_SYMBOL_COOLDOWN_DAYS,
    BACKTEST_STAMP_DUTY_RATE,
    BACKTEST_TREND_MAX_RET20,
    BACKTEST_TREND_ALLOW_WEAK_MARKET,
    BACKTEST_TREND_DAILY_TOP_N,
    BACKTEST_TREND_MIN_LONG_SCORE,
    BACKTEST_TREND_MIN_RS20,
    BACKTEST_TREND_RANK_BOARD_WEIGHT,
    BACKTEST_TREND_RANK_CAPITAL_WEIGHT,
    BACKTEST_TREND_RANK_EVENT_WEIGHT,
    BACKTEST_TREND_RANK_TECH_WEIGHT,
    BACKTEST_TREND_MIN_SHORT_SCORE,
    BACKTEST_TREND_WEAK_MARKET_MIN_BOARD_LINKAGE,
    BACKTEST_TREND_WEAK_MARKET_MIN_CAPITAL_INTENT,
    BACKTEST_TREND_WEAK_MARKET_MIN_ENTRY_SCORE,
    BACKTEST_TREND_WEAK_MARKET_MIN_EVENT_BIAS,
    BACKTEST_TREND_WEAK_MARKET_MIN_RS20,
    BACKTEST_USE_COMPOUNDING,
    BOARD_LINKAGE_ENTRY_WEIGHT,
    BOARD_LINKAGE_LONG_WEIGHT,
    BOARD_LINKAGE_SHORT_WEIGHT,
    CAPITAL_INTENT_ENTRY_WEIGHT,
    CAPITAL_INTENT_LONG_WEIGHT,
    CAPITAL_INTENT_SHORT_WEIGHT,
    EVENT_ENRICH_ENABLED,
    EVENT_SCORE_ENTRY_WEIGHT,
    EVENT_SCORE_LONG_WEIGHT,
    EVENT_SCORE_SHORT_WEIGHT,
    EVENT_SCORE_STRONG_NEGATIVE,
    LONG_ONLY_IN_STRONG_MARKET,
)
from data.fetch_events import (
    get_recent_stock_events,
    get_recent_stock_events_incremental,
    get_recent_stock_notices,
    get_recent_stock_notices_incremental,
)
from data.fetch_kline import get_kline
from indicators.technicals import add_technicals, finalize_technical_rows
from services.portfolio import holding_sell_plan, recommend_position_size
from services.stock_analysis import (
    _analyze_short_setups,
    _build_trade_plan,
    _evaluate_buy_candidate,
    _score_capital_intent,
    _score_entry_timing,
    _score_long,
    _score_short,
)
from utils.helpers import clamp, get_stock_name

try:
    import baostock as bs

    HAS_BAOSTOCK = True
except Exception:
    HAS_BAOSTOCK = False


@dataclass
class Holding:
    symbol: str
    name: str
    strategy: str
    entry_date: str
    entry_price: float
    shares: int
    entry_amount: float
    buy_fee: float
    entry_reason: str
    stop_loss: float
    take_profit_1: float
    take_profit_2: float
    peak_price: float
    event_bias: float = 0.0
    capital_intent: float = 0.0
    board_linkage: float = 0.0
    board_strength: float = 0.0
    board_rank: int = 0
    trend_rank_score: float = 0.0
    event_tags: str = ""
    board_tags: str = ""
    short_score: float = 0.0
    long_score: float = 0.0
    entry_score: float = 0.0
    market_state: str = "中性"
    held_days: int = 0
    pending_exit_reason: str = ""


def _calc_buy_fee(amount: float) -> float:
    return max(amount * BACKTEST_COMMISSION_RATE, BACKTEST_MIN_COMMISSION)


def _calc_sell_fee(amount: float) -> float:
    return max(amount * BACKTEST_COMMISSION_RATE, BACKTEST_MIN_COMMISSION) + amount * BACKTEST_STAMP_DUTY_RATE


def _holding_return_pct(holding: Holding, current_price: float) -> float:
    if holding.entry_price <= 0:
        return 0.0
    return ((current_price / holding.entry_price) - 1) * 100


def _max_drawdown(equity_curve: List[float]) -> float:
    if not equity_curve:
        return 0.0
    peak = equity_curve[0]
    max_dd = 0.0
    for value in equity_curve:
        peak = max(peak, value)
        if peak > 0:
            dd = (peak - value) / peak * 100
            max_dd = max(max_dd, dd)
    return round(max_dd, 2)


def _is_short_style(style: str) -> bool:
    return style in {"short", "short_breakout", "short_dip"}


def _strategy_label(style: str) -> str:
    mapping = {
        "short": "超短线",
        "short_breakout": "超短突破",
        "short_dip": "超短低吸",
        "long": "长期",
        "trend": "趋势波段",
    }
    return mapping.get(style, style)


def _relative_strength_vs_benchmark(
    df_slice: pd.DataFrame,
    benchmark_df: Optional[pd.DataFrame],
    current_date,
    window: int,
) -> float:
    if len(df_slice) <= window:
        return 0.0
    stock_now = float(df_slice["close"].iloc[-1])
    stock_prev = float(df_slice["close"].iloc[-1 - window])
    if stock_prev <= 0:
        return 0.0
    stock_ret = ((stock_now / stock_prev) - 1) * 100

    if benchmark_df is None or benchmark_df.empty:
        return round(stock_ret, 2)

    bench_slice = benchmark_df[benchmark_df.index <= current_date]
    if len(bench_slice) <= window:
        return round(stock_ret, 2)
    bench_now = float(bench_slice["close"].iloc[-1])
    bench_prev = float(bench_slice["close"].iloc[-1 - window])
    if bench_prev <= 0:
        return round(stock_ret, 2)
    bench_ret = ((bench_now / bench_prev) - 1) * 100
    return round(stock_ret - bench_ret, 2)


def _prepare_benchmark_df(days: int) -> Optional[pd.DataFrame]:
    if not HAS_BAOSTOCK:
        return None
    try:
        login = bs.login()
        if str(getattr(login, "error_code", "")) != "0":
            return None

        start_date = (pd.Timestamp.today() - pd.Timedelta(days=max(days * 3, 240))).strftime("%Y-%m-%d")
        end_date = pd.Timestamp.today().strftime("%Y-%m-%d")
        rs = bs.query_history_k_data_plus(
            BACKTEST_BENCHMARK_SYMBOL,
            "date,open,high,low,close,volume,amount",
            start_date=start_date,
            end_date=end_date,
            frequency="d",
            adjustflag="3",
        )
        if str(getattr(rs, "error_code", "")) != "0":
            return None

        rows = []
        while rs.next():
            rows.append(rs.get_row_data())
        if not rows:
            return None

        df = pd.DataFrame(rows, columns=rs.fields)
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        for col in ["open", "high", "low", "close", "volume", "amount"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["date", "close"]).set_index("date").sort_index()
        return df if not df.empty else None
    except Exception:
        return None


def _prepare_backtest_df(symbol: str, force_refresh_kline: bool = False) -> Optional[pd.DataFrame]:
    raw = get_kline(symbol, force_refresh=force_refresh_kline, cache_only=not force_refresh_kline)
    if raw is None:
        return None
    today = pd.Timestamp.today().normalize()
    raw = raw[raw.index < today].copy()
    if raw.empty:
        return None
    df = finalize_technical_rows(add_technicals(raw))
    return df if len(df) >= 50 else None


def _build_backtest_market_context(daily_rows: Dict[str, pd.Series], data_map: Dict[str, pd.DataFrame], current_date) -> Dict:
    changes = []
    for symbol, row in daily_rows.items():
        df = data_map[symbol]
        try:
            idx = df.index.get_loc(current_date)
            if isinstance(idx, slice):
                idx = idx.stop - 1
            if int(idx) <= 0:
                continue
            prev_close = float(df.iloc[int(idx) - 1]["close"])
            if prev_close > 0:
                changes.append((float(row["close"]) / prev_close - 1) * 100)
        except Exception:
            continue

    if not changes:
        return {"状态": "中性", "买入门槛修正": 0, "中位涨跌幅": 0.0, "上涨占比": 0.0}

    median_change = float(pd.Series(changes).median())
    up_ratio = float(sum(1 for c in changes if c > 0) / len(changes))
    if median_change <= BACKTEST_MARKET_VERY_WEAK_MAX_MEDIAN_CHANGE:
        return {"状态": "极弱", "买入门槛修正": 10, "中位涨跌幅": round(median_change, 2), "上涨占比": round(up_ratio, 2)}
    if median_change <= BACKTEST_MARKET_WEAK_MAX_MEDIAN_CHANGE or up_ratio <= BACKTEST_MARKET_WEAK_MAX_UP_RATIO:
        return {"状态": "偏弱", "买入门槛修正": 6, "中位涨跌幅": round(median_change, 2), "上涨占比": round(up_ratio, 2)}
    if median_change >= BACKTEST_MARKET_STRONG_MIN_MEDIAN_CHANGE and up_ratio >= BACKTEST_MARKET_STRONG_MIN_UP_RATIO:
        return {"状态": "偏强", "买入门槛修正": -2, "中位涨跌幅": round(median_change, 2), "上涨占比": round(up_ratio, 2)}
    return {"状态": "中性", "买入门槛修正": 0, "中位涨跌幅": round(median_change, 2), "上涨占比": round(up_ratio, 2)}


def _trend_market_regime_allows_entry(
    market_context: Dict,
    entry_score: float,
    rs20: float,
    event_bias: float,
    capital_intent_score: float,
    board_linkage_score: float,
) -> bool:
    state = str(market_context.get("状态", "中性") or "中性")
    if state == "极弱":
        return False
    if state == "偏弱":
        if not BACKTEST_TREND_ALLOW_WEAK_MARKET:
            return (
                entry_score >= BACKTEST_TREND_WEAK_MARKET_MIN_ENTRY_SCORE
                or rs20 >= BACKTEST_TREND_WEAK_MARKET_MIN_RS20
                or event_bias >= BACKTEST_TREND_WEAK_MARKET_MIN_EVENT_BIAS
                or capital_intent_score >= BACKTEST_TREND_WEAK_MARKET_MIN_CAPITAL_INTENT
                or board_linkage_score >= BACKTEST_TREND_WEAK_MARKET_MIN_BOARD_LINKAGE
            )
        return True
    return True


def _calc_trend_rank_score(
    long_score: float,
    short_score: float,
    entry_score: float,
    rs20: float,
    rs10: float,
    event_bias: float,
    capital_intent_score: float,
    board_linkage_score: float,
    board_strength: float,
    board_rank: int,
    market_state: str,
    overheat_entry: bool,
    support_dip_entry: bool,
    ma_trend_ok: bool,
    macd_positive: bool,
) -> float:
    tech_score = (
        long_score * 0.55
        + short_score * 0.10
        + entry_score * 0.20
        + rs20 * 6.0
        + max(rs10, 0) * 2.0
        + (2.0 if ma_trend_ok else -3.0)
        + (2.0 if macd_positive else 0.0)
    )
    board_score = (
        board_strength * 6.0
        + board_linkage_score * 4.0
        + max(0, 6 - board_rank) * 1.0
    )
    capital_score = capital_intent_score * 8.0
    event_score = event_bias * 8.0
    total = (
        tech_score * BACKTEST_TREND_RANK_TECH_WEIGHT
        + board_score * BACKTEST_TREND_RANK_BOARD_WEIGHT
        + capital_score * BACKTEST_TREND_RANK_CAPITAL_WEIGHT
        + event_score * BACKTEST_TREND_RANK_EVENT_WEIGHT
    )
    if market_state == "偏弱":
        total -= 6.0
    if overheat_entry:
        total -= 10.0
    if support_dip_entry:
        total -= 5.0
    return round(total, 2)


def _classify_loss_bucket(row: Dict) -> str:
    reason = str(row.get("买入原因", "") or "")
    market_state = str(row.get("入场市场状态", "") or "")
    event_score = float(row.get("事件分", 0) or 0)
    capital_intent = float(row.get("主力意图分", 0) or 0)
    board_linkage = float(row.get("板块联动分", 0) or 0)
    short_score = float(row.get("短线评分", 0) or 0)
    long_score = float(row.get("长期评分", 0) or 0)
    entry_score = float(row.get("进场时机分", 0) or 0)

    if market_state in {"偏弱", "极弱"}:
        return "弱市开仓"
    if "布林上轨" in reason or "追高" in reason or "10日动量较强" in reason:
        return "追高型"
    if "短期均线空头排列" in reason or "价格贴近短期支撑" in reason:
        return "弱趋势抄底型"
    if event_score <= 0 and capital_intent <= 0 and board_linkage <= 0:
        return "无催化纯技术型"
    if capital_intent >= 1.5 and ("滞涨" in reason or "吸筹" in reason):
        return "疑似误判吸筹型"
    if entry_score < 8 or short_score < 5 or long_score < 10:
        return "信号边缘型"
    return "其他亏损"


def _build_loss_attribution(trades_df: pd.DataFrame) -> pd.DataFrame:
    if trades_df is None or trades_df.empty or "净收益率%" not in trades_df.columns:
        return pd.DataFrame()
    losing_df = trades_df[trades_df["净收益率%"] < 0].copy()
    if losing_df.empty:
        return pd.DataFrame()
    losing_df["亏损归因"] = losing_df.apply(lambda row: _classify_loss_bucket(row.to_dict()), axis=1)
    grouped = (
        losing_df.groupby("亏损归因", dropna=False)
        .agg(
            亏损笔数=("亏损归因", "size"),
            平均亏损率百分比=("净收益率%", "mean"),
            累计亏损率百分比=("净收益率%", "sum"),
            平均事件分=("事件分", "mean"),
            平均主力意图分=("主力意图分", "mean"),
            平均板块联动分=("板块联动分", "mean"),
        )
        .reset_index()
        .sort_values(["累计亏损率百分比", "亏损笔数"], ascending=[True, False])
    )
    for col in ["平均亏损率百分比", "累计亏损率百分比", "平均事件分", "平均主力意图分", "平均板块联动分"]:
        grouped[col] = grouped[col].round(2)
    return grouped


def _get_event_info_as_of(
    symbol: str,
    current_date,
    event_map: Optional[Dict[str, Dict[str, List[Dict]]]],
    event_cache: Optional[Dict[str, Dict[str, Dict]]],
) -> Dict:
    if not event_map or symbol not in event_map:
        return {"event_bias": 0.0, "news_tags": [], "notice_tags": [], "notice_types": [], "themes": []}
    date_key = pd.Timestamp(current_date).strftime("%Y-%m-%d")
    symbol_cache = event_cache.setdefault(symbol, {}) if event_cache is not None else {}
    if date_key in symbol_cache:
        return symbol_cache[date_key]
    try:
        info = score_event_bias_as_of(
            event_map[symbol].get("news", []),
            event_map[symbol].get("notice", []),
            current_date,
        )
    except Exception:
        info = {"event_bias": 0.0, "news_tags": [], "notice_tags": [], "notice_types": [], "themes": []}
    if event_cache is not None:
        symbol_cache[date_key] = info
    return info


def _build_board_linkage_map(
    daily_rows: Dict[str, pd.Series],
    data_map: Dict[str, pd.DataFrame],
    current_date,
    benchmark_df: Optional[pd.DataFrame],
    event_map: Optional[Dict[str, Dict[str, List[Dict]]]] = None,
    event_cache: Optional[Dict[str, Dict[str, Dict]]] = None,
) -> Dict[str, Dict]:
    symbol_snapshots: Dict[str, Dict] = {}
    theme_buckets: Dict[str, List[Dict]] = {}

    for symbol, row in daily_rows.items():
        df = data_map.get(symbol)
        if df is None:
            continue
        history = df[df.index <= current_date]
        if len(history) < 20:
            continue
        last = history.iloc[-1]
        close = float(last.get("close", 0) or 0)
        open_ = float(last.get("open", close) or close)
        high = float(last.get("high", close) or close)
        low = float(last.get("low", close) or close)
        volume = float(last.get("volume", 0) or 0)
        amount = float(last.get("amount", 0) or 0)
        vma20 = float(last.get("VMA20", 0) or 0)
        ma20 = float(last.get("MA20", 0) or 0)
        ret3 = float(last.get("RET3", 0) or 0)
        ret5 = float(last.get("RET5", 0) or 0)
        rs5 = _relative_strength_vs_benchmark(history, benchmark_df, current_date, 5)
        close_pos = ((close - low) / (high - low)) if high > low else 0.5
        amount_ma20 = 0.0
        if "amount" in history.columns and len(history) >= 20:
            amount_ma20 = float(history["amount"].rolling(20).mean().iloc[-1] or 0)

        event_info = _get_event_info_as_of(symbol, current_date, event_map, event_cache)
        themes = list(event_info.get("themes", []) or [])
        if not themes:
            themes = extract_event_themes(event_map.get(symbol, {}).get("notice", [])[:3] if event_map else [])

        strong_move = (
            ((ret3 >= 2.0 or ret5 >= 4.0 or rs5 >= 1.0) and close >= ma20 * 0.995 if ma20 else (ret3 >= 2.0 or ret5 >= 4.0))
            and (volume >= vma20 * 1.08 if vma20 > 0 else True)
            and close_pos >= 0.6
        )
        absorb_move = (
            (amount >= amount_ma20 * 1.12 if amount_ma20 > 0 else False)
            and (volume >= vma20 * 1.05 if vma20 > 0 else False)
            and -1.5 <= ret5 <= 3.5
            and close_pos >= 0.52
            and close >= open_ * 0.995
        )
        weak_move = (ret3 <= -2.0 or rs5 <= -1.2) and close_pos <= 0.45

        snapshot = {
            "symbol": symbol,
            "themes": themes,
            "ret3": ret3,
            "ret5": ret5,
            "rs5": rs5,
            "strong_move": strong_move,
            "absorb_move": absorb_move,
            "weak_move": weak_move,
            "close_pos": close_pos,
        }
        symbol_snapshots[symbol] = snapshot
        for theme in themes:
            theme_buckets.setdefault(theme, []).append(snapshot)

    theme_strength_map: Dict[str, float] = {}
    theme_rank_map: Dict[str, Dict[str, int]] = {}

    for theme, members in theme_buckets.items():
        if not members:
            continue
        strong_count = sum(1 for item in members if item["strong_move"])
        absorb_count = sum(1 for item in members if item["absorb_move"])
        weak_count = sum(1 for item in members if item["weak_move"])
        avg_rs5 = sum(item["rs5"] for item in members) / len(members)
        theme_strength = strong_count * 1.2 + absorb_count * 0.6 + avg_rs5 * 0.4 - weak_count * 0.8
        theme_strength_map[theme] = round(theme_strength, 2)
        ranked = sorted(
            members,
            key=lambda item: (
                item["strong_move"],
                item["absorb_move"],
                item["rs5"],
                item["ret5"],
                item["close_pos"],
            ),
            reverse=True,
        )
        theme_rank_map[theme] = {item["symbol"]: idx + 1 for idx, item in enumerate(ranked)}

    linkage_map: Dict[str, Dict] = {}
    for symbol, snapshot in symbol_snapshots.items():
        score = 0.0
        reasons: List[str] = []
        for theme in snapshot["themes"]:
            peers = [item for item in theme_buckets.get(theme, []) if item["symbol"] != symbol]
            if not peers:
                continue
            strong_count = sum(1 for item in peers if item["strong_move"])
            absorb_count = sum(1 for item in peers if item["absorb_move"])
            weak_count = sum(1 for item in peers if item["weak_move"])
            avg_rs5 = sum(item["rs5"] for item in peers) / len(peers)

            if strong_count >= 2:
                score += 2.2
                reasons.append(f"{theme}板块多股共振走强")
            elif strong_count == 1 and avg_rs5 >= 0.8:
                score += 1.0
                reasons.append(f"{theme}方向出现联动试盘")

            if absorb_count >= 2:
                score += 1.4
                reasons.append(f"{theme}方向连续放量承接，疑似板块吸筹")
            elif absorb_count == 1 and snapshot["absorb_move"]:
                score += 0.8

            if weak_count >= 2 and strong_count == 0:
                score -= 1.6
                reasons.append(f"{theme}方向承接偏弱，板块联动不足")

        theme_strengths = [theme_strength_map.get(theme, 0.0) for theme in snapshot["themes"]]
        best_theme = snapshot["themes"][0] if snapshot["themes"] else ""
        best_rank = 999
        if snapshot["themes"]:
            best_theme = max(snapshot["themes"], key=lambda theme: theme_strength_map.get(theme, 0.0))
            best_rank = theme_rank_map.get(best_theme, {}).get(symbol, 999)

        linkage_map[symbol] = {
            "score": round(score, 2),
            "reasons": reasons[:3],
            "themes": snapshot["themes"],
            "board_strength": round(max(theme_strengths), 2) if theme_strengths else 0.0,
            "board_rank": best_rank,
            "lead_theme": best_theme,
        }
    return linkage_map


def _build_signal(
    symbol: str,
    name: str,
    df_slice: pd.DataFrame,
    style: str,
    market_context: Optional[Dict] = None,
    benchmark_df: Optional[pd.DataFrame] = None,
    event_map: Optional[Dict[str, Dict[str, List[Dict]]]] = None,
    board_linkage_map: Optional[Dict[str, Dict]] = None,
    event_info: Optional[Dict] = None,
) -> Optional[Dict]:
    if df_slice is None or len(df_slice) < 3:
        return None

    last = df_slice.iloc[-1]
    prev = df_slice.iloc[-2]

    close = float(last["close"])
    open_ = float(last.get("open", close) or close)
    high = float(last.get("high", close) or close)
    low = float(last.get("low", close) or close)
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
    volume = float(last.get("volume", 0))
    amount = float(last.get("amount", 0))
    ret3 = float(last.get("RET3", 0) or 0)
    ret5 = float(last.get("RET5", 0) or 0)
    ret10 = float(last.get("RET10", 0))
    ret20 = float(last.get("RET20", 0))
    hhv20 = float(last.get("HHV20", 0))
    llv20 = float(last.get("LLV20", 0))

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
        volume_ratio=None,
        ret10=ret10,
        hhv20=hhv20,
        llv20=llv20,
        name=name,
    )
    long_score, _ = _score_long(
        close=close,
        ma60=ma60,
        ma120=ma120,
        atr=atr,
        vma20=vma20,
        volume=volume,
        ret20=ret20,
        pe_dynamic=None,
        pb=None,
        dividend_yield=None,
        name=name,
    )

    vp_warnings, vp_adjust = analyze_volume_price(df_slice, {})
    short_score = clamp(short_score + vp_adjust, -100, 100)

    veto, veto_reason, risk_tags, risk_adjust = apply_risk_filter(
        symbol=symbol,
        name=name,
        df=df_slice,
        spot={},
        short_score=short_score,
        long_score=long_score,
    )
    short_score = clamp(short_score + risk_adjust, -100, 100)

    entry_score, entry_reasons = _score_entry_timing(
        current_price=close,
        close=close,
        ma5=ma5,
        ma10=ma10,
        ma20=ma20,
        boll_low=boll_low,
        atr=atr,
        rsi14=rsi14,
        j=j,
        ret10=ret10,
        volume_ratio=None,
    )
    short_setup = _analyze_short_setups(
        df=df_slice,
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
    event_info = event_info or {"event_bias": 0.0, "news_tags": [], "notice_tags": [], "notice_types": [], "themes": []}
    event_bias = float(event_info.get("event_bias", 0) or 0)
    short_score = clamp(short_score + event_bias * EVENT_SCORE_SHORT_WEIGHT, -100, 100)
    long_score = clamp(long_score + event_bias * EVENT_SCORE_LONG_WEIGHT, -100, 100)
    entry_score = clamp(entry_score + event_bias * EVENT_SCORE_ENTRY_WEIGHT, -40, 40)
    rs5 = _relative_strength_vs_benchmark(df_slice, benchmark_df, df_slice.index[-1], 5)
    rs10 = _relative_strength_vs_benchmark(df_slice, benchmark_df, df_slice.index[-1], 10)
    rs20 = _relative_strength_vs_benchmark(df_slice, benchmark_df, df_slice.index[-1], 20)
    capital_intent_score, capital_intent_reasons = _score_capital_intent(
        df=df_slice,
        close=close,
        volume=volume,
        vma20=vma20,
        amount=amount,
        event_bias=event_bias,
        rs5=rs5,
        rs10=rs10,
        volume_ratio=None,
        turnover=None,
    )
    short_score = clamp(short_score + capital_intent_score * CAPITAL_INTENT_SHORT_WEIGHT, -100, 100)
    long_score = clamp(long_score + capital_intent_score * CAPITAL_INTENT_LONG_WEIGHT, -100, 100)
    entry_score = clamp(entry_score + capital_intent_score * CAPITAL_INTENT_ENTRY_WEIGHT, -40, 40)
    board_linkage_info = (board_linkage_map or {}).get(symbol, {})
    board_linkage_score = float(board_linkage_info.get("score", 0) or 0)
    board_linkage_reasons = list(board_linkage_info.get("reasons", []) or [])
    board_strength = float(board_linkage_info.get("board_strength", 0) or 0)
    board_rank = int(board_linkage_info.get("board_rank", 999) or 999)
    lead_theme = str(board_linkage_info.get("lead_theme", "") or "")
    short_score = clamp(short_score + board_linkage_score * BOARD_LINKAGE_SHORT_WEIGHT, -100, 100)
    long_score = clamp(long_score + board_linkage_score * BOARD_LINKAGE_LONG_WEIGHT, -100, 100)
    entry_score = clamp(entry_score + board_linkage_score * BOARD_LINKAGE_ENTRY_WEIGHT, -40, 40)

    buy_low, buy_high, stop_loss, take_profit_1, take_profit_2, rr, _, _ = _build_trade_plan(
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
    market_context = market_context or {"状态": "中性", "买入门槛修正": 0}
    expected_profit_pct = max(((take_profit_1 / close) - 1) * 100, 0) if close > 0 else 0.0
    buy_candidate, _ = _evaluate_buy_candidate(
        symbol=symbol,
        name=name,
        close=close,
        buy_low=buy_low,
        buy_high=buy_high,
        short_score=short_score,
        long_score=long_score,
        rr=rr,
        veto=veto,
        risk_tags=risk_tags,
        volume_ratio=None,
        turnover=None,
        entry_score=entry_score,
        market_context=market_context,
    )

    warnings_text = "；".join(vp_warnings)
    dist_warning = any(key in warnings_text for key in ["放量下跌", "放量长阴", "滞涨", "出货"])
    kdj_golden = (prev_k <= prev_d) and (k > d)
    macd_turning = (macd >= macd_signal) or (macd_hist >= prev_macd_hist)
    macd_positive = (macd >= macd_signal) and (macd_hist >= 0 or macd_hist >= prev_macd_hist)
    low_position = close <= ma10 * 1.02 if ma10 else True
    not_extended = (ret10 <= 10) and (rsi14 <= 65) and (j <= 80) and (close <= ma5 * 1.03 if ma5 else True)
    reversal_ok = kdj_golden or j <= 25 or low_position
    ma_trend_ok = (ma20 >= ma60) if (ma20 and ma60) else True
    long_not_overheat = rsi14 <= BACKTEST_LONG_MAX_RSI and ret10 <= BACKTEST_LONG_MAX_RET10 and j <= 85
    weak_market_ok = market_context.get("状态") != "偏弱" or entry_score >= 18
    setup_label = short_setup["setup_label"]
    breakout_ok = bool(short_setup["breakout_confirmed"]) or (
        setup_label in {"强势突破", "突破待确认"}
        and rs5 >= BACKTEST_BREAKOUT_MIN_RS5
        and rs10 >= BACKTEST_BREAKOUT_MIN_RS10
        and volume >= (vma20 * BACKTEST_BREAKOUT_MIN_VOLUME_RATIO if vma20 > 0 else volume)
    )
    dip_ok = (
        bool(short_setup["dip_ready"])
        and rs5 >= BACKTEST_DIP_MIN_RS5
        and rs10 >= BACKTEST_DIP_MIN_RS10
        and ma_trend_ok
        and macd_turning
        and (ma10 >= ma20 * 0.995 if (ma10 and ma20) else True)
        and (close >= ma20 * 0.99 if ma20 else True)
    )
    trend_ok = (
        long_score >= BACKTEST_TREND_MIN_LONG_SCORE
        and short_score >= BACKTEST_TREND_MIN_SHORT_SCORE
        and rs20 >= BACKTEST_TREND_MIN_RS20
        and ret20 <= BACKTEST_TREND_MAX_RET20
        and (close >= ma20 * 0.99 if ma20 else True)
    )
    short_catalyst_ok = (
        event_bias >= 0
        or capital_intent_score >= 1.2
        or board_linkage_score >= 1.0
    )
    dip_catalyst_ok = (
        event_bias >= -0.3
        or capital_intent_score >= 0.8
        or board_linkage_score >= 0.6
    )
    support_dip_entry = any(
        text in "；".join(short_reasons + entry_reasons)
        for text in ["价格贴近短期支撑", "更符合低位进场思路", "可等待更好切入点"]
    )
    pure_technical_trend_ok = not (abs(event_bias) < 0.01 and capital_intent_score < 1.5)
    upper_shadow_ratio = ((high - max(close, open_)) / max(high - low, 0.01)) if high > low else 0.0
    overheat_entry = any(
        [
            ret3 >= 8.0,
            ret5 >= 12.0,
            rsi14 >= 78,
            j >= 92,
            (close > ma5 * 1.06) if ma5 else False,
            (close > boll_up * 1.015) if boll_up else False,
            upper_shadow_ratio >= 0.38 and ret3 > 3.0,
        ]
    )
    strong_board_front_ok = (
        (board_strength >= 1.2 and board_rank <= 3)
        or event_bias >= 0.8
        or capital_intent_score >= 2.2
    )
    trend_rank_score = _calc_trend_rank_score(
        long_score=long_score,
        short_score=short_score,
        entry_score=entry_score,
        rs20=rs20,
        rs10=rs10,
        event_bias=event_bias,
        capital_intent_score=capital_intent_score,
        board_linkage_score=board_linkage_score,
        board_strength=board_strength,
        board_rank=board_rank,
        market_state=str(market_context.get("状态", "中性") or "中性"),
        overheat_entry=overheat_entry,
        support_dip_entry=support_dip_entry,
        ma_trend_ok=ma_trend_ok,
        macd_positive=macd_positive,
    )

    if style == "short_breakout":
        enter = False
        exit_signal = (
            veto
            or close <= stop_loss
            or dist_warning
            or (close < ma5 and macd_hist < prev_macd_hist if ma5 else macd_hist < prev_macd_hist)
            or rs5 < -2
            or (j >= 92 and rsi14 >= 76)
        )
    elif style == "short_dip":
        enter = False
        exit_signal = (
            veto
            or close <= stop_loss
            or dist_warning
            or short_score < 8
            or entry_score < 4
            or rs5 < -2
            or rs10 < -1
            or (close < ma20 * 0.99 if ma20 else False)
            or (close < ma10 * 0.995 if ma10 else False)
            or (j >= 80 and not kdj_golden)
        )
    elif style == "short":
        enter = False
        exit_signal = (
            veto
            or short_score < 8
            or entry_score < 0
            or close <= stop_loss
            or close >= take_profit_1
            or j >= 85
            or rsi14 >= 68
            or dist_warning
        )
    else:
        trend_market_ok = _trend_market_regime_allows_entry(
            market_context,
            entry_score,
            rs20,
            event_bias,
            capital_intent_score,
            board_linkage_score,
        )
        enter = (
            (long_score >= BACKTEST_LONG_MIN_LONG_SCORE or trend_ok)
            and (short_score >= BACKTEST_LONG_MIN_SHORT_SCORE - 2)
            and (entry_score >= BACKTEST_LONG_MIN_ENTRY_SCORE - 2 or rs20 >= BACKTEST_TREND_MIN_RS20 - 0.5)
            and (close >= ma60 * 0.985 if ma60 else True)
            and (ma_trend_ok or entry_score >= 16)
            and ((macd >= macd_signal) or (macd_hist >= prev_macd_hist))
            and (rsi14 <= BACKTEST_LONG_MAX_RSI + 5)
            and (ret10 <= BACKTEST_LONG_MAX_RET10 + 5)
            and expected_profit_pct >= BACKTEST_MIN_EXPECTED_PROFIT_PCT
            and not veto
            and event_bias > EVENT_SCORE_STRONG_NEGATIVE
            and (market_context.get("状态") == "偏强" if LONG_ONLY_IN_STRONG_MARKET else True)
            and trend_market_ok
            and trend_rank_score >= 10
            and not (support_dip_entry and trend_rank_score < 18)
            and not (overheat_entry and trend_rank_score < 22)
        )
        exit_signal = (
            veto
            or long_score < -5
            or (ma60 and close < ma60 and short_score < 0)
            or close <= stop_loss * 0.995
            or close >= take_profit_2
            or rs10 < -3
        )

    candidate_type = "可买" if buy_candidate else "观察"
    suggestion = recommend_position_size(
        {
            "可买入": buy_candidate,
            "候选类型": candidate_type,
            "市场状态": market_context.get("状态", "中性"),
            "短线评分": short_score,
            "进场时机分": entry_score,
            "风险收益比": rr,
            "预期收益率%": expected_profit_pct,
            "策略类型": "长期" if style in {"long", "trend"} else "短线",
        }
    )

    return {
        "date": df_slice.index[-1].strftime("%Y-%m-%d"),
        "close": close,
        "enter": enter,
        "exit_signal": exit_signal,
        "short_score": round(short_score, 1),
        "long_score": round(long_score, 1),
        "entry_score": round(entry_score, 1),
        "setup_label": setup_label,
        "rs5": rs5,
        "rs10": rs10,
        "rs20": rs20,
        "stop_loss": float(stop_loss),
        "take_profit_1": float(take_profit_1),
        "take_profit_2": float(take_profit_2),
        "reason": "；".join(
            (
                ([f"事件分{round(event_bias, 2)}"] if abs(event_bias) >= 0.5 else [])
                + capital_intent_reasons[:1]
                + board_linkage_reasons[:1]
                + short_reasons
                + entry_reasons
            )[:4]
        )
        or ("趋势信号触发" if style in {"long", "trend"} else "短线信号触发"),
        "warning": "；".join(vp_warnings[:3]) if vp_warnings else "",
        "risk_tags": "、".join(risk_tags) if risk_tags else "",
        "event_bias": round(event_bias, 2),
        "capital_intent": round(capital_intent_score, 2),
        "board_linkage": round(board_linkage_score, 2),
        "board_strength": round(board_strength, 2),
        "board_rank": board_rank if board_rank < 999 else 0,
        "trend_rank_score": round(trend_rank_score, 2),
        "event_tags": "、".join([*event_info.get("news_tags", []), *event_info.get("notice_tags", [])][:6]),
        "board_tags": "、".join(([lead_theme] if lead_theme else []) + board_linkage_reasons[:2]),
        "市场中位涨跌幅": market_context.get("中位涨跌幅", 0),
        "市场上涨占比": market_context.get("上涨占比", 0),
        "候选类型": candidate_type,
        "建议买入金额": suggestion["建议买入金额"],
        "建议仓位": suggestion["建议仓位"],
        "建议仓位占比": suggestion["建议仓位占比"],
        "预期收益率%": round(expected_profit_pct, 2),
        "市场状态": market_context.get("状态", "中性"),
    }


def _get_position_budget(cash: float, suggested_amount: float, total_assets: float) -> float:
    base_assets = total_assets if BACKTEST_USE_COMPOUNDING and total_assets > 0 else BACKTEST_INITIAL_CAPITAL
    slot_budget = base_assets / max(BACKTEST_MAX_POSITIONS, 1)
    target_budget = suggested_amount if suggested_amount and suggested_amount > 0 else slot_budget
    if BACKTEST_USE_COMPOUNDING and BACKTEST_INITIAL_CAPITAL > 0 and suggested_amount and suggested_amount > 0:
        target_budget = suggested_amount * (base_assets / BACKTEST_INITIAL_CAPITAL)
    return min(cash, slot_budget, target_budget)


def _shares_for_budget(price: float, budget: float) -> int:
    if price <= 0 or budget <= 0:
        return 0
    shares = int(budget // price)
    shares = (shares // 100) * 100
    return max(shares, 0)


def _mark_to_market(holdings: Dict[str, Holding], daily_rows: Dict[str, pd.Series], data_map: Optional[Dict[str, pd.DataFrame]] = None, current_date=None) -> float:
    market_value = 0.0
    for symbol, holding in holdings.items():
        row = daily_rows.get(symbol)
        if row is None and data_map is not None and current_date is not None and symbol in data_map:
            row = _latest_row_on_or_before(data_map[symbol], current_date)
        if row is None:
            continue
        market_value += holding.shares * float(row["close"])
    return market_value


def _latest_row_on_or_before(df: pd.DataFrame, current_date) -> Optional[pd.Series]:
    if df is None or df.empty:
        return None
    sliced = df[df.index <= current_date]
    if sliced.empty:
        return None
    return sliced.iloc[-1]


def _calc_sell_shares(holding: Holding, sell_ratio: float) -> int:
    if sell_ratio >= 0.99:
        return holding.shares
    shares = int(holding.shares * sell_ratio)
    shares = (shares // 100) * 100
    if shares <= 0:
        shares = min(holding.shares, 100 if holding.shares >= 100 else holding.shares)
    return min(shares, holding.shares)


def _candidate_sort_key(signal: Dict, strategy: str):
    if strategy == "short_breakout":
        return (signal.get("rs10", 0), signal.get("rs5", 0), signal.get("short_score", 0), signal.get("entry_score", 0))
    if strategy == "short_dip":
        return (signal.get("rs10", 0), signal.get("entry_score", 0), signal.get("rs5", 0), signal.get("short_score", 0))
    if strategy in {"trend", "long"}:
        return (
            signal.get("trend_rank_score", 0),
            signal.get("board_strength", 0),
            -signal.get("board_rank", 999),
            signal.get("rs20", 0),
            signal.get("long_score", 0),
            signal.get("entry_score", 0),
        )
    return (signal.get("entry_score", 0), signal.get("short_score", 0), signal.get("long_score", 0))


def _build_symbol_summary(symbols: List[str], strategy: str, trade_records: List[Dict], holdings: Dict[str, Holding], daily_rows: Dict[str, pd.Series]) -> pd.DataFrame:
    rows = []
    strategy_label = _strategy_label(strategy)
    for symbol in symbols:
        name = get_stock_name(symbol)
        sym_trades = [t for t in trade_records if t["代码"] == symbol and t["策略"] == strategy_label]
        realized = round(sum(t["净收益率%"] for t in sym_trades), 2) if sym_trades else 0.0
        wins = sum(1 for t in sym_trades if t["净收益率%"] > 0)
        open_position = holdings.get(symbol)
        unrealized = 0.0
        if open_position and symbol in daily_rows:
            last_close = float(daily_rows[symbol]["close"])
            market_value = open_position.shares * last_close
            sell_fee = _calc_sell_fee(market_value)
            pnl = market_value - sell_fee - open_position.entry_amount - open_position.buy_fee
            unrealized = round((pnl / (open_position.entry_amount + open_position.buy_fee)) * 100, 2)
        rows.append(
            {
                "代码": symbol,
                "名称": name,
                "策略": strategy_label,
                "买入次数": len(sym_trades) + (1 if open_position else 0),
                "已平仓数": len(sym_trades),
                "胜率%": round((wins / len(sym_trades)) * 100, 2) if sym_trades else 0.0,
                "已实现收益率%": realized,
                "浮动收益率%": unrealized,
                "综合收益率%": round(realized + unrealized, 2),
            }
        )
    return pd.DataFrame(rows)


def _simulate_strategy(
    data_map: Dict[str, pd.DataFrame],
    strategy: str,
    days: int,
    benchmark_df: Optional[pd.DataFrame] = None,
    event_map: Optional[Dict[str, Dict[str, List[Dict]]]] = None,
    progress_callback: Optional[Callable[[str, int, int], None]] = None,
    progress_offset: int = 0,
    progress_total: int = 0,
) -> Dict:
    initial_capital = float(BACKTEST_INITIAL_CAPITAL)
    cash = initial_capital
    holdings: Dict[str, Holding] = {}
    trade_records: List[Dict] = []
    pending_exits: Dict[str, Dict] = {}
    cooldown_until: Dict[str, pd.Timestamp] = {}

    all_dates = sorted({idx for df in data_map.values() for idx in df.index})
    if not all_dates:
        return {
            "portfolio": {},
            "summary": pd.DataFrame(),
            "trades": pd.DataFrame(),
            "holdings": pd.DataFrame(),
        }
    cutoff = max(all_dates) - pd.Timedelta(days=days)
    backtest_dates = [d for d in all_dates if d >= cutoff]
    if not backtest_dates:
        backtest_dates = all_dates[-30:]

    prev_assets = initial_capital
    last_day_pnl = 0.0
    last_rows: Dict[str, pd.Series] = {}
    equity_curve: List[float] = []
    event_cache: Dict[str, Dict[str, Dict]] = {}

    for date_index, current_date in enumerate(backtest_dates, start=1):
        date_str = current_date.strftime("%Y-%m-%d")
        daily_rows = {symbol: df.loc[current_date] for symbol, df in data_map.items() if current_date in df.index}
        if not daily_rows:
            continue
        if progress_callback:
            progress_callback(
                f"{_strategy_label(strategy)} {date_str}",
                progress_offset + date_index,
                progress_total,
            )
        market_context = _build_backtest_market_context(daily_rows, data_map, current_date)
        board_linkage_map = _build_board_linkage_map(
            daily_rows,
            data_map,
            current_date,
            benchmark_df,
            event_map=event_map,
            event_cache=event_cache,
        )

        for symbol in list(pending_exits):
            if symbol in holdings and symbol in daily_rows:
                holding = holdings[symbol]
                sell_ratio = float(pending_exits[symbol].get("ratio", 1.0))
                sell_reason = str(pending_exits[symbol].get("reason", "信号卖出"))
                sell_shares = _calc_sell_shares(holding, sell_ratio)
                if sell_shares <= 0:
                    pending_exits.pop(symbol, None)
                    continue
                exit_open = float(daily_rows[symbol]["open"])
                amount = sell_shares * exit_open
                sell_fee = _calc_sell_fee(amount)
                net_cash = amount - sell_fee
                cash += net_cash
                cost_ratio = sell_shares / holding.shares if holding.shares > 0 else 1.0
                allocated_entry_amount = holding.entry_amount * cost_ratio
                allocated_buy_fee = holding.buy_fee * cost_ratio
                pnl = net_cash - allocated_entry_amount - allocated_buy_fee
                cost_base = allocated_entry_amount + allocated_buy_fee
                trade_records.append(
                    {
                        "代码": symbol,
                        "名称": holding.name,
                        "策略": _strategy_label(holding.strategy),
                        "买入日": holding.entry_date,
                        "买入价": round(holding.entry_price, 2),
                        "卖出日": date_str,
                        "卖出价": round(exit_open, 2),
                        "股数": sell_shares,
                        "买入手续费": round(allocated_buy_fee, 2),
                        "卖出费用": round(sell_fee, 2),
                        "已实现盈亏": round(pnl, 2),
                        "净收益率%": round((pnl / cost_base) * 100, 2) if cost_base > 0 else 0.0,
                        "持有天数": holding.held_days,
                        "买入原因": holding.entry_reason,
                        "事件分": round(holding.event_bias, 2),
                        "短线评分": round(holding.short_score, 1),
                        "长期评分": round(holding.long_score, 1),
                        "进场时机分": round(holding.entry_score, 1),
                        "入场市场状态": holding.market_state,
                        "主力意图分": round(holding.capital_intent, 2),
                        "板块联动分": round(holding.board_linkage, 2),
                        "板块强度分": round(float(getattr(holding, "board_strength", 0) or 0), 2),
                        "板块内排名": int(getattr(holding, "board_rank", 0) or 0),
                        "趋势排序分": round(float(getattr(holding, "trend_rank_score", 0) or 0), 2),
                        "事件标签": holding.event_tags,
                        "板块标签": holding.board_tags,
                        "卖出原因": sell_reason,
                    }
                )
                if sell_shares >= holding.shares:
                    holdings.pop(symbol, None)
                    if BACKTEST_SYMBOL_COOLDOWN_DAYS > 0:
                        cooldown_until[symbol] = current_date + pd.Timedelta(days=BACKTEST_SYMBOL_COOLDOWN_DAYS)
                else:
                    holding.shares -= sell_shares
                    holding.entry_amount -= allocated_entry_amount
                    holding.buy_fee -= allocated_buy_fee
            pending_exits.pop(symbol, None)

        for holding in holdings.values():
            holding.held_days += 1
            row = daily_rows.get(holding.symbol)
            if row is not None:
                day_high = float(row.get("high", row.get("close", holding.peak_price)))
                holding.peak_price = max(holding.peak_price, day_high)

        candidate_signals: List[Dict] = []
        for symbol, df in data_map.items():
            if symbol not in daily_rows:
                continue
            row_idx = df.index.get_loc(current_date)
            if isinstance(row_idx, slice):
                row_idx = row_idx.stop - 1
            if isinstance(row_idx, (list, tuple)):
                row_idx = row_idx[-1]
            history = df.iloc[: int(row_idx) + 1]
            event_info = _get_event_info_as_of(symbol, current_date, event_map, event_cache)
            signal = _build_signal(
                symbol,
                get_stock_name(symbol),
                history,
                strategy,
                market_context=market_context,
                benchmark_df=benchmark_df,
                event_map=event_map,
                board_linkage_map=board_linkage_map,
                event_info=event_info,
            )
            if signal is None:
                continue
            if symbol in holdings:
                holding = holdings[symbol]
                current_return_pct = _holding_return_pct(holding, float(signal["close"]))
                min_hold_days = BACKTEST_SHORT_MIN_HOLD_DAYS if _is_short_style(strategy) else BACKTEST_LONG_MIN_HOLD_DAYS
                profit_protect_pct = BACKTEST_SHORT_PROFIT_PROTECT_PCT if _is_short_style(strategy) else BACKTEST_LONG_PROFIT_PROTECT_PCT
                trailing_stop_pct = BACKTEST_SHORT_TRAILING_STOP_PCT if _is_short_style(strategy) else BACKTEST_LONG_TRAILING_STOP_PCT
                trail_triggered = (
                    current_return_pct >= profit_protect_pct
                    and holding.peak_price > 0
                    and float(signal["close"]) <= holding.peak_price * (1 - trailing_stop_pct / 100)
                )
                sell_plan = holding_sell_plan(
                    {"symbol": symbol, "shares": holding.shares, "cost": holding.entry_price},
                    {
                        "现价": signal["close"],
                        "止损点": signal["stop_loss"],
                        "止盈1": signal["take_profit_1"],
                        "短线评分": signal["short_score"],
                        "长期评分": signal["long_score"],
                        "进场时机分": signal["entry_score"],
                        "风险标签": signal["risk_tags"],
                        "市场状态": signal["市场状态"],
                    },
                )
                sell_ratio = float(sell_plan["卖出比例"])
                sell_reason = sell_plan["今天操作"]
                hard_stop = float(signal["close"]) <= float(signal["stop_loss"])
                if holding.held_days < min_hold_days and not hard_stop and not trail_triggered:
                    sell_ratio = 0.0
                elif trail_triggered:
                    sell_ratio = 1.0
                    sell_reason = "浮盈回撤止盈"
                elif signal["exit_signal"] and sell_ratio <= 0:
                    sell_ratio = 1.0
                    sell_reason = "信号转弱/次日卖出"
                if sell_ratio > 0:
                    pending_exits[symbol] = {
                        "reason": sell_reason,
                        "ratio": sell_ratio,
                    }
                continue
            cooldown_date = cooldown_until.get(symbol)
            if cooldown_date is not None and current_date <= cooldown_date:
                continue
            if signal["enter"]:
                candidate_signals.append(
                    {
                        "symbol": symbol,
                        "name": get_stock_name(symbol),
                        "signal": signal,
                    }
                )

        candidate_signals.sort(key=lambda x: _candidate_sort_key(x["signal"], strategy), reverse=True)
        if strategy in {"trend", "long"} and BACKTEST_TREND_DAILY_TOP_N > 0:
            candidate_signals = candidate_signals[:BACKTEST_TREND_DAILY_TOP_N]

        available_slots = max(BACKTEST_MAX_POSITIONS - len(holdings), 0)
        current_total_assets = cash + _mark_to_market(holdings, daily_rows, data_map=data_map, current_date=current_date)
        opened_today = 0
        daily_trade_limit = BACKTEST_TREND_DAILY_TOP_N if strategy in {"trend", "long"} else BACKTEST_MAX_NEW_TRADES_PER_DAY
        for item in candidate_signals:
            if available_slots <= 0 or opened_today >= daily_trade_limit:
                break
            symbol = item["symbol"]
            close_price = float(item["signal"]["close"])
            budget = _get_position_budget(
                cash,
                float(item["signal"].get("建议买入金额", 0) or 0),
                current_total_assets,
            )
            shares = _shares_for_budget(close_price, budget)
            if shares <= 0:
                continue
            amount = shares * close_price
            buy_fee = _calc_buy_fee(amount)
            total_cost = amount + buy_fee
            if total_cost > cash:
                continue
            cash -= total_cost
            holdings[symbol] = Holding(
                symbol=symbol,
                name=item["name"],
                strategy=strategy,
                entry_date=date_str,
                entry_price=close_price,
                shares=shares,
                entry_amount=amount,
                buy_fee=buy_fee,
                entry_reason=item["signal"]["reason"],
                stop_loss=item["signal"]["stop_loss"],
                take_profit_1=item["signal"]["take_profit_1"],
                take_profit_2=item["signal"]["take_profit_2"],
                peak_price=close_price,
                event_bias=float(item["signal"].get("event_bias", 0) or 0),
                capital_intent=float(item["signal"].get("capital_intent", 0) or 0),
                board_linkage=float(item["signal"].get("board_linkage", 0) or 0),
                event_tags=str(item["signal"].get("event_tags", "") or ""),
                board_tags=str(item["signal"].get("board_tags", "") or ""),
                trend_rank_score=float(item["signal"].get("trend_rank_score", 0) or 0),
                short_score=float(item["signal"].get("short_score", 0) or 0),
                long_score=float(item["signal"].get("long_score", 0) or 0),
                entry_score=float(item["signal"].get("entry_score", 0) or 0),
                market_state=str(item["signal"].get("市场状态", "中性") or "中性"),
            )
            holdings[symbol].board_strength = float(item["signal"].get("board_strength", 0) or 0)
            holdings[symbol].board_rank = int(item["signal"].get("board_rank", 0) or 0)
            available_slots -= 1
            opened_today += 1
            current_total_assets = cash + _mark_to_market(holdings, daily_rows, data_map=data_map, current_date=current_date)

        market_value = _mark_to_market(holdings, daily_rows, data_map=data_map, current_date=current_date)
        total_assets = cash + market_value
        last_day_pnl = total_assets - prev_assets
        prev_assets = total_assets
        last_rows = {}
        for symbol, df in data_map.items():
            row = daily_rows.get(symbol)
            if row is None:
                row = _latest_row_on_or_before(df, current_date)
            if row is not None:
                last_rows[symbol] = row
        equity_curve.append(total_assets)

    holding_rows = []
    market_value = 0.0
    for symbol, holding in holdings.items():
        if symbol not in last_rows:
            continue
        last_close = float(last_rows[symbol]["close"])
        position_value = holding.shares * last_close
        est_sell_fee = _calc_sell_fee(position_value)
        pnl = position_value - est_sell_fee - holding.entry_amount - holding.buy_fee
        market_value += position_value
        holding_rows.append(
            {
                "代码": symbol,
                "名称": holding.name,
                "策略": _strategy_label(strategy),
                "买入日": holding.entry_date,
                "买入价": round(holding.entry_price, 2),
                "股数": holding.shares,
                "持仓市值": round(position_value, 2),
                "浮动盈亏": round(pnl, 2),
                "浮动收益率%": round((pnl / (holding.entry_amount + holding.buy_fee)) * 100, 2)
                if holding.entry_amount + holding.buy_fee > 0
                else 0.0,
                "事件分": round(holding.event_bias, 2),
                "短线评分": round(holding.short_score, 1),
                "长期评分": round(holding.long_score, 1),
                "进场时机分": round(holding.entry_score, 1),
                "入场市场状态": holding.market_state,
                "主力意图分": round(holding.capital_intent, 2),
                "板块联动分": round(holding.board_linkage, 2),
                "板块强度分": round(float(getattr(holding, "board_strength", 0) or 0), 2),
                "板块内排名": int(getattr(holding, "board_rank", 0) or 0),
                "趋势排序分": round(float(getattr(holding, "trend_rank_score", 0) or 0), 2),
                "事件标签": holding.event_tags,
                "板块标签": holding.board_tags,
                "买入原因": holding.entry_reason,
            }
        )

    total_assets = cash + market_value
    max_dd = _max_drawdown(equity_curve)
    summary_df = _build_symbol_summary(list(data_map.keys()), strategy, trade_records, holdings, last_rows)
    portfolio = {
        "策略": _strategy_label(strategy),
        "初始资金": round(initial_capital, 2),
        "现金": round(cash, 2),
        "总市值": round(market_value, 2),
        "总资产": round(total_assets, 2),
        f"{days}日盈亏": round(total_assets - initial_capital, 2),
        f"{days}日盈亏率%": round(((total_assets / initial_capital) - 1) * 100, 2) if initial_capital > 0 else 0.0,
        "最后一日盈亏": round(last_day_pnl, 2),
        "最大回撤%": max_dd,
        "已平仓交易数": len(trade_records),
        "当前持仓数": len(holding_rows),
    }
    return {
        "portfolio": portfolio,
        "summary": summary_df,
        "trades": pd.DataFrame(trade_records),
        "holdings": pd.DataFrame(holding_rows),
    }


def run_backtest(
    symbols: List[str],
    style: str,
    days: int = 30,
    force_refresh_kline: bool = False,
    progress_callback: Optional[Callable[[str, int, int], None]] = None,
) -> Dict:
    data_map = {}
    total_symbols = len(symbols)
    for idx, symbol in enumerate(symbols, start=1):
        df = _prepare_backtest_df(symbol, force_refresh_kline=force_refresh_kline)
        if df is not None:
            data_map[symbol] = df
        if progress_callback:
            progress_callback(f"准备K线 {idx}/{total_symbols}", idx, max(total_symbols, 1))

    benchmark_df = _prepare_benchmark_df(days=days)
    event_map: Dict[str, Dict[str, List[Dict]]] = {}
    if EVENT_ENRICH_ENABLED:
        event_symbols = list(data_map.keys())
        for idx, symbol in enumerate(event_symbols, start=1):
            try:
                event_map[symbol] = {
                    "news": (
                        get_recent_stock_events_incremental(symbol)
                        if not force_refresh_kline
                        else get_recent_stock_events(symbol, cache_only=False)
                    ),
                    "notice": (
                        get_recent_stock_notices_incremental(symbol)
                        if not force_refresh_kline
                        else get_recent_stock_notices(symbol, cache_only=False)
                    ),
                }
            except Exception:
                event_map[symbol] = {"news": [], "notice": []}
            if progress_callback:
                progress_callback(
                    f"获取事件 {idx}/{len(event_symbols)}",
                    total_symbols + idx,
                    max(total_symbols + len(event_symbols), 1),
                )
    style_mapping = {
        "short": ["short_breakout", "short_dip"],
        "long": ["trend"],
        "both": ["short_breakout", "short_dip", "trend"],
    }
    strategies = style_mapping.get(style, [style])
    all_dates = sorted({idx for df in data_map.values() for idx in df.index})
    if all_dates:
        cutoff = max(all_dates) - pd.Timedelta(days=days)
        backtest_dates = [d for d in all_dates if d >= cutoff] or all_dates[-30:]
    else:
        backtest_dates = []
    total_steps = max(total_symbols + len(data_map) + len(strategies) * max(len(backtest_dates), 1), 1)
    portfolio_rows = []
    summary_frames = []
    trades_frames = []
    holdings_frames = []

    for strategy_index, strategy in enumerate(strategies):
        offset = total_symbols + len(data_map) + strategy_index * max(len(backtest_dates), 1)
        result = _simulate_strategy(
            data_map,
            strategy,
            days=days,
            benchmark_df=benchmark_df,
            event_map=event_map,
            progress_callback=progress_callback,
            progress_offset=offset,
            progress_total=total_steps,
        )
        portfolio_rows.append(result["portfolio"])
        if not result["summary"].empty:
            summary_frames.append(result["summary"])
        if not result["trades"].empty:
            trades_frames.append(result["trades"])
        if not result["holdings"].empty:
            holdings_frames.append(result["holdings"])

    benchmark_summary = pd.DataFrame()
    if benchmark_df is not None and not benchmark_df.empty and portfolio_rows:
        cutoff = benchmark_df.index.max() - pd.Timedelta(days=days)
        benchmark_slice = benchmark_df[benchmark_df.index >= cutoff].copy()
        if len(benchmark_slice) >= 2:
            start_close = float(benchmark_slice["close"].iloc[0])
            end_close = float(benchmark_slice["close"].iloc[-1])
            benchmark_return = round(((end_close / start_close) - 1) * 100, 2) if start_close > 0 else 0.0
            benchmark_dd = _max_drawdown(benchmark_slice["close"].tolist())
            rows = []
            for item in portfolio_rows:
                strategy_return = float(item.get(f"{days}日盈亏率%", 0) or 0)
                rows.append(
                    {
                        "策略": item.get("策略", ""),
                        "基准": BACKTEST_BENCHMARK_NAME,
                        f"{days}日策略收益率%": round(strategy_return, 2),
                        f"{days}日基准收益率%": benchmark_return,
                        "超额收益率%": round(strategy_return - benchmark_return, 2),
                        "策略最大回撤%": item.get("最大回撤%", 0),
                        "基准最大回撤%": benchmark_dd,
                    }
                )
            benchmark_summary = pd.DataFrame(rows)

    trades_df = pd.concat(trades_frames, ignore_index=True).sort_values(["买入日", "代码"]) if trades_frames else pd.DataFrame()
    loss_attribution_df = _build_loss_attribution(trades_df)

    return {
        "portfolio": pd.DataFrame(portfolio_rows),
        "summary": pd.concat(summary_frames, ignore_index=True) if summary_frames else pd.DataFrame(),
        "trades": trades_df,
        "holdings": pd.concat(holdings_frames, ignore_index=True) if holdings_frames else pd.DataFrame(),
        "benchmark": benchmark_summary,
        "loss_attribution": loss_attribution_df,
    }
