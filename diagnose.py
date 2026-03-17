# -*- coding: utf-8 -*-
"""
增强版 A 股自选股技术分析脚本（短线T + 中长期持有双模型）

功能：
1. 获取新浪财经 K 线数据
2. 获取 akshare 实时快照（量比 / 动态PE / PB / 换手率 / 市值）
3. 尝试获取股息率
4. 计算 MACD / KDJ / RSI / BOLL / MA / ATR / ADX / 成交量均线
5. 输出：
   - 短线做T建议
   - 长期持有建议
   - 综合建议
   - 买点 / 止损 / 止盈
   - 买卖原因
   - 风险预警
6. 保存技术分析图

依赖安装：
pip install pandas requests pandas_ta matplotlib mplfinance tabulate rich akshare

注意：
- 本脚本仅供学习研究，不构成投资建议
- akshare / 新浪接口可能随时变动
"""

import os
import time
import math
import warnings
from typing import Optional, Dict, List, Tuple

import requests
import pandas as pd
import pandas_ta as ta
import matplotlib.pyplot as plt
import mplfinance as mpf

from tabulate import tabulate
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

warnings.filterwarnings("ignore")
console = Console()

try:
    import akshare as ak
    HAS_AK = True
except Exception:
    HAS_AK = False


# ========== 基础配置 ==========
OUTPUT_DIR = "stock_charts"
os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.rcParams["font.sans-serif"] = [
    "Arial Unicode MS", "SimHei", "Microsoft YaHei", "Heiti TC", "DejaVu Sans"
]
plt.rcParams["axes.unicode_minus"] = False

stock_map = {
    "600309": "万华化学",
    "601012": "隆基绿能",
    "002064": "华峰化学",
    "601288": "农业银行",
    "000001": "平安银行",
    "002055": "ST得润",
    "002218": "拓日新能",
    "601088": "中国神华",
    "601398": "工商银行",
    "603105": "芯能科技",
    "601231": "环旭电子",
    "000050": "深天马A",
    "601908": "京运通",
}

_spot_cache_df = None
_dividend_cache = {}


# ========== 工具函数 ==========
def safe_float(x, default=0.0):
    try:
        if x is None or (isinstance(x, float) and math.isnan(x)) or pd.isna(x):
            return default
        return float(x)
    except Exception:
        return default


def clamp(x, low, high):
    return max(low, min(high, x))


def pct_change(a, b):
    if b == 0:
        return 0.0
    return (a - b) / b * 100.0


def get_stock_name(symbol: str) -> str:
    return stock_map.get(symbol, symbol)


def to_ak_symbol(symbol: str) -> str:
    if symbol.startswith("6"):
        return f"sh{symbol}"
    return f"sz{symbol}"


def get_sina_symbol(symbol: str) -> str:
    if symbol.startswith("6"):
        return f"sh{symbol}"
    elif symbol.startswith(("0", "3")):
        return f"sz{symbol}"
    return f"sh{symbol}"


def find_col(df: pd.DataFrame, keywords: List[str]) -> Optional[str]:
    """
    在 DataFrame 列中模糊查找包含关键词的列名，兼容 pandas_ta 不同版本命名
    """
    cols = list(df.columns)
    for c in cols:
        lc = str(c).lower()
        if all(k.lower() in lc for k in keywords):
            return c
    for c in cols:
        lc = str(c).lower()
        for k in keywords:
            if k.lower() in lc:
                return c
    return None


# ========== 数据获取：K线 ==========
def get_data_sina(symbol: str, datalen: int = 500) -> Optional[pd.DataFrame]:
    """
    获取新浪 K 线数据
    scale=240 对 A 股通常可近似视为日线
    """
    code = get_sina_symbol(symbol)
    url = (
        "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/"
        f"CN_MarketData.getKLineData?symbol={code}&scale=240&ma=no&datalen={datalen}"
    )

    headers = {
        "User-Agent": "Mozilla/5.0",
        "Referer": "https://finance.sina.com.cn"
    }

    try:
        resp = requests.get(url, headers=headers, timeout=10)
        resp.raise_for_status()

        text = resp.text.strip()
        if not text:
            return None

        data = resp.json()
        if not isinstance(data, list) or len(data) < 120:
            return None

        df = pd.DataFrame(data)
        if "day" in df.columns:
            df.rename(columns={"day": "date"}, inplace=True)

        required_cols = ["open", "high", "low", "close", "volume"]
        for col in required_cols:
            if col not in df.columns:
                return None
            df[col] = pd.to_numeric(df[col], errors="coerce")

        if "amount" in df.columns:
            df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
        else:
            df["amount"] = 0.0

        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date", "open", "high", "low", "close"])
        df.set_index("date", inplace=True)
        df = df.sort_index()
        df = df[~df.index.duplicated(keep="last")]

        if len(df) < 120:
            return None

        return df
    except Exception as e:
        console.print(f"[red]获取 {symbol} K线失败：{e}[/red]")
        return None


# ========== 数据获取：实时快照 ==========
def get_spot_snapshot() -> Optional[pd.DataFrame]:
    global _spot_cache_df
    if _spot_cache_df is not None:
        return _spot_cache_df

    if not HAS_AK:
        return None

    try:
        df = ak.stock_zh_a_spot_em()
        if df is not None and len(df) > 0:
            _spot_cache_df = df.copy()
            return _spot_cache_df
        return None
    except Exception as e:
        console.print(f"[yellow]获取实时快照失败：{e}[/yellow]")
        return None


def get_spot_metrics(symbol: str) -> Dict:
    """
    获取：
    量比、动态PE、PB、换手率、总市值、流通市值、最新价、涨跌幅
    """
    metrics = {
        "量比": None,
        "市盈率_动态": None,
        "市净率": None,
        "换手率": None,
        "总市值": None,
        "流通市值": None,
        "最新价": None,
        "涨跌幅": None,
    }

    df = get_spot_snapshot()
    if df is None or len(df) == 0:
        return metrics

    try:
        code_col = "代码" if "代码" in df.columns else None
        if not code_col:
            return metrics

        row = df[df[code_col].astype(str) == str(symbol)]
        if row.empty:
            return metrics

        row = row.iloc[0]

        def pick(name):
            return row[name] if name in row.index else None

        metrics["量比"] = safe_float(pick("量比"), None)
        metrics["市盈率_动态"] = safe_float(pick("市盈率-动态"), None)
        metrics["市净率"] = safe_float(pick("市净率"), None)
        metrics["换手率"] = safe_float(pick("换手率"), None)
        metrics["总市值"] = safe_float(pick("总市值"), None)
        metrics["流通市值"] = safe_float(pick("流通市值"), None)
        metrics["最新价"] = safe_float(pick("最新价"), None)
        metrics["涨跌幅"] = safe_float(pick("涨跌幅"), None)

        return metrics
    except Exception:
        return metrics


# ========== 数据获取：股息率 ==========
def get_dividend_yield(symbol: str) -> Optional[float]:
    """
    优先尝试个股历史指标中的股息率字段
    拿不到就返回 None
    """
    global _dividend_cache
    if symbol in _dividend_cache:
        return _dividend_cache[symbol]

    if not HAS_AK:
        _dividend_cache[symbol] = None
        return None

    ak_symbol = to_ak_symbol(symbol)
    try:
        df = ak.stock_a_lg_indicator(symbol=ak_symbol)
        if df is None or df.empty:
            _dividend_cache[symbol] = None
            return None

        candidate_cols = [
            "dv_ratio",
            "dv_ttm",
            "股息率",
            "股息率TTM",
            "dividend_yield"
        ]
        target_col = None
        for c in candidate_cols:
            if c in df.columns:
                target_col = c
                break

        if target_col is None:
            _dividend_cache[symbol] = None
            return None

        series = df[target_col].dropna()
        val = safe_float(series.iloc[-1], None) if len(series) > 0 else None
        _dividend_cache[symbol] = val
        return val
    except Exception:
        _dividend_cache[symbol] = None
        return None


# ========== 指标计算 ==========
def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # MA
    for n in [5, 10, 20, 30, 60, 120]:
        df[f"MA{n}"] = ta.sma(df["close"], length=n)

    # EMA
    for n in [12, 26]:
        df[f"EMA{n}"] = ta.ema(df["close"], length=n)

    # MACD
    macd = ta.macd(df["close"], fast=12, slow=26, signal=9)
    df = pd.concat([df, macd], axis=1)

    # KDJ
    kdj = ta.kdj(df["high"], df["low"], df["close"], length=9, signal=3)
    df = pd.concat([df, kdj], axis=1)

    # RSI
    df["RSI6"] = ta.rsi(df["close"], length=6)
    df["RSI14"] = ta.rsi(df["close"], length=14)

    # BOLL
    boll = ta.bbands(df["close"], length=20, std=2)
    df = pd.concat([df, boll], axis=1)

    # ATR
    df["ATR14"] = ta.atr(df["high"], df["low"], df["close"], length=14)

    # ADX
    adx = ta.adx(df["high"], df["low"], df["close"], length=14)
    df = pd.concat([df, adx], axis=1)

    # 成交量均线
    df["VMA5"] = ta.sma(df["volume"], length=5)
    df["VMA10"] = ta.sma(df["volume"], length=10)
    df["VMA20"] = ta.sma(df["volume"], length=20)

    # 20日高低点
    df["HHV20"] = df["high"].rolling(20).max()
    df["LLV20"] = df["low"].rolling(20).min()

    # 10日 / 20日收益率
    df["RET10"] = df["close"].pct_change(10) * 100
    df["RET20"] = df["close"].pct_change(20) * 100

    return df


# ========== 量价预警 ==========
def detect_volume_price_signals(df: pd.DataFrame, spot: Dict) -> Tuple[List[str], int]:
    """
    返回：
    - 预警列表
    - 对短线评分的修正值
    """
    warnings_list = []
    score_adj = 0

    if len(df) < 3:
        return warnings_list, score_adj

    last = df.iloc[-1]
    prev = df.iloc[-2]

    close = safe_float(last["close"])
    prev_close = safe_float(prev["close"])
    open_ = safe_float(last["open"])
    high = safe_float(last["high"])
    low = safe_float(last["low"])
    volume = safe_float(last["volume"])

    vma5 = safe_float(last["VMA5"])
    atr = safe_float(last["ATR14"])
    ratio_vol = volume / vma5 if vma5 > 0 else 1.0
    price_change = pct_change(close, prev_close)
    body = abs(close - open_)
    volume_ratio = safe_float(spot.get("量比"), None)

    # 巨量
    if ratio_vol >= 2.2 or (volume_ratio is not None and volume_ratio >= 2.5):
        warnings_list.append("巨量波动：成交量显著高于短期均量，次日分歧可能加大")
        score_adj += 2

    # 缩量
    if ratio_vol <= 0.7:
        warnings_list.append("缩量运行：资金参与度不足，走势延续性可能偏弱")
        score_adj -= 3

    # 放量上涨
    if price_change > 2 and ratio_vol > 1.5:
        warnings_list.append("放量上涨：上涨得到量能确认，短线偏强")
        score_adj += 8

    # 放量下跌
    if price_change < -2 and ratio_vol > 1.5:
        warnings_list.append("放量下跌：抛压较重，短线需谨慎")
        score_adj -= 10

    # 放量滞涨
    if abs(price_change) < 1 and ratio_vol > 1.8:
        warnings_list.append("放量滞涨：量能放大但价格未明显上行，需警惕上方抛压")
        score_adj -= 8

    # 缩量上涨
    if price_change > 1 and ratio_vol < 0.85:
        warnings_list.append("缩量上涨：反弹力度一般，持续性需观察")
        score_adj -= 2

    # 缩量下跌
    if price_change < -1 and ratio_vol < 0.85:
        warnings_list.append("缩量下跌：抛压有限，更多像弱势整理")
        score_adj += 1

    # 长上影 + 放量
    upper_shadow = high - max(open_, close)
    if atr > 0 and upper_shadow > 0.8 * atr and ratio_vol > 1.5:
        warnings_list.append("长上影放量：冲高回落明显，短线存在资金兑现")
        score_adj -= 8

    # 长阴 + 放量
    if price_change < -3 and body > 0.8 * atr and ratio_vol > 1.5:
        warnings_list.append("放量长阴：短线情绪明显转弱")
        score_adj -= 10

    # 长阳 + 放量
    if price_change > 3 and body > 0.8 * atr and ratio_vol > 1.5:
        warnings_list.append("放量长阳：短线趋势强化，但次日不宜盲目追高")
        score_adj += 6

    # 真实量比提示
    if volume_ratio is not None:
        if volume_ratio >= 2.5:
            warnings_list.append(f"量比{volume_ratio:.2f}：显著放量，波动会加大")
        elif volume_ratio <= 0.7:
            warnings_list.append(f"量比{volume_ratio:.2f}：明显缩量，活跃度偏低")

    return warnings_list, score_adj


# ========== 估值 / 股息评价 ==========
def evaluate_valuation_and_dividend(
    pe_dynamic: Optional[float],
    pb: Optional[float],
    dividend_yield: Optional[float],
    is_bank_like: bool = False,
) -> Tuple[int, List[str]]:
    """
    给长期持有模型打分
    这是朴素规则，不替代行业估值比较
    """
    score = 0
    reasons = []

    # PE
    if pe_dynamic is None:
        reasons.append("未获取到动态PE，估值维度暂不参与判断")
    else:
        if pe_dynamic <= 0:
            score -= 8
            reasons.append("动态PE为负或异常，盈利质量需谨慎")
        elif pe_dynamic < 8:
            score += 14
            reasons.append("动态PE较低，估值相对有吸引力")
        elif pe_dynamic < 15:
            score += 10
            reasons.append("动态PE处于合理偏低区间")
        elif pe_dynamic < 25:
            score += 4
            reasons.append("动态PE处于中性区间")
        elif pe_dynamic < 40:
            score -= 4
            reasons.append("动态PE偏高，长期回报空间受压")
        else:
            score -= 10
            reasons.append("动态PE较高，长期持有对业绩兑现要求较高")

    # PB
    if pb is not None:
        if pb < 1.2:
            score += 8
            reasons.append("PB较低，安全边际相对更好")
        elif pb < 2.5:
            score += 3
            reasons.append("PB处于可接受区间")
        elif pb > 5:
            score -= 6
            reasons.append("PB较高，估值消化压力偏大")

    # 股息率
    if dividend_yield is None:
        reasons.append("未获取到股息率，红利维度暂不参与判断")
    else:
        if dividend_yield >= 5:
            score += 16
            reasons.append("股息率较高，适合偏收息思路")
        elif dividend_yield >= 3:
            score += 10
            reasons.append("股息率尚可，对长期持有有一定支撑")
        elif dividend_yield >= 1:
            score += 3
            reasons.append("存在一定股息收益")
        else:
            score -= 2
            reasons.append("股息率较低，对长期持有吸引力一般")

    return score, reasons


# ========== 核心分析 ==========
def analyze_stock(symbol: str) -> Optional[Dict]:
    df = get_data_sina(symbol)
    if df is None:
        return None

    try:
        df = add_indicators(df).dropna()
        if len(df) < 80:
            return None

        spot = get_spot_metrics(symbol)
        dividend_yield = get_dividend_yield(symbol)

        last = df.iloc[-1]
        prev = df.iloc[-2]

        close = safe_float(last["close"])
        open_ = safe_float(last["open"])
        prev_close = safe_float(prev["close"])
        volume = safe_float(last["volume"])

        ma5 = safe_float(last["MA5"])
        ma10 = safe_float(last["MA10"])
        ma20 = safe_float(last["MA20"])
        ma60 = safe_float(last["MA60"])
        ma120 = safe_float(last["MA120"])

        macd_col = find_col(df, ["macd_12_26_9"])
        macds_col = find_col(df, ["macds_12_26_9"])
        macdh_col = find_col(df, ["macdh_12_26_9"])

        macd = safe_float(last[macd_col]) if macd_col else 0
        macds = safe_float(last[macds_col]) if macds_col else 0
        macdh = safe_float(last[macdh_col]) if macdh_col else 0
        prev_macdh = safe_float(prev[macdh_col]) if macdh_col else 0

        k_col = find_col(df, ["k_9_3"])
        d_col = find_col(df, ["d_9_3"])
        j_col = find_col(df, ["j_9_3"])

        k = safe_float(last[k_col]) if k_col else 0
        d = safe_float(last[d_col]) if d_col else 0
        j = safe_float(last[j_col]) if j_col else 0
        prev_k = safe_float(prev[k_col]) if k_col else 0
        prev_d = safe_float(prev[d_col]) if d_col else 0

        rsi14 = safe_float(last["RSI14"])

        boll_upper = safe_float(last.get("BBU_20_2.0", 0))
        boll_mid = safe_float(last.get("BBM_20_2.0", 0))
        boll_lower = safe_float(last.get("BBL_20_2.0", 0))

        atr = safe_float(last["ATR14"])
        adx_col = find_col(df, ["adx_14"])
        adx_val = safe_float(last[adx_col]) if adx_col else 0

        vma5 = safe_float(last["VMA5"])
        vma20 = safe_float(last["VMA20"])

        ret10 = safe_float(last["RET10"])
        ret20 = safe_float(last["RET20"])
        hhv20 = safe_float(last["HHV20"])
        llv20 = safe_float(last["LLV20"])

        volume_ratio = spot.get("量比")
        pe_dynamic = spot.get("市盈率_动态")
        pb = spot.get("市净率")
        turnover = spot.get("换手率")

        name = get_stock_name(symbol)

        # ========== 短线评分 ==========
        short_score = 0
        short_reasons = []

        # 趋势
        if close > ma20 > ma60:
            short_score += 16
            short_reasons.append("价格位于MA20和MA60上方，短中期趋势偏强")
        elif close > ma20:
            short_score += 8
            short_reasons.append("价格站上MA20，短线环境尚可")
        elif close < ma20 < ma60:
            short_score -= 16
            short_reasons.append("价格位于MA20和MA60下方，短线环境偏弱")
        else:
            short_reasons.append("趋势方向一般")

        if ma5 > ma10 > ma20:
            short_score += 8
            short_reasons.append("短期均线多头排列")
        elif ma5 < ma10 < ma20:
            short_score -= 8
            short_reasons.append("短期均线空头排列")

        # MACD
        if macd > macds and macdh > prev_macdh:
            short_score += 12
            short_reasons.append("MACD金叉区且红柱放大")
        elif macd > macds:
            short_score += 6
            short_reasons.append("MACD位于强势区")
        elif macd < macds and macdh < prev_macdh:
            short_score -= 12
            short_reasons.append("MACD死叉且绿柱扩大")
        else:
            short_reasons.append("MACD中性")

        # KDJ
        kdj_golden = (prev_k <= prev_d) and (k > d)
        kdj_dead = (prev_k >= prev_d) and (k < d)

        if j < 15 and kdj_golden:
            short_score += 14
            short_reasons.append("KDJ低位金叉，存在反弹交易机会")
        elif j < 20:
            short_score += 8
            short_reasons.append("KDJ处于低位区域")
        elif j > 95:
            short_score -= 10
            short_reasons.append("J值偏高，短线过热")
        elif j > 85 and kdj_dead:
            short_score -= 12
            short_reasons.append("KDJ高位死叉，回调风险增加")

        # RSI
        if rsi14 < 30:
            short_score += 10
            short_reasons.append("RSI14进入超卖区域")
        elif 35 <= rsi14 <= 65:
            short_score += 5
            short_reasons.append("RSI14处于相对健康区间")
        elif rsi14 > 75:
            short_score -= 10
            short_reasons.append("RSI14偏高，追高风险增加")

        # BOLL
        if close <= boll_lower * 1.02:
            short_score += 6
            short_reasons.append("价格接近布林下轨，适合观察低吸")
        elif close >= boll_upper * 0.98:
            short_score -= 6
            short_reasons.append("价格接近布林上轨，不宜激进追高")

        # ADX
        if adx_val >= 25:
            short_score += 6
            short_reasons.append("ADX较高，当前趋势具备一定延续性")
        elif adx_val < 18:
            short_reasons.append("ADX不高，市场更像震荡")

        # 量比
        if volume_ratio is not None:
            if 1.2 <= volume_ratio <= 2.5:
                short_score += 8
                short_reasons.append(f"量比{volume_ratio:.2f}，活跃度较好")
            elif volume_ratio > 3:
                short_score -= 3
                short_reasons.append(f"量比{volume_ratio:.2f}过高，波动和分歧增大")
            elif volume_ratio < 0.8:
                short_score -= 4
                short_reasons.append(f"量比{volume_ratio:.2f}偏低，活跃度不足")

        # 20日位置
        if hhv20 > 0 and close >= hhv20 * 0.98:
            short_score += 6
            short_reasons.append("接近20日高点，若放量突破可看强势延续")
        elif llv20 > 0 and close <= llv20 * 1.03:
            short_score += 4
            short_reasons.append("接近20日低位，适合观察反弹交易")

        # 动量
        if ret10 > 8:
            short_score += 5
            short_reasons.append("10日动量较强")
        elif ret10 < -8:
            short_score -= 5
            short_reasons.append("10日动量偏弱")

        # 量价预警修正
        signal_warnings, signal_adj = detect_volume_price_signals(df, spot)
        short_score += signal_adj

        # ST 惩罚
        if "ST" in name.upper():
            short_score -= 12
            signal_warnings.append("ST标的：事件和基本面风险较高，短线仓位宜更谨慎")

        short_score = clamp(short_score, -100, 100)

        # ========== 长期评分 ==========
        long_score = 0
        long_reasons = []

        # 趋势过滤
        if close > ma60 > ma120:
            long_score += 15
            long_reasons.append("价格位于MA60和MA120上方，中长期趋势较好")
        elif close > ma60:
            long_score += 8
            long_reasons.append("价格站上MA60，中期仍有支撑")
        elif close < ma60 < ma120:
            long_score -= 15
            long_reasons.append("价格位于MA60和MA120下方，中长期趋势偏弱")

        # 估值 / 红利
        val_div_score, val_div_reasons = evaluate_valuation_and_dividend(
            pe_dynamic=pe_dynamic,
            pb=pb,
            dividend_yield=dividend_yield,
            is_bank_like=("银行" in name)
        )
        long_score += val_div_score
        long_reasons.extend(val_div_reasons)

        # 波动率
        if close > 0 and atr / close > 0.06:
            long_score -= 5
            long_reasons.append("ATR相对较高，波动较大，不利于稳健长期持有")
        elif close > 0 and atr / close < 0.03:
            long_score += 3
            long_reasons.append("波动相对温和，更适合中长期配置")

        # 量价结构
        if volume < vma20 and close > ma60:
            long_score += 2
            long_reasons.append("缩量但仍在中期均线上方，筹码相对稳定")
        if ret20 < -15:
            long_score -= 5
            long_reasons.append("20日跌幅较大，中长期仍需确认企稳")

        # ST 惩罚
        if "ST" in name.upper():
            long_score -= 25
            long_reasons.append("ST标的不适合作为长期稳健持有品种")

        long_score = clamp(long_score, -100, 100)

        # ========== 信号解释 ==========
        if short_score >= 55:
            short_signal = "短线偏强"
            short_action = "可分批低吸 / 回踩参与做T"
        elif short_score >= 35:
            short_signal = "短线观察偏多"
            short_action = "小仓位试错"
        elif short_score >= 10:
            short_signal = "短线中性"
            short_action = "观察为主"
        elif short_score >= -10:
            short_signal = "短线偏弱震荡"
            short_action = "不追高，等待信号"
        elif short_score >= -35:
            short_signal = "短线偏空"
            short_action = "减仓或回避"
        else:
            short_signal = "短线明显转弱"
            short_action = "回避为主"

        if long_score >= 55:
            long_signal = "适合中长期跟踪/持有"
            long_action = "可考虑趋势持有 + 逢回调配置"
        elif long_score >= 35:
            long_signal = "长期价值一般偏可接受"
            long_action = "适合观察，不宜重仓"
        elif long_score >= 10:
            long_signal = "长期中性"
            long_action = "仅作备选"
        elif long_score >= -10:
            long_signal = "长期性价比一般"
            long_action = "暂不作为长期核心仓"
        else:
            long_signal = "不适合长期持有"
            long_action = "长期配置回避"

        # ========== 综合建议 ==========
        if short_score >= 45 and long_score >= 35:
            final_action = "短线可做T，中线可持有"
            style_tag = "短中兼顾型"
        elif short_score >= 45 and long_score < 35:
            final_action = "更适合短线，不适合长期死拿"
            style_tag = "短线交易型"
        elif short_score < 35 and long_score >= 45:
            final_action = "更适合长期跟踪，短线不宜频繁折腾"
            style_tag = "中长期配置型"
        else:
            final_action = "观望为主"
            style_tag = "观望型"

        # ========== 买点 / 止损 / 止盈 ==========
        support_candidates = [x for x in [ma5, ma10, ma20, boll_mid, llv20] if x and x > 0]
        resistance_candidates = [x for x in [boll_upper, hhv20] if x and x > 0]

        nearest_support = min(support_candidates, key=lambda x: abs(close - x)) if support_candidates else close * 0.97
        nearest_resistance = max(resistance_candidates) if resistance_candidates else close * 1.08

        # 短线买点
        if short_score >= 35:
            buy_low = min(close, nearest_support * 1.005)
            buy_high = max(close, nearest_support * 1.03)
        else:
            buy_low = nearest_support * 0.98
            buy_high = nearest_support * 1.01

        # 止损
        stop_loss = min(nearest_support - 1.2 * atr, close - 1.5 * atr)
        stop_loss = max(stop_loss, llv20 * 0.97 if llv20 > 0 else close * 0.92)

        # 止盈
        take_profit_1 = max(close + 1.5 * atr, nearest_resistance * 0.98)
        take_profit_2 = max(close + 3.0 * atr, nearest_resistance * 1.03)

        risk = max(close - stop_loss, 0.01)
        reward = max(take_profit_1 - close, 0.01)
        rr = reward / risk

        # 长期参考买点
        long_buy_zone_low = ma60 * 0.98 if ma60 > 0 else close * 0.92
        long_buy_zone_high = ma20 * 1.01 if ma20 > 0 else close * 0.98

        # ========== 风险标签 ==========
        risk_tags = []
        if j > 90:
            risk_tags.append("短线过热")
        if rsi14 > 75:
            risk_tags.append("RSI超买")
        if close < ma20 and close < ma60:
            risk_tags.append("中期弱势")
        if volume < vma5 and close < prev_close:
            risk_tags.append("量能不足")
        if pe_dynamic is not None and pe_dynamic > 35:
            risk_tags.append("估值偏高")
        if dividend_yield is not None and dividend_yield >= 5:
            risk_tags.append("高股息")
        if "ST" in name.upper():
            risk_tags.append("ST风险")
        if not risk_tags:
            risk_tags.append("风险可控")

        # ========== 理由提炼 ==========
        positive_pool = []
        negative_pool = []

        for text in short_reasons:
            if any(x in text for x in ["偏强", "金叉", "低位", "健康", "较好", "突破", "确认", "支撑", "吸引力", "适合", "高股息", "合理", "稳定"]):
                positive_pool.append(text)
        for text in long_reasons:
            if any(x in text for x in ["较好", "支撑", "吸引力", "高股息", "合理", "稳定", "适合", "安全边际"]):
                positive_pool.append(text)

        for text in short_reasons:
            if any(x in text for x in ["偏弱", "死叉", "回调", "过热", "追高", "不足", "分歧", "风险"]):
                negative_pool.append(text)
        for text in long_reasons:
            if any(x in text for x in ["偏弱", "较高", "压力", "谨慎", "不适合", "波动", "回避"]):
                negative_pool.append(text)

        negative_pool.extend(signal_warnings)

        buy_reasons = positive_pool[:5] if positive_pool else ["暂无特别突出的买入优势"]
        sell_reasons = negative_pool[:5] if negative_pool else ["暂无特别突出的卖出理由"]

        if rr < 1.2:
            sell_reasons.append("当前短线风险收益比一般，不宜追高")
            short_score -= 5
            short_score = clamp(short_score, -100, 100)

        return {
            "代码": symbol,
            "名称": name,
            "现价": round(close, 2),

            "短线评分": round(short_score, 1),
            "短线信号": short_signal,
            "短线建议": short_action,

            "长期评分": round(long_score, 1),
            "长期信号": long_signal,
            "长期建议": long_action,

            "综合风格": style_tag,
            "综合建议": final_action,

            "短线买点区间": f"{buy_low:.2f} - {buy_high:.2f}",
            "长期参考买点": f"{long_buy_zone_low:.2f} - {long_buy_zone_high:.2f}",
            "止损点": round(stop_loss, 2),
            "止盈1": round(take_profit_1, 2),
            "止盈2": round(take_profit_2, 2),
            "风险收益比": round(rr, 2),

            "量比": round(volume_ratio, 2) if volume_ratio is not None else None,
            "换手率": round(turnover, 2) if turnover is not None else None,
            "动态PE": round(pe_dynamic, 2) if pe_dynamic is not None else None,
            "PB": round(pb, 2) if pb is not None else None,
            "股息率": round(dividend_yield, 2) if dividend_yield is not None else None,

            "MACD柱": round(macdh, 4),
            "K": round(k, 2),
            "D": round(d, 2),
            "J": round(j, 2),
            "RSI14": round(rsi14, 2),
            "ADX": round(adx_val, 2),
            "MA20": round(ma20, 2),
            "MA60": round(ma60, 2),

            "风险标签": "、".join(risk_tags),
            "预警信号": "；".join(signal_warnings) if signal_warnings else "暂无明显量价预警",
            "买入原因": "；".join(buy_reasons),
            "卖出原因": "；".join(sell_reasons),

            "df": df
        }

    except Exception as e:
        console.print(f"[red]分析 {symbol} 失败：{e}[/red]")
        return None


# ========== 图表绘制 ==========
def plot_stock_chart(symbol: str, result: Dict):
    df = result["df"].copy().tail(120)

    apds = []
    used_panels = {0}

    # 主图：均线
    for col in ["MA5", "MA10", "MA20", "MA60"]:
        if col in df.columns:
            apds.append(mpf.make_addplot(df[col], panel=0, width=1))

    # 主图：布林带
    for col in ["BBU_20_2.0", "BBM_20_2.0", "BBL_20_2.0"]:
        if col in df.columns:
            apds.append(mpf.make_addplot(df[col], panel=0, width=0.8))

    next_panel = 1

    # MACD
    macd_col = find_col(df, ["macd_12_26_9"])
    macds_col = find_col(df, ["macds_12_26_9"])
    macdh_col = find_col(df, ["macdh_12_26_9"])
    if macd_col and macds_col and macdh_col:
        apds.append(mpf.make_addplot(df[macd_col], panel=next_panel, ylabel="MACD"))
        apds.append(mpf.make_addplot(df[macds_col], panel=next_panel))
        apds.append(mpf.make_addplot(df[macdh_col], panel=next_panel, type="bar"))
        used_panels.add(next_panel)
        next_panel += 1

    # KDJ
    k_col = find_col(df, ["k_9_3"])
    d_col = find_col(df, ["d_9_3"])
    j_col = find_col(df, ["j_9_3"])
    if k_col and d_col and j_col:
        apds.append(mpf.make_addplot(df[k_col], panel=next_panel, ylabel="KDJ"))
        apds.append(mpf.make_addplot(df[d_col], panel=next_panel))
        apds.append(mpf.make_addplot(df[j_col], panel=next_panel))
        used_panels.add(next_panel)
        next_panel += 1

    # RSI
    if "RSI14" in df.columns:
        apds.append(mpf.make_addplot(df["RSI14"], panel=next_panel, ylabel="RSI"))
        used_panels.add(next_panel)
        next_panel += 1

    title = (
        f"{result['名称']}({symbol}) | 现价:{result['现价']} | "
        f"短线:{result['短线评分']} | 长期:{result['长期评分']} | {result['综合建议']}"
    )

    file_path = os.path.join(OUTPUT_DIR, f"{symbol}.png")
    panel_count = len(used_panels)
    panel_ratios = [6] + [2] * (panel_count - 1)

    try:
        mpf.plot(
            df,
            type="candle",
            volume=False,
            addplot=apds,
            figsize=(14, 10),
            title=title,
            style="yahoo",
            panel_ratios=tuple(panel_ratios),
            savefig=file_path,
            tight_layout=True
        )
    except Exception as e:
        console.print(f"[red]绘图 {symbol} 失败：{e}[/red]")


# ========== 展示 ==========
def show_rich_table(results: List[Dict]):
    table = Table(title="自选股双模型分析结果", show_lines=True)

    columns = [
        "名称", "现价",
        "短线评分", "短线建议",
        "长期评分", "长期建议",
        "量比", "动态PE", "股息率",
        "短线买点区间", "止损点", "止盈1",
        "综合建议", "风险标签"
    ]
    for col in columns:
        table.add_column(col, justify="center")

    for r in results:
        table.add_row(
            str(r["名称"]),
            str(r["现价"]),
            str(r["短线评分"]),
            str(r["短线建议"]),
            str(r["长期评分"]),
            str(r["长期建议"]),
            str(r["量比"]),
            str(r["动态PE"]),
            str(r["股息率"]),
            str(r["短线买点区间"]),
            str(r["止损点"]),
            str(r["止盈1"]),
            str(r["综合建议"]),
            str(r["风险标签"]),
        )

    console.print(table)


def show_detail_panels(results: List[Dict], top_n: int = 5):
    for r in results[:top_n]:
        content = (
            f"[bold]短线信号：[/bold]{r['短线信号']} / {r['短线建议']}\n"
            f"[bold]长期信号：[/bold]{r['长期信号']} / {r['长期建议']}\n"
            f"[bold]综合建议：[/bold]{r['综合建议']}（{r['综合风格']}）\n\n"

            f"[bold]短线买点：[/bold]{r['短线买点区间']}\n"
            f"[bold]长期参考买点：[/bold]{r['长期参考买点']}\n"
            f"[bold]止损点：[/bold]{r['止损点']}\n"
            f"[bold]止盈1：[/bold]{r['止盈1']}\n"
            f"[bold]止盈2：[/bold]{r['止盈2']}\n"
            f"[bold]风险收益比：[/bold]{r['风险收益比']}\n\n"

            f"[bold]量比 / 换手率：[/bold]{r['量比']} / {r['换手率']}\n"
            f"[bold]动态PE / PB / 股息率：[/bold]{r['动态PE']} / {r['PB']} / {r['股息率']}\n\n"

            f"[bold]买入原因：[/bold]{r['买入原因']}\n\n"
            f"[bold]卖出原因：[/bold]{r['卖出原因']}\n\n"
            f"[bold]量价预警：[/bold]{r['预警信号']}"
        )
        console.print(Panel(content, title=f"{r['名称']} | 短线{r['短线评分']} / 长期{r['长期评分']}"))


# ========== 主程序 ==========
def main():
    watchlist = [
        "600309",
        "601012",
        "002064",
        "601288",
        "000001",
        "002055",
        "002218",
        "601088",
        "601398",
        "603105",
        "601231",
        "000050",
        "601908",
    ]

    if not HAS_AK:
        console.print("[yellow]未安装 akshare，量比 / PE / PB / 股息率等维度将无法完整获取。[/yellow]")

    console.print(f"\n[bold cyan]正在扫描 {len(watchlist)} 只股票...[/bold cyan]\n")

    results = []
    for i, symbol in enumerate(watchlist, 1):
        console.print(f"[yellow]({i}/{len(watchlist)}) 分析中：{symbol} {get_stock_name(symbol)}[/yellow]")
        result = analyze_stock(symbol)
        if result:
            results.append(result)
            plot_stock_chart(symbol, result)
        else:
            console.print(f"[red]跳过 {symbol}：数据不足或分析失败[/red]")
        time.sleep(0.15)

    if not results:
        console.print("[bold red]未获取到有效结果，请检查网络、股票代码或依赖环境。[/bold red]")
        return

    # 综合排序：短线 55%，长期 45%
    display_results = sorted(
        results,
        key=lambda x: (x["短线评分"] * 0.55 + x["长期评分"] * 0.45),
        reverse=True
    )

    console.print("\n[bold green]扫描完成，按综合优先级排序：[/bold green]\n")
    show_rich_table(display_results)

    df_show = pd.DataFrame([
        {
            "名称": r["名称"],
            "现价": r["现价"],
            "短线评分": r["短线评分"],
            "长期评分": r["长期评分"],
            "量比": r["量比"],
            "动态PE": r["动态PE"],
            "股息率": r["股息率"],
            "短线买点区间": r["短线买点区间"],
            "长期参考买点": r["长期参考买点"],
            "止损点": r["止损点"],
            "止盈1": r["止盈1"],
            "综合建议": r["综合建议"],
            "风险标签": r["风险标签"],
        }
        for r in display_results
    ])

    print("\n" + "=" * 150)
    print(tabulate(df_show, headers="keys", tablefmt="github", showindex=False))
    print("=" * 150)

    console.print("\n[bold magenta]前5名详细理由：[/bold magenta]\n")
    show_detail_panels(display_results, top_n=min(5, len(display_results)))

    console.print(f"\n[bold cyan]图表已保存到目录：{OUTPUT_DIR}[/bold cyan]")
    console.print("[bold white on red]免责声明：本脚本仅供学习研究，不构成投资建议。[/bold white on red]")


if __name__ == "__main__":
    main()

