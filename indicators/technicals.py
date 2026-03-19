# -*- coding: utf-8 -*-
"""
indicators/technicals.py

作用：
1. 统一计算技术指标
2. 标准化 pandas_ta 不同版本的列名
3. 为后续分析模块提供统一字段

依赖：
pip install pandas_ta
"""

from __future__ import annotations

from typing import Optional

import pandas as pd
import pandas_ta as ta

from config import (
    ADX_LENGTH,
    ATR_LENGTH,
    BOLL_LENGTH,
    BOLL_STD,
    EMA_WINDOWS,
    KDJ_LENGTH,
    KDJ_SIGNAL,
    MACD_FAST,
    MACD_SIGNAL,
    MACD_SLOW,
    MA_WINDOWS,
    RANGE_WINDOW,
    RET_WINDOWS,
    RSI_MID,
    RSI_SHORT,
    VOLUME_MA_WINDOWS,
)
from utils.helpers import find_col


def add_technicals(df: pd.DataFrame) -> pd.DataFrame:
    """
    给 K 线数据添加技术指标
    返回添加完指标后的 DataFrame
    """

    if df is None or df.empty:
        return df

    df = df.copy()

    for n in MA_WINDOWS:
        df[f"MA{n}"] = ta.sma(df["close"], length=n)

    for n in EMA_WINDOWS:
        df[f"EMA{n}"] = ta.ema(df["close"], length=n)

    macd = ta.macd(df["close"], fast=MACD_FAST, slow=MACD_SLOW, signal=MACD_SIGNAL)
    if macd is not None and not macd.empty:
        df = pd.concat([df, macd], axis=1)
    _normalize_macd_columns(df)

    kdj = ta.kdj(df["high"], df["low"], df["close"], length=KDJ_LENGTH, signal=KDJ_SIGNAL)
    if kdj is not None and not kdj.empty:
        df = pd.concat([df, kdj], axis=1)
    _normalize_kdj_columns(df)

    df["RSI6"] = ta.rsi(df["close"], length=RSI_SHORT)
    df["RSI14"] = ta.rsi(df["close"], length=RSI_MID)

    boll = ta.bbands(df["close"], length=BOLL_LENGTH, std=BOLL_STD)
    if boll is not None and not boll.empty:
        df = pd.concat([df, boll], axis=1)
    _normalize_boll_columns(df)

    df["ATR14"] = ta.atr(df["high"], df["low"], df["close"], length=ATR_LENGTH)

    adx = ta.adx(df["high"], df["low"], df["close"], length=ADX_LENGTH)
    if adx is not None and not adx.empty:
        df = pd.concat([df, adx], axis=1)
    _normalize_adx_columns(df)

    for n in VOLUME_MA_WINDOWS:
        df[f"VMA{n}"] = ta.sma(df["volume"], length=n)

    df[f"HHV{RANGE_WINDOW}"] = df["high"].rolling(RANGE_WINDOW).max()
    df[f"LLV{RANGE_WINDOW}"] = df["low"].rolling(RANGE_WINDOW).min()

    if RANGE_WINDOW == 20:
        df["HHV20"] = df[f"HHV{RANGE_WINDOW}"]
        df["LLV20"] = df[f"LLV{RANGE_WINDOW}"]

    for n in RET_WINDOWS:
        df[f"RET{n}"] = df["close"].pct_change(n) * 100

    return df


def finalize_technical_rows(df: pd.DataFrame) -> pd.DataFrame:
    """
    仅按分析链路真正需要的关键指标列过滤 NaN，避免因为三方库附带的冗余列
    出现空值而把大量本来可用的样本误删。
    """

    if df is None or df.empty:
        return df

    required_cols = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "MA5",
        "MA10",
        "MA20",
        "MA60",
        "MA120",
        "MACD",
        "MACD_SIGNAL",
        "MACD_HIST",
        "K",
        "D",
        "J",
        "RSI14",
        "BOLL_UP",
        "BOLL_MID",
        "BOLL_LOW",
        "ATR14",
        "ADX",
        "VMA20",
        "HHV20",
        "LLV20",
        "RET10",
        "RET20",
    ]
    usable_cols = [col for col in required_cols if col in df.columns]
    if not usable_cols:
        return df.dropna().copy()
    return df.dropna(subset=usable_cols).copy()


def _normalize_macd_columns(df: pd.DataFrame) -> None:
    macd_col = _find_macd_main_col(df)
    signal_col = _find_macd_signal_col(df)
    hist_col = _find_macd_hist_col(df)

    if macd_col:
        df["MACD"] = df[macd_col]
    if signal_col:
        df["MACD_SIGNAL"] = df[signal_col]
    if hist_col:
        df["MACD_HIST"] = df[hist_col]


def _normalize_kdj_columns(df: pd.DataFrame) -> None:
    k_col = _find_kdj_k_col(df)
    d_col = _find_kdj_d_col(df)
    j_col = _find_kdj_j_col(df)

    if k_col:
        df["K"] = df[k_col]
    if d_col:
        df["D"] = df[d_col]
    if j_col:
        df["J"] = df[j_col]


def _normalize_boll_columns(df: pd.DataFrame) -> None:
    up_col = _find_boll_up_col(df)
    mid_col = _find_boll_mid_col(df)
    low_col = _find_boll_low_col(df)

    if up_col:
        df["BOLL_UP"] = df[up_col]
    if mid_col:
        df["BOLL_MID"] = df[mid_col]
    if low_col:
        df["BOLL_LOW"] = df[low_col]


def _normalize_adx_columns(df: pd.DataFrame) -> None:
    adx_col = _find_adx_col(df)
    if adx_col:
        df["ADX"] = df[adx_col]


def _find_macd_main_col(df: pd.DataFrame) -> Optional[str]:
    cols = list(df.columns)
    for col in cols:
        c = str(col).lower()
        if c.startswith("macd_"):
            return col
    for col in cols:
        c = str(col).lower()
        if "macd" in c and "macds" not in c and "macdh" not in c:
            return col
    return None


def _find_macd_signal_col(df: pd.DataFrame) -> Optional[str]:
    cols = list(df.columns)
    for col in cols:
        c = str(col).lower()
        if c.startswith("macds_"):
            return col
    for col in cols:
        c = str(col).lower()
        if "macds" in c or ("signal" in c and "macd" in c):
            return col
    return None


def _find_macd_hist_col(df: pd.DataFrame) -> Optional[str]:
    cols = list(df.columns)
    for col in cols:
        c = str(col).lower()
        if c.startswith("macdh_"):
            return col
    for col in cols:
        c = str(col).lower()
        if "macdh" in c or ("hist" in c and "macd" in c):
            return col
    return None


def _find_kdj_k_col(df: pd.DataFrame) -> Optional[str]:
    cols = list(df.columns)
    for col in cols:
        c = str(col).lower()
        if c.startswith("k_"):
            return col
    for col in cols:
        if str(col).lower() == "k":
            return col
    return find_col(df, ["k"])


def _find_kdj_d_col(df: pd.DataFrame) -> Optional[str]:
    cols = list(df.columns)
    for col in cols:
        c = str(col).lower()
        if c.startswith("d_"):
            return col
    for col in cols:
        if str(col).lower() == "d":
            return col
    return find_col(df, ["d"])


def _find_kdj_j_col(df: pd.DataFrame) -> Optional[str]:
    cols = list(df.columns)
    for col in cols:
        c = str(col).lower()
        if c.startswith("j_"):
            return col
    for col in cols:
        if str(col).lower() == "j":
            return col
    return find_col(df, ["j"])


def _find_boll_up_col(df: pd.DataFrame) -> Optional[str]:
    cols = list(df.columns)
    for col in cols:
        if str(col).lower().startswith("bbu_"):
            return col
    return find_col(df, ["bbu"])


def _find_boll_mid_col(df: pd.DataFrame) -> Optional[str]:
    cols = list(df.columns)
    for col in cols:
        if str(col).lower().startswith("bbm_"):
            return col
    return find_col(df, ["bbm"])


def _find_boll_low_col(df: pd.DataFrame) -> Optional[str]:
    cols = list(df.columns)
    for col in cols:
        if str(col).lower().startswith("bbl_"):
            return col
    return find_col(df, ["bbl"])


def _find_adx_col(df: pd.DataFrame) -> Optional[str]:
    cols = list(df.columns)
    for col in cols:
        if str(col).lower().startswith("adx_"):
            return col
    return find_col(df, ["adx"])


if __name__ == "__main__":
    from data.fetch_kline import get_kline

    test_symbol = "600309"
    kline = get_kline(test_symbol)
    if kline is not None:
        result = add_technicals(kline)
        print(result.tail())
