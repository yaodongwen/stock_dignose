# -*- coding: utf-8 -*-
"""
data/fetch_dividend.py

作用：
1. 获取个股股息率 / 分红指标
2. 优先兼容新旧 akshare 的乐咕乐股接口
3. 内置缓存，避免重复请求
"""

from __future__ import annotations

import contextlib
import os
from typing import Dict, Iterator, Optional

import pandas as pd
from rich.console import Console

console = Console()

try:
    import akshare as ak

    HAS_AK = True
except Exception:
    HAS_AK = False


_dividend_cache: Dict[str, Optional[float]] = {}
_dividend_method_warning_printed = False
_dividend_runtime_warning_printed = False


def _safe_float(x):
    try:
        if x is None:
            return None
        if isinstance(x, str) and x.strip() in {"", "-", "--", "None", "null"}:
            return None
        if isinstance(x, float) and pd.isna(x):
            return None
        if pd.isna(x):
            return None
        return float(x)
    except Exception:
        return None


@contextlib.contextmanager
def _without_proxy_env() -> Iterator[None]:
    keys = [
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ]
    backup = {k: os.environ.get(k) for k in keys}
    try:
        for key in keys:
            os.environ.pop(key, None)
        yield
    finally:
        for key, value in backup.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _to_ak_symbol(symbol: str) -> str:
    if symbol.startswith("6"):
        return f"sh{symbol}"
    return f"sz{symbol}"


def _extract_dividend_from_df(df: pd.DataFrame) -> Optional[float]:
    if df is None or df.empty:
        return None

    candidate_cols = [
        "dv_ratio",
        "dv_ttm",
        "股息率",
        "股息率TTM",
        "dividend_yield",
    ]

    target_col = None
    for col in candidate_cols:
        if col in df.columns:
            target_col = col
            break

    if target_col is None:
        return None

    series = df[target_col].dropna()
    if series.empty:
        return None

    return _safe_float(series.iloc[-1])


def _get_lg_indicator_df(symbol: str) -> Optional[pd.DataFrame]:
    if not HAS_AK:
        return None

    ak_symbol = _to_ak_symbol(symbol)
    func_names = ["stock_a_lg_indicator", "stock_a_indicator_lg"]

    for func_name in func_names:
        func = getattr(ak, func_name, None)
        if func is None:
            continue
        for kwargs in (
            {"stock": symbol},
            {"symbol": symbol},
            {"stock": ak_symbol},
            {"symbol": ak_symbol},
        ):
            try:
                with _without_proxy_env():
                    df = func(**kwargs)
                if df is not None and not df.empty:
                    return df
            except Exception:
                continue

    return None


def get_dividend_yield(symbol: str) -> Optional[float]:
    """
    获取股息率（%）
    """

    global _dividend_cache, _dividend_method_warning_printed, _dividend_runtime_warning_printed

    if symbol in _dividend_cache:
        return _dividend_cache[symbol]

    if not HAS_AK:
        if not _dividend_method_warning_printed:
            console.print("[yellow]⚠️ 未安装 akshare，无法获取股息率，此维度将跳过[/yellow]")
            _dividend_method_warning_printed = True
        _dividend_cache[symbol] = None
        return None

    df = _get_lg_indicator_df(symbol)
    if df is None:
        if not _dividend_method_warning_printed:
            console.print("[yellow]⚠️ 当前 akshare 版本缺少可用的股息率接口，已跳过该维度[/yellow]")
            _dividend_method_warning_printed = True
        _dividend_cache[symbol] = None
        return None

    try:
        value = _extract_dividend_from_df(df)
        _dividend_cache[symbol] = value
        return value
    except Exception:
        if not _dividend_runtime_warning_printed:
            console.print("[yellow]⚠️ 股息率接口不可用，已跳过该维度[/yellow]")
            _dividend_runtime_warning_printed = True
        _dividend_cache[symbol] = None
        return None


def refresh_dividend(symbol: str):
    if symbol in _dividend_cache:
        del _dividend_cache[symbol]
    return get_dividend_yield(symbol)


if __name__ == "__main__":
    test_symbol = "601088"
    val = get_dividend_yield(test_symbol)
    print(f"{test_symbol} 股息率: {val}")
