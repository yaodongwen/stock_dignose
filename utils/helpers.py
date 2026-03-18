# -*- coding: utf-8 -*-
"""
utils/helpers.py

通用工具函数
作用：
1. 数值安全转换
2. 百分比变化计算
3. 股票代码转换
4. 股票名称获取
5. DataFrame 列名模糊匹配
6. 通用目录/时间/格式化辅助函数
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Optional

import pandas as pd

from config import STOCK_MAP


def safe_float(x: Any, default: float | None = 0.0) -> float | None:
    """
    安全转 float
    遇到 None / NaN / 非法值时返回 default
    """
    try:
        if x is None:
            return default
        if isinstance(x, float) and math.isnan(x):
            return default
        if pd.isna(x):
            return default
        return float(x)
    except Exception:
        return default


def safe_int(x: Any, default: int | None = 0) -> int | None:
    """
    安全转 int
    """
    try:
        if x is None:
            return default
        if isinstance(x, float) and math.isnan(x):
            return default
        if pd.isna(x):
            return default
        return int(float(x))
    except Exception:
        return default


def clamp(x: float, low: float, high: float) -> float:
    """
    将 x 限制在 [low, high] 区间内
    """
    return max(low, min(high, x))


def pct_change(current: float, previous: float) -> float:
    """
    计算 current 相对 previous 的百分比变化
    """
    if previous == 0:
        return 0.0
    return (current - previous) / previous * 100.0


def ratio(a: float, b: float, default: float = 0.0) -> float:
    """
    安全比值
    """
    if b == 0:
        return default
    return a / b


def round_or_none(value: Any, digits: int = 2) -> Optional[float]:
    """
    安全 round
    """
    val = safe_float(value, None)
    if val is None:
        return None
    return round(val, digits)


def get_stock_name(symbol: str) -> str:
    """
    根据股票代码获取名称
    """
    return STOCK_MAP.get(symbol, symbol)


def is_st_stock(name: str) -> bool:
    """
    判断是否 ST 股票
    """
    if not name:
        return False
    return "ST" in name.upper()


def to_ak_symbol(symbol: str) -> str:
    """
    转换为 akshare 常用股票代码格式
    例：
    600309 -> sh600309
    000001 -> sz000001
    """
    if str(symbol).startswith("6"):
        return f"sh{symbol}"
    return f"sz{symbol}"


def get_sina_symbol(symbol: str) -> str:
    """
    转换为新浪接口常用股票代码格式
    """
    if str(symbol).startswith("6"):
        return f"sh{symbol}"
    elif str(symbol).startswith(("0", "3")):
        return f"sz{symbol}"
    return f"sh{symbol}"


def find_col(df: pd.DataFrame, keywords: Iterable[str]) -> Optional[str]:
    """
    在 DataFrame 的列名中进行模糊匹配
    用于兼容 pandas_ta 不同版本的列名差异

    匹配策略：
    1. 优先找“同时包含全部关键词”的列
    2. 若没有，则找“包含任意关键词”的列
    """
    if df is None or df.empty:
        return None

    keywords = [str(k).lower() for k in keywords]
    cols = list(df.columns)

    # 优先：同时包含全部关键词
    for col in cols:
        col_lower = str(col).lower()
        if all(k in col_lower for k in keywords):
            return col

    # 次优：包含任一关键词
    for col in cols:
        col_lower = str(col).lower()
        if any(k in col_lower for k in keywords):
            return col

    return None


def ensure_columns(df: pd.DataFrame, columns: Iterable[str]) -> bool:
    """
    检查 DataFrame 是否包含指定列
    """
    if df is None or df.empty:
        return False
    return all(col in df.columns for col in columns)


def nearest_value(values: Iterable[float], target: float, default: Optional[float] = None) -> Optional[float]:
    """
    从 values 中找距离 target 最近的值
    """
    values = [v for v in values if v is not None and v > 0]
    if not values:
        return default
    return min(values, key=lambda x: abs(x - target))


def filter_positive(values: Iterable[Any]) -> list[float]:
    """
    过滤出正数列表
    """
    result: list[float] = []
    for v in values:
        fv = safe_float(v, None)
        if fv is not None and fv > 0:
            result.append(fv)
    return result


def format_percent(value: Any, digits: int = 2, with_sign: bool = False) -> str:
    """
    将数值格式化为百分数字符串
    例如：
    3.256 -> '3.26%'
    """
    val = safe_float(value, None)
    if val is None:
        return "N/A"

    if with_sign:
        return f"{val:+.{digits}f}%"
    return f"{val:.{digits}f}%"


def format_number(value: Any, digits: int = 2) -> str:
    """
    普通数值格式化
    """
    val = safe_float(value, None)
    if val is None:
        return "N/A"
    return f"{val:.{digits}f}"


def format_large_number(value: Any) -> str:
    """
    大数字友好显示：
    - >= 1e8 显示为 亿
    - >= 1e4 显示为 万
    """
    val = safe_float(value, None)
    if val is None:
        return "N/A"

    abs_val = abs(val)
    if abs_val >= 1e8:
        return f"{val / 1e8:.2f}亿"
    if abs_val >= 1e4:
        return f"{val / 1e4:.2f}万"
    return f"{val:.2f}"


def deduplicate_keep_order(items: Iterable[Any]) -> list[Any]:
    """
    去重并保持原顺序
    """
    seen = set()
    result = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        result.append(item)
    return result


def top_n_unique_texts(items: Iterable[str], n: int = 5) -> list[str]:
    """
    取前 n 个非空、去重文本
    """
    cleaned = []
    seen = set()

    for item in items:
        text = str(item).strip() if item is not None else ""
        if not text or text in seen:
            continue
        seen.add(text)
        cleaned.append(text)
        if len(cleaned) >= n:
            break

    return cleaned