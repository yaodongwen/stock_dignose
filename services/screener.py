# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import pandas as pd
from rich.console import Console

from config import STOCK_MAP
from data.fetch_spot import fetch_a_share_code_list, fetch_spot_dataframe

console = Console()

MARKET_SCAN_DEFAULT_PRELIMIT = 300


def generate_fallback_market_symbols(limit: int) -> List[str]:
    ranges = [
        (600000, 605999),
        (1, 3999),
        (300001, 301999),
        (688001, 689999),
    ]
    symbols: List[str] = []
    cursor = 0

    while len(symbols) < limit:
        appended = False
        for start, end in ranges:
            code = start + cursor
            if code <= end:
                symbols.append(f"{code:06d}")
                appended = True
                if len(symbols) >= limit:
                    break
        if not appended:
            break
        cursor += 1

    return symbols


def parse_buy_range(buy_range: str) -> Tuple[Optional[float], Optional[float]]:
    try:
        left, right = [x.strip() for x in str(buy_range).split("-")]
        return float(left), float(right)
    except Exception:
        return None, None


def build_candidate_pool(results: List[Dict]) -> List[Dict]:
    pool = []
    for r in results:
        buy_low, buy_high = parse_buy_range(r["短线买点区间"])
        in_buy_zone = False
        if buy_low is not None and buy_high is not None:
            in_buy_zone = buy_low * 0.995 <= r["现价"] <= buy_high * 1.015

        if r["可买入"]:
            candidate_type = "可买"
        elif r["短线评分"] >= 25 and not r["是否否决"] and in_buy_zone:
            candidate_type = "可观察"
        else:
            continue

        candidate = dict(r)
        candidate["候选类型"] = candidate_type
        pool.append(candidate)

    pool.sort(
        key=lambda x: (
            1 if x["候选类型"] == "可买" else 0,
            x.get("进场时机分", 0),
            x.get("综合事件分", 0),
            x["综合得分"],
            x["短线评分"],
            x["风险收益比"],
        ),
        reverse=True,
    )
    return pool


def get_market_symbols(prelimit: int = MARKET_SCAN_DEFAULT_PRELIMIT) -> List[str]:
    candidate_limit = max(prelimit * 8, 3000)
    df = fetch_spot_dataframe()
    if df is None or df.empty or "代码" not in df.columns:
        code_df = fetch_a_share_code_list()
        if code_df is None or code_df.empty or "代码" not in code_df.columns:
            fallback_limit = max(prelimit, 300)
            console.print(
                f"[yellow]⚠️ 无法获取在线股票列表，已退化为按常见A股代码段生成 {fallback_limit} 只候选池[/yellow]"
            )
            return generate_fallback_market_symbols(fallback_limit)

        code_df = code_df.copy()
        code_df["代码"] = code_df["代码"].astype(str)
        if "名称" in code_df.columns:
            code_df = code_df[~code_df["名称"].astype(str).str.upper().str.contains("ST", na=False)]
        code_df = code_df[code_df["代码"].str.len() == 6]
        code_df = code_df[code_df["代码"].str.startswith(("0", "3", "6"))]

        for _, row in code_df.iterrows():
            code = str(row["代码"])
            name = str(row["名称"]) if "名称" in row.index else code
            STOCK_MAP.setdefault(code, name)

        console.print(
            f"[yellow]⚠️ 未拿到全市场实时快照，已退化为按代码列表扫描候选池 {candidate_limit} 只股票（无实时预筛）[/yellow]"
        )
        return code_df["代码"].astype(str).head(candidate_limit).tolist()

    tmp = df.copy()
    tmp["代码"] = tmp["代码"].astype(str)
    if "名称" in tmp.columns:
        tmp = tmp[~tmp["名称"].astype(str).str.upper().str.contains("ST", na=False)]
    tmp = tmp[tmp["代码"].str.len() == 6]
    tmp = tmp[tmp["代码"].str.startswith(("0", "3", "6"))]

    for col in ["量比", "换手率", "涨跌幅", "最新价"]:
        if col not in tmp.columns:
            tmp[col] = None
        tmp[col] = pd.to_numeric(tmp[col], errors="coerce")

    tmp = tmp[(tmp["最新价"].fillna(0) > 2) & (tmp["最新价"].fillna(0) < 120)]
    tmp = tmp[(tmp["涨跌幅"].fillna(0) > -4) & (tmp["涨跌幅"].fillna(0) < 8.5)]
    tmp = tmp[(tmp["换手率"].fillna(0) >= 0.8) | (tmp["量比"].fillna(0) >= 1.2)]

    tmp["预筛分"] = (
        tmp["量比"].fillna(0) * 2.5
        + tmp["换手率"].fillna(0) * 1.2
        + tmp["涨跌幅"].clip(lower=-2, upper=6).fillna(0) * 0.6
    )
    tmp = tmp.sort_values("预筛分", ascending=False).head(candidate_limit)

    if tmp.empty:
        code_df = fetch_a_share_code_list()
        if code_df is None or code_df.empty or "代码" not in code_df.columns:
            fallback_limit = max(prelimit, 300)
            console.print(
                f"[yellow]⚠️ 实时预筛结果为空，已退化为静态A股代码池前 {fallback_limit} 只股票[/yellow]"
            )
            return generate_fallback_market_symbols(fallback_limit)

        code_df = code_df.copy()
        code_df["代码"] = code_df["代码"].astype(str)
        if "名称" in code_df.columns:
            code_df = code_df[~code_df["名称"].astype(str).str.upper().str.contains("ST", na=False)]
        code_df = code_df[code_df["代码"].str.len() == 6]
        code_df = code_df[code_df["代码"].str.startswith(("0", "3", "6", "8"))]

        for _, row in code_df.iterrows():
            code = str(row["代码"])
            name = str(row["名称"]) if "名称" in row.index else code
            STOCK_MAP.setdefault(code, name)

        console.print(
            f"[yellow]⚠️ 实时预筛结果为空，已退化为按本地股票列表扫描候选池 {candidate_limit} 只股票[/yellow]"
        )
        return code_df["代码"].astype(str).head(candidate_limit).tolist()

    for _, row in tmp.iterrows():
        code = str(row["代码"])
        name = str(row["名称"]) if "名称" in row.index else code
        STOCK_MAP.setdefault(code, name)

    return tmp["代码"].astype(str).tolist()
