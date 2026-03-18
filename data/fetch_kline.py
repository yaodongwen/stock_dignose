# -*- coding: utf-8 -*-
"""
data/fetch_kline.py

作用：
1. 获取日线 K 线数据
2. 默认先走新浪，失败时自动切换到 Eastmoney
3. 数据清洗（类型转换、排序、去重）
4. 提供统一接口给分析模块使用
"""

from __future__ import annotations

import datetime as dt
import os
import time
from typing import Literal, Optional

import pandas as pd
import requests
from rich.console import Console

from config import (
    DEFAULT_KLINE_LENGTH,
    HTTP_TIMEOUT,
    KLINE_BACKUP_FAIL_SLEEP_SECONDS,
    KLINE_BACKUP_FAIL_THRESHOLD,
    KLINE_CACHE_DIR,
    KLINE_CACHE_EXPIRE_HOURS,
    KLINE_EMPTY_SLEEP_SECONDS,
    KLINE_EMPTY_THRESHOLD,
    KLINE_LIMIT_456_SLEEP_SECONDS,
    KLINE_LIMIT_456_THRESHOLD,
    MIN_KLINE_REQUIRED,
    REQUEST_HEADERS,
)
from utils.helpers import get_sina_symbol

console = Console()

_sina_blocked_warning_printed = False
_eastmoney_failed_warning_printed = False
_kline_failure_counters = {
    "http_456": 0,
    "empty": 0,
    "backup_fail": 0,
}

KlineFetchStatus = Literal["success", "http_456", "empty", "backup_fail"]


def _requests_session_without_proxy() -> requests.Session:
    session = requests.Session()
    session.trust_env = False
    session.headers.update(REQUEST_HEADERS)
    return session


def fetch_kline_sina(
    symbol: str,
    datalen: int = DEFAULT_KLINE_LENGTH,
) -> tuple[Optional[pd.DataFrame], KlineFetchStatus]:
    """
    从新浪获取 K 线数据（近似日线）
    """

    global _sina_blocked_warning_printed

    code = get_sina_symbol(symbol)
    url = (
        "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/"
        f"CN_MarketData.getKLineData?symbol={code}&scale=240&ma=no&datalen={datalen}"
    )

    try:
        session = _requests_session_without_proxy()
        resp = session.get(url, timeout=HTTP_TIMEOUT)
        resp.raise_for_status()

        text = resp.text.strip()
        if not text:
            return None, "empty"

        data = resp.json()
        if not isinstance(data, list) or len(data) < MIN_KLINE_REQUIRED:
            return None, "empty"

        cleaned = _clean_kline_df(pd.DataFrame(data))
        if cleaned is None:
            return None, "empty"
        return cleaned, "success"
    except requests.HTTPError as e:
        if getattr(e.response, "status_code", None) == 456 and not _sina_blocked_warning_printed:
            console.print("[yellow]⚠️ 新浪K线接口已限流，后续将自动切换备用数据源[/yellow]")
            _sina_blocked_warning_printed = True
        if getattr(e.response, "status_code", None) == 456:
            return None, "http_456"
        return None, "empty"
    except Exception:
        return None, "empty"


def fetch_kline_eastmoney(
    symbol: str,
    datalen: int = DEFAULT_KLINE_LENGTH,
) -> tuple[Optional[pd.DataFrame], KlineFetchStatus]:
    """
    从 Eastmoney 获取日线 K 线数据
    """

    global _eastmoney_failed_warning_printed

    secid = _to_eastmoney_secid(symbol)
    end_date = dt.datetime.now().strftime("%Y%m%d")
    start_date = (dt.datetime.now() - dt.timedelta(days=max(datalen * 2, 900))).strftime("%Y%m%d")

    url = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
    params = {
        "fields1": "f1,f2,f3,f4,f5,f6",
        "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
        "beg": start_date,
        "end": end_date,
        "rtntype": "6",
        "secid": secid,
        "klt": "101",
        "fqt": "1",
        "lmt": str(max(datalen, 300)),
    }

    try:
        session = _requests_session_without_proxy()
        resp = session.get(url, params=params, timeout=HTTP_TIMEOUT)
        resp.raise_for_status()
        payload = resp.json()
        klines = payload.get("data", {}).get("klines", [])
        if not klines or len(klines) < MIN_KLINE_REQUIRED:
            return None, "backup_fail"

        rows = []
        for item in klines:
            parts = str(item).split(",")
            if len(parts) < 6:
                continue
            rows.append(
                {
                    "date": parts[0],
                    "open": parts[1],
                    "close": parts[2],
                    "high": parts[3],
                    "low": parts[4],
                    "volume": parts[5],
                    "amount": parts[6] if len(parts) > 6 else 0,
                }
            )

        if len(rows) < MIN_KLINE_REQUIRED:
            return None, "backup_fail"

        cleaned = _clean_kline_df(pd.DataFrame(rows))
        if cleaned is None:
            return None, "backup_fail"
        return cleaned, "success"
    except Exception:
        if not _eastmoney_failed_warning_printed:
            console.print("[yellow]⚠️ Eastmoney K线备用接口暂不可用，部分股票可能被跳过[/yellow]")
            _eastmoney_failed_warning_printed = True
        return None, "backup_fail"


def _to_eastmoney_secid(symbol: str) -> str:
    if str(symbol).startswith("6"):
        return f"1.{symbol}"
    return f"0.{symbol}"


def _get_cache_path(symbol: str) -> str:
    return os.path.join(KLINE_CACHE_DIR, f"{symbol}.csv")


def _load_cached_kline(
    symbol: str,
    datalen: int = DEFAULT_KLINE_LENGTH,
    allow_stale: bool = False,
) -> Optional[pd.DataFrame]:
    path = _get_cache_path(symbol)
    if not os.path.exists(path):
        return None

    try:
        age_seconds = dt.datetime.now().timestamp() - os.path.getmtime(path)
        max_age_seconds = KLINE_CACHE_EXPIRE_HOURS * 3600
        if not allow_stale and age_seconds > max_age_seconds:
            return None

        df = pd.read_csv(path)
        df = _clean_kline_df(df)
        if df is None:
            return None
        return df.tail(max(datalen, MIN_KLINE_REQUIRED))
    except Exception:
        return None


def _save_cached_kline(symbol: str, df: pd.DataFrame) -> None:
    if df is None or df.empty:
        return

    try:
        save_df = df.reset_index().copy()
        save_df.to_csv(_get_cache_path(symbol), index=False, encoding="utf-8-sig")
    except Exception:
        pass


def _merge_kline_frames(base_df: Optional[pd.DataFrame], fresh_df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    if base_df is None or base_df.empty:
        return fresh_df
    if fresh_df is None or fresh_df.empty:
        return base_df

    merged = pd.concat([base_df, fresh_df]).sort_index()
    merged = merged[~merged.index.duplicated(keep="last")]
    merged = merged.reset_index().rename(columns={"index": "date"})
    return _clean_kline_df(merged)


def _fetch_latest_kline(symbol: str, datalen: int = 30) -> tuple[Optional[pd.DataFrame], KlineFetchStatus]:
    df, status = fetch_kline_sina(symbol, datalen=max(datalen, 10))
    if df is not None:
        return df, "success"
    return fetch_kline_eastmoney(symbol, datalen=max(datalen, 30))


def _register_kline_result(status: KlineFetchStatus) -> None:
    if status == "success":
        for key in _kline_failure_counters:
            _kline_failure_counters[key] = 0
        return

    if status == "http_456":
        _kline_failure_counters["http_456"] += 1
        _kline_failure_counters["empty"] = 0
        if (
            KLINE_LIMIT_456_THRESHOLD > 0
            and KLINE_LIMIT_456_SLEEP_SECONDS > 0
            and _kline_failure_counters["http_456"] % KLINE_LIMIT_456_THRESHOLD == 0
        ):
            console.print(
                f"[yellow]⚠️ 检测到新浪456限流连续 {_kline_failure_counters['http_456']} 次，暂停 {KLINE_LIMIT_456_SLEEP_SECONDS} 秒后继续...[/yellow]"
            )
            time.sleep(KLINE_LIMIT_456_SLEEP_SECONDS)
        return

    if status == "empty":
        _kline_failure_counters["empty"] += 1
        if (
            KLINE_EMPTY_THRESHOLD > 0
            and KLINE_EMPTY_SLEEP_SECONDS > 0
            and _kline_failure_counters["empty"] % KLINE_EMPTY_THRESHOLD == 0
        ):
            console.print(
                f"[yellow]⚠️ K线连续返回空数据/不足 {_kline_failure_counters['empty']} 次，暂停 {KLINE_EMPTY_SLEEP_SECONDS} 秒后继续...[/yellow]"
            )
            time.sleep(KLINE_EMPTY_SLEEP_SECONDS)
        return

    if status == "backup_fail":
        _kline_failure_counters["backup_fail"] += 1
        if (
            KLINE_BACKUP_FAIL_THRESHOLD > 0
            and KLINE_BACKUP_FAIL_SLEEP_SECONDS > 0
            and _kline_failure_counters["backup_fail"] % KLINE_BACKUP_FAIL_THRESHOLD == 0
        ):
            console.print(
                f"[yellow]⚠️ 备用K线源连续失败 {_kline_failure_counters['backup_fail']} 次，暂停 {KLINE_BACKUP_FAIL_SLEEP_SECONDS} 秒后继续...[/yellow]"
            )
            time.sleep(KLINE_BACKUP_FAIL_SLEEP_SECONDS)
        return


def _merge_status(primary: KlineFetchStatus, backup: KlineFetchStatus) -> KlineFetchStatus:
    if primary == "http_456":
        return "http_456"
    if backup == "backup_fail":
        return "backup_fail"
    if primary == "empty":
        return "empty"
    return backup


def _print_final_failure(symbol: str, status: KlineFetchStatus) -> None:
    if status == "http_456":
        console.print(
            f"[red]❌ {symbol} 无法获取K线数据（新浪疑似限流，备用源也失败）[/red]"
        )
    elif status == "backup_fail":
        console.print(f"[red]❌ {symbol} 无法获取K线数据（备用源不可用）[/red]")
    else:
        console.print(f"[red]❌ {symbol} 无法获取K线数据[/red]")


def _clean_kline_df(df: pd.DataFrame) -> Optional[pd.DataFrame]:
    if df is None or df.empty:
        return None

    if "day" in df.columns:
        df = df.rename(columns={"day": "date"})

    if "date" not in df.columns:
        return None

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
    df = df.set_index("date").sort_index()
    df = df[~df.index.duplicated(keep="last")]

    if len(df) < MIN_KLINE_REQUIRED:
        return None

    return df.tail(max(DEFAULT_KLINE_LENGTH, len(df)))


def get_kline(
    symbol: str,
    datalen: int = DEFAULT_KLINE_LENGTH,
    force_refresh: bool = False,
) -> Optional[pd.DataFrame]:
    """
    统一入口：
    1. 默认优先读取历史缓存
    2. 在有缓存时仅增量刷新最近一小段K线，尽量覆盖今天
    3. `force_refresh=True` 时全量重拉
    4. 失败时回退到旧缓存
    """
    stale_df = _load_cached_kline(symbol, datalen=datalen, allow_stale=True)

    if not force_refresh and stale_df is not None:
        latest_df, latest_status = _fetch_latest_kline(symbol, datalen=min(60, datalen))
        if latest_df is not None:
            merged_df = _merge_kline_frames(stale_df, latest_df)
            if merged_df is not None:
                _save_cached_kline(symbol, merged_df)
                _register_kline_result("success")
                return merged_df.tail(max(datalen, MIN_KLINE_REQUIRED))

        fresh_cache_df = _load_cached_kline(symbol, datalen=datalen, allow_stale=False)
        if fresh_cache_df is not None:
            _register_kline_result("success")
            return fresh_cache_df

        _register_kline_result(latest_status)
        return stale_df.tail(max(datalen, MIN_KLINE_REQUIRED))

    df, primary_status = fetch_kline_sina(symbol, datalen=datalen)
    if df is not None:
        _save_cached_kline(symbol, df)
        _register_kline_result("success")
        return df

    df, backup_status = fetch_kline_eastmoney(symbol, datalen=datalen)
    if df is not None:
        _save_cached_kline(symbol, df)
        _register_kline_result("success")
        return df

    if stale_df is not None:
        _register_kline_result("success")
        return stale_df.tail(max(datalen, MIN_KLINE_REQUIRED))

    final_status = _merge_status(primary_status, backup_status)
    _register_kline_result(final_status)
    _print_final_failure(symbol, final_status)
    return None


if __name__ == "__main__":
    test_symbol = "600309"
    df = get_kline(test_symbol)
    if df is not None:
        print(df.tail())
        print(f"\n数据条数: {len(df)}")
    else:
        print("获取失败")
