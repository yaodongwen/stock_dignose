# -*- coding: utf-8 -*-
"""
data/fetch_kline.py

作用：
1. 获取日线 K 线数据
2. 默认先走新浪，失败时自动切换到 Eastmoney / AKShare / BaoStock
3. 数据清洗（类型转换、排序、去重）
4. 提供统一接口给分析模块使用
"""

from __future__ import annotations

import contextlib
import datetime as dt
import os
import time
from typing import Literal, Optional

import pandas as pd
import requests
from rich.console import Console

from config import (
    ALLOW_STALE_KLINE_FALLBACK,
    DEFAULT_KLINE_LENGTH,
    HTTP_TIMEOUT,
    KLINE_BACKUP_FAIL_SLEEP_SECONDS,
    KLINE_BACKUP_FAIL_THRESHOLD,
    KLINE_CACHE_DIR,
    KLINE_CACHE_EXPIRE_HOURS,
    KLINE_EMPTY_SLEEP_SECONDS,
    KLINE_EMPTY_THRESHOLD,
    KLINE_FETCH_RETRY_SLEEP_SECONDS,
    KLINE_FETCH_RETRY_TIMES,
    KLINE_LIMIT_456_SLEEP_SECONDS,
    KLINE_LIMIT_456_THRESHOLD,
    MIN_KLINE_REQUIRED,
    REQUEST_HEADERS,
)
from utils.helpers import get_sina_symbol

console = Console()

try:
    import akshare as ak

    HAS_AK = True
except Exception:
    HAS_AK = False

try:
    import baostock as bs

    HAS_BAOSTOCK = True
except Exception:
    HAS_BAOSTOCK = False

try:
    from Ashare import get_price as ashare_get_price  # type: ignore

    HAS_ASHARE = True
except Exception:
    try:
        from ashare import get_price as ashare_get_price  # type: ignore

        HAS_ASHARE = True
    except Exception:
        ashare_get_price = None
        HAS_ASHARE = False

_sina_blocked_warning_printed = False
_eastmoney_failed_warning_printed = False
_akshare_failed_warning_printed = False
_baostock_failed_warning_printed = False
_ashare_failed_warning_printed = False
_last_kline_fetch_modes: dict[str, str] = {}
_baostock_logged_in = False
_kline_failure_counters = {
    "http_456": 0,
    "empty": 0,
    "backup_fail": 0,
}

KlineFetchStatus = Literal["success", "http_456", "empty", "backup_fail"]

# 当前分析链路在 add_technicals().dropna() 后大约会损耗 150-160 根左右，
# 因此原始 K 线至少要有 460 根，才更有机会满足 300 根有效技术指标样本。
MIN_RAW_KLINE_FOR_ANALYSIS = 460


def _requests_session_without_proxy() -> requests.Session:
    session = requests.Session()
    session.trust_env = False
    session.headers.update(REQUEST_HEADERS)
    return session


def _set_last_fetch_mode(symbol: str, mode: str) -> None:
    _last_kline_fetch_modes[str(symbol)] = mode


def get_last_kline_fetch_mode(symbol: str) -> str:
    return _last_kline_fetch_modes.get(str(symbol), "未知")


def _to_baostock_symbol(symbol: str) -> str:
    symbol = str(symbol)
    if symbol.startswith(("6", "9")):
        return f"sh.{symbol}"
    if symbol.startswith(("8", "4")):
        return f"bj.{symbol}"
    return f"sz.{symbol}"


def _to_ashare_symbol(symbol: str) -> str:
    symbol = str(symbol)
    if symbol.startswith("6"):
        return f"sh{symbol}"
    return f"sz{symbol}"


def _ensure_baostock_login() -> bool:
    global _baostock_logged_in

    if not HAS_BAOSTOCK:
        return False

    if _baostock_logged_in:
        return True

    try:
        lg = bs.login()
        if str(getattr(lg, "error_code", "")) == "0":
            _baostock_logged_in = True
            return True
    except Exception:
        pass

    _baostock_logged_in = False
    return False


@contextlib.contextmanager
def _without_proxy_env():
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


def fetch_kline_akshare(
    symbol: str,
    datalen: int = DEFAULT_KLINE_LENGTH,
) -> tuple[Optional[pd.DataFrame], KlineFetchStatus]:
    """
    使用 AKShare 历史日线作为第三层备用源
    """

    global _akshare_failed_warning_printed

    if not HAS_AK:
        return None, "backup_fail"

    start_date = (dt.datetime.now() - dt.timedelta(days=max(datalen * 3, 1200))).strftime("%Y%m%d")
    end_date = dt.datetime.now().strftime("%Y%m%d")
    start_dt = pd.to_datetime(start_date, format="%Y%m%d", errors="coerce")

    try:
        func_hist = getattr(ak, "stock_zh_a_hist", None)
        if func_hist is not None:
            with _without_proxy_env():
                df = func_hist(
                    symbol=str(symbol),
                    period="daily",
                    start_date=start_date,
                    end_date=end_date,
                    adjust="qfq",
                )

            if df is not None and not df.empty:
                df = df.rename(
                    columns={
                        "日期": "date",
                        "开盘": "open",
                        "收盘": "close",
                        "最高": "high",
                        "最低": "low",
                        "成交量": "volume",
                        "成交额": "amount",
                    }
                )
                cleaned = _clean_kline_df(df)
                if cleaned is not None:
                    return cleaned.tail(max(datalen, MIN_KLINE_REQUIRED)), "success"

        func_daily = getattr(ak, "stock_zh_a_daily", None)
        if func_daily is not None:
            with _without_proxy_env():
                df = func_daily(symbol=get_sina_symbol(symbol), adjust="qfq")

            if df is not None and not df.empty:
                if "date" in df.columns:
                    df["date"] = pd.to_datetime(df["date"], errors="coerce")
                    df = df[df["date"] >= start_dt].copy()
                cleaned = _clean_kline_df(df)
                if cleaned is not None:
                    return cleaned.tail(max(datalen, MIN_KLINE_REQUIRED)), "success"

        return None, "backup_fail"
    except Exception:
        if not _akshare_failed_warning_printed:
            console.print("[yellow]⚠️ AKShare K线备用接口暂不可用，部分股票可能被跳过[/yellow]")
            _akshare_failed_warning_printed = True
        return None, "backup_fail"


def fetch_kline_baostock(
    symbol: str,
    datalen: int = DEFAULT_KLINE_LENGTH,
) -> tuple[Optional[pd.DataFrame], KlineFetchStatus]:
    """
    使用 BaoStock 历史日线作为第四层备用源
    """

    global _baostock_failed_warning_printed, _baostock_logged_in

    if not _ensure_baostock_login():
        return None, "backup_fail"

    start_date = (dt.datetime.now() - dt.timedelta(days=max(datalen * 3, 1200))).strftime("%Y-%m-%d")
    end_date = dt.datetime.now().strftime("%Y-%m-%d")

    try:
        rs = bs.query_history_k_data_plus(
            _to_baostock_symbol(symbol),
            "date,code,open,high,low,close,volume,amount,adjustflag",
            start_date=start_date,
            end_date=end_date,
            frequency="d",
            adjustflag="2",
        )
        if str(getattr(rs, "error_code", "")) != "0":
            _baostock_logged_in = False
            return None, "backup_fail"

        data_list = []
        while rs.next():
            data_list.append(rs.get_row_data())

        if not data_list:
            return None, "backup_fail"

        df = pd.DataFrame(data_list, columns=rs.fields)
        cleaned = _clean_kline_df(df)
        if cleaned is None:
            return None, "backup_fail"
        return cleaned.tail(max(datalen, MIN_KLINE_REQUIRED)), "success"
    except Exception:
        _baostock_logged_in = False
        if not _baostock_failed_warning_printed:
            console.print("[yellow]⚠️ BaoStock K线备用接口暂不可用，部分股票可能被跳过[/yellow]")
            _baostock_failed_warning_printed = True
        return None, "backup_fail"


def fetch_kline_ashare(
    symbol: str,
    datalen: int = DEFAULT_KLINE_LENGTH,
) -> tuple[Optional[pd.DataFrame], KlineFetchStatus]:
    """
    使用 AShare 历史日线作为第五层备用源
    """

    global _ashare_failed_warning_printed

    if not HAS_ASHARE or ashare_get_price is None:
        return None, "backup_fail"

    try:
        df = ashare_get_price(_to_ashare_symbol(symbol), frequency="1d", count=max(datalen, MIN_RAW_KLINE_FOR_ANALYSIS + 60))
        if df is None or df.empty:
            return None, "backup_fail"

        df = df.reset_index().rename(
            columns={
                "index": "date",
                "open": "open",
                "close": "close",
                "high": "high",
                "low": "low",
                "volume": "volume",
                "amount": "amount",
            }
        )
        cleaned = _clean_kline_df(df)
        if cleaned is None:
            return None, "backup_fail"
        return cleaned.tail(max(datalen, MIN_KLINE_REQUIRED)), "success"
    except Exception:
        if not _ashare_failed_warning_printed:
            console.print("[yellow]⚠️ AShare K线备用接口暂不可用，部分股票可能被跳过[/yellow]")
            _ashare_failed_warning_printed = True
        return None, "backup_fail"


def _to_eastmoney_secid(symbol: str) -> str:
    if str(symbol).startswith("6"):
        return f"1.{symbol}"
    return f"0.{symbol}"


def _get_cache_path(symbol: str) -> str:
    return os.path.join(KLINE_CACHE_DIR, f"{symbol}.csv")


def _get_cache_mtime(symbol: str) -> Optional[dt.datetime]:
    path = _get_cache_path(symbol)
    if not os.path.exists(path):
        return None
    try:
        return dt.datetime.fromtimestamp(os.path.getmtime(path))
    except Exception:
        return None


def _is_trading_day(now: Optional[dt.datetime] = None) -> bool:
    now = now or dt.datetime.now()
    return now.weekday() < 5


def _is_market_trading_time(now: Optional[dt.datetime] = None) -> bool:
    now = now or dt.datetime.now()
    if not _is_trading_day(now):
        return False

    current = now.time()
    morning_start = dt.time(9, 25)
    morning_end = dt.time(11, 35)
    afternoon_start = dt.time(12, 55)
    afternoon_end = dt.time(15, 10)
    return (morning_start <= current <= morning_end) or (afternoon_start <= current <= afternoon_end)


def _should_refresh_from_network(symbol: str, fresh_cache_exists: bool) -> bool:
    now = dt.datetime.now()
    if not fresh_cache_exists:
        return True

    if _is_market_trading_time(now):
        return True

    if not _is_trading_day(now):
        return False

    cache_mtime = _get_cache_mtime(symbol)
    if cache_mtime is None:
        return True

    # 收盘后如果今天已经刷新过一次，就直接使用缓存，避免重复扫市场时继续联网。
    if cache_mtime.date() == now.date():
        return False

    # 工作日收盘后但缓存仍不是今天生成，尝试补一次最新日线。
    return now.time() >= dt.time(15, 10)


def _build_refresh_mode(source: str, refresh_datalen: int) -> str:
    if _is_market_trading_time() and refresh_datalen <= 90:
        return f"盘中增量刷新({source})"
    if refresh_datalen <= 90:
        return f"联网补最新({source})"
    return f"联网补历史({source})"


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
        if len(df) < MIN_RAW_KLINE_FOR_ANALYSIS:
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


def _fetch_latest_kline(symbol: str, datalen: int = 30) -> tuple[Optional[pd.DataFrame], KlineFetchStatus, str]:
    df, status = fetch_kline_sina(symbol, datalen=max(datalen, 10))
    if df is not None:
        return df, "success", "新浪"

    df, backup_status = fetch_kline_eastmoney(symbol, datalen=max(datalen, 30))
    if df is not None:
        return df, "success", "Eastmoney"

    df, ak_status = fetch_kline_akshare(symbol, datalen=max(datalen, 60))
    if df is not None:
        return df, "success", "AKShare"

    df, bs_status = fetch_kline_baostock(symbol, datalen=max(datalen, 60))
    if df is not None:
        return df, "success", "BaoStock"

    df, ashare_status = fetch_kline_ashare(symbol, datalen=max(datalen, 60))
    if df is not None:
        return df, "success", "AShare"

    return None, _merge_status(status, _merge_status(backup_status, _merge_status(ak_status, _merge_status(bs_status, ashare_status)))), "未知"


def _fetch_latest_kline_with_retry(
    symbol: str,
    datalen: int,
) -> tuple[Optional[pd.DataFrame], KlineFetchStatus, str]:
    final_df: Optional[pd.DataFrame] = None
    final_status: KlineFetchStatus = "empty"
    final_source = "未知"
    attempts = max(1, KLINE_FETCH_RETRY_TIMES)

    for attempt in range(attempts):
        final_df, final_status, final_source = _fetch_latest_kline(symbol, datalen=datalen)
        if final_df is not None:
            return final_df, "success", final_source
        if attempt < attempts - 1 and KLINE_FETCH_RETRY_SLEEP_SECONDS > 0:
            time.sleep(KLINE_FETCH_RETRY_SLEEP_SECONDS)

    return final_df, final_status, final_source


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
    cache_only: bool = False,
) -> Optional[pd.DataFrame]:
    """
    统一入口：
    1. 默认优先读取历史缓存
    2. 在有缓存时仅增量刷新最近一小段K线，尽量覆盖今天
    3. `force_refresh=True` 时全量重拉
    4. 失败时回退到旧缓存
    """
    stale_df = _load_cached_kline(symbol, datalen=datalen, allow_stale=True)
    fresh_cache_df = _load_cached_kline(symbol, datalen=datalen, allow_stale=False)

    if cache_only and not force_refresh:
        cached_df = stale_df if stale_df is not None else fresh_cache_df
        if cached_df is not None:
            _set_last_fetch_mode(symbol, "缓存(回测)")
            _register_kline_result("success")
            return cached_df.tail(max(datalen, MIN_KLINE_REQUIRED))

    if not force_refresh and fresh_cache_df is not None and not _should_refresh_from_network(symbol, True):
        _set_last_fetch_mode(symbol, "缓存")
        _register_kline_result("success")
        return fresh_cache_df

    if not force_refresh and stale_df is not None:
        refresh_datalen = min(60, datalen)
        if len(stale_df) < MIN_RAW_KLINE_FOR_ANALYSIS:
            refresh_datalen = max(datalen, MIN_RAW_KLINE_FOR_ANALYSIS + 60)

        latest_df, latest_status, latest_source = _fetch_latest_kline_with_retry(symbol, datalen=refresh_datalen)
        if latest_df is not None:
            merged_df = _merge_kline_frames(stale_df, latest_df)
            if merged_df is not None:
                _save_cached_kline(symbol, merged_df)
                _set_last_fetch_mode(symbol, _build_refresh_mode(latest_source, refresh_datalen))
                _register_kline_result("success")
                return merged_df.tail(max(datalen, MIN_KLINE_REQUIRED))

        if fresh_cache_df is not None:
            _set_last_fetch_mode(symbol, "缓存")
            _register_kline_result("success")
            return fresh_cache_df

        if ALLOW_STALE_KLINE_FALLBACK:
            _set_last_fetch_mode(symbol, "旧缓存回退")
            _register_kline_result(latest_status)
            return stale_df.tail(max(datalen, MIN_KLINE_REQUIRED))

        _set_last_fetch_mode(symbol, "最新K线不可用")
        final_status = latest_status if latest_status != "success" else "empty"
        _register_kline_result(final_status)
        _print_final_failure(symbol, final_status)
        return None

    fetch_datalen = max(datalen, MIN_RAW_KLINE_FOR_ANALYSIS + 60)
    df, final_status, final_source = _fetch_latest_kline_with_retry(symbol, datalen=fetch_datalen)
    if df is not None:
        _save_cached_kline(symbol, df)
        if force_refresh:
            _set_last_fetch_mode(symbol, f"强制全量刷新({final_source})")
        else:
            _set_last_fetch_mode(symbol, f"联网全量刷新({final_source})")
        _register_kline_result("success")
        return df

    if stale_df is not None and ALLOW_STALE_KLINE_FALLBACK:
        _set_last_fetch_mode(symbol, "旧缓存回退")
        _register_kline_result("success")
        return stale_df.tail(max(datalen, MIN_KLINE_REQUIRED))

    _set_last_fetch_mode(symbol, "最新K线不可用")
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
