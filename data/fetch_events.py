# -*- coding: utf-8 -*-
"""
data/fetch_events.py

获取个股近期新闻事件，用于辅助解释而不是替代主模型。
默认只在展示阶段对少量候选股做增强，避免拖慢市场扫描。
"""

from __future__ import annotations

import datetime as dt
import io
import os
import signal
import time
from contextlib import redirect_stderr, redirect_stdout
from typing import Dict, List

import pandas as pd

from config import (
    CACHE_DIR,
    EVENT_FETCH_TIMEOUT_SECONDS,
    EVENT_HISTORY_LOOKBACK_DAYS,
    EVENT_NEWS_CACHE_EXPIRE_HOURS,
    EVENT_NEWS_LIMIT,
    EVENT_NOTICE_BOOTSTRAP_DAYS,
    EVENT_NOTICE_CATEGORIES,
    EVENT_NOTICE_EMPTY_BREAK_DAYS,
    EVENT_NOTICE_LOOKBACK_DAYS,
    EVENT_NOTICE_MAX_ITEMS,
    EVENT_NOTICE_REFRESH_DAYS,
    EVENT_NOTICE_TOTAL_TIMEOUT_SECONDS,
)

try:
    import akshare as ak

    HAS_AK = True
except Exception:
    HAS_AK = False


EVENT_CACHE_DIR = os.path.join(CACHE_DIR, "events")
os.makedirs(EVENT_CACHE_DIR, exist_ok=True)


def _cache_path(symbol: str) -> str:
    return os.path.join(EVENT_CACHE_DIR, f"{symbol}_news.csv")


def _notice_cache_path(symbol: str) -> str:
    return os.path.join(EVENT_CACHE_DIR, f"{symbol}_notice.csv")


def _is_cache_fresh(path: str) -> bool:
    if not os.path.exists(path):
        return False
    age_seconds = dt.datetime.now().timestamp() - os.path.getmtime(path)
    return age_seconds <= EVENT_NEWS_CACHE_EXPIRE_HOURS * 3600


def _normalize_news_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["title", "publish_time", "source", "url"])

    df = df.copy()
    rename_map = {}
    if "标题" in df.columns:
        rename_map["标题"] = "title"
    if "新闻标题" in df.columns:
        rename_map["新闻标题"] = "title"
    if "发布时间" in df.columns:
        rename_map["发布时间"] = "publish_time"
    if "时间" in df.columns:
        rename_map["时间"] = "publish_time"
    if "文章来源" in df.columns:
        rename_map["文章来源"] = "source"
    if "来源" in df.columns:
        rename_map["来源"] = "source"
    if "新闻链接" in df.columns:
        rename_map["新闻链接"] = "url"
    if "链接" in df.columns:
        rename_map["链接"] = "url"
    if rename_map:
        df = df.rename(columns=rename_map)

    for col in ["title", "publish_time", "source", "url"]:
        if col not in df.columns:
            df[col] = ""

    df = df[["title", "publish_time", "source", "url"]].copy()
    df["title"] = df["title"].astype(str).str.strip()
    df["publish_time"] = df["publish_time"].astype(str).str.strip()
    df = df[df["title"] != ""]
    df = df.drop_duplicates(subset=["title"]).reset_index(drop=True)
    return df


def _normalize_time_to_datetime(value: str):
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none"}:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%Y%m%d", "%Y/%m/%d %H:%M:%S", "%Y/%m/%d"):
        try:
            return dt.datetime.strptime(text, fmt)
        except Exception:
            continue
    try:
        return pd.to_datetime(text, errors="coerce").to_pydatetime()
    except Exception:
        return None


def _filter_recent_items(items: List[Dict], lookback_days: int) -> List[Dict]:
    if not items:
        return []

    cutoff = dt.datetime.now() - dt.timedelta(days=lookback_days)
    kept: List[Dict] = []
    undated: List[Dict] = []

    for item in items:
        publish_time = _normalize_time_to_datetime(item.get("publish_time", ""))
        if publish_time is None:
            undated.append(item)
            continue
        if publish_time >= cutoff:
            kept.append(item)

    return kept + undated


def _load_cache(symbol: str) -> List[Dict]:
    path = _cache_path(symbol)
    if not _is_cache_fresh(path):
        return []
    try:
        df = pd.read_csv(path)
        items = _normalize_news_df(df).to_dict("records")
        return _filter_recent_items(items, EVENT_HISTORY_LOOKBACK_DAYS)
    except Exception:
        return []


def _load_notice_cache(symbol: str) -> List[Dict]:
    path = _notice_cache_path(symbol)
    if not _is_cache_fresh(path):
        return []
    try:
        df = pd.read_csv(path)
        items = _normalize_notice_df(df).to_dict("records")
        return _filter_recent_items(items, EVENT_HISTORY_LOOKBACK_DAYS)
    except Exception:
        return []


def _load_notice_cache_any(symbol: str) -> List[Dict]:
    path = _notice_cache_path(symbol)
    if not os.path.exists(path):
        return []
    try:
        df = pd.read_csv(path)
        items = _normalize_notice_df(df).to_dict("records")
        return _filter_recent_items(items, EVENT_HISTORY_LOOKBACK_DAYS)
    except Exception:
        return []


def _save_cache(symbol: str, items: List[Dict]) -> None:
    try:
        df = pd.DataFrame(items)
        _normalize_news_df(df).to_csv(_cache_path(symbol), index=False, encoding="utf-8-sig")
    except Exception:
        pass


def _save_notice_cache(symbol: str, items: List[Dict]) -> None:
    try:
        df = pd.DataFrame(items)
        _normalize_notice_df(df).to_csv(_notice_cache_path(symbol), index=False, encoding="utf-8-sig")
    except Exception:
        pass


def _call_akshare_silently(func, *args, **kwargs):
    """
    某些 akshare 接口内部会打印 tqdm 进度条，批量抓取时会把终端刷花。
    这里统一吞掉 stdout/stderr，保留返回值即可。
    """

    buffer = io.StringIO()
    with redirect_stdout(buffer), redirect_stderr(buffer):
        if hasattr(signal, "SIGALRM") and EVENT_FETCH_TIMEOUT_SECONDS > 0:
            def _handle_timeout(signum, frame):
                raise TimeoutError("event fetch timeout")

            previous_handler = signal.getsignal(signal.SIGALRM)
            signal.signal(signal.SIGALRM, _handle_timeout)
            signal.alarm(EVENT_FETCH_TIMEOUT_SECONDS)
            try:
                return func(*args, **kwargs)
            finally:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, previous_handler)
        return func(*args, **kwargs)


def get_recent_stock_events(symbol: str) -> List[Dict]:
    cached = _load_cache(symbol)
    if cached:
        return cached

    if not HAS_AK:
        return []

    try:
        df = _call_akshare_silently(ak.stock_news_em, symbol=symbol)
        items = _normalize_news_df(df).to_dict("records")
        items = _filter_recent_items(items, EVENT_HISTORY_LOOKBACK_DAYS)
        if items:
            _save_cache(symbol, items)
        return items
    except Exception:
        return []


def _normalize_notice_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["title", "publish_time", "source", "url"])

    df = df.copy()
    rename_map = {}
    if "公告标题" in df.columns:
        rename_map["公告标题"] = "title"
    if "标题" in df.columns:
        rename_map["标题"] = "title"
    if "公告日期" in df.columns:
        rename_map["公告日期"] = "publish_time"
    if "日期" in df.columns:
        rename_map["日期"] = "publish_time"
    if "网址" in df.columns:
        rename_map["网址"] = "url"
    if "链接" in df.columns:
        rename_map["链接"] = "url"
    if rename_map:
        df = df.rename(columns=rename_map)

    if "title" not in df.columns:
        return pd.DataFrame(columns=["title", "publish_time", "source", "url"])

    if "代码" in df.columns:
        df["代码"] = df["代码"].astype(str).str.extract(r"(\d{6})", expand=False)

    for col in ["publish_time", "url"]:
        if col not in df.columns:
            df[col] = ""
    if "source" not in df.columns:
        df["source"] = "公告"

    df = df[["title", "publish_time", "source", "url"]].copy()
    df["title"] = df["title"].astype(str).str.strip()
    df["publish_time"] = df["publish_time"].astype(str).str.strip()
    df = df[df["title"] != ""]
    df = df.drop_duplicates(subset=["title"]).reset_index(drop=True)
    return df


def _sort_items_by_publish_time(items: List[Dict]) -> List[Dict]:
    def _sort_key(item: Dict):
        publish_time = _normalize_time_to_datetime(item.get("publish_time", ""))
        return publish_time or dt.datetime.min

    return sorted(items, key=_sort_key, reverse=True)


def _merge_notice_items(base_items: List[Dict], new_items: List[Dict]) -> List[Dict]:
    merged = pd.DataFrame([*base_items, *new_items])
    if merged.empty:
        return []
    merged = _normalize_notice_df(merged)
    items = merged.to_dict("records")
    items = _filter_recent_items(items, EVENT_HISTORY_LOOKBACK_DAYS)
    items = _sort_items_by_publish_time(items)
    return items[:EVENT_NOTICE_MAX_ITEMS]


def _fetch_notice_by_dates(symbol: str, days: int) -> List[Dict]:
    categories = list(EVENT_NOTICE_CATEGORIES or ["全部"])
    records: List[Dict] = []
    empty_streak = 0
    started_at = time.time()
    func = getattr(ak, "stock_notice_report", None)
    if func is None:
        return []

    for delta in range(days):
        if EVENT_NOTICE_TOTAL_TIMEOUT_SECONDS > 0 and (time.time() - started_at) >= EVENT_NOTICE_TOTAL_TIMEOUT_SECONDS:
            break
        target_date = (dt.datetime.now() - dt.timedelta(days=delta)).strftime("%Y%m%d")
        day_hit = False
        for category in categories:
            if EVENT_NOTICE_TOTAL_TIMEOUT_SECONDS > 0 and (time.time() - started_at) >= EVENT_NOTICE_TOTAL_TIMEOUT_SECONDS:
                break
            try:
                df = _call_akshare_silently(func, symbol=category, date=target_date)
            except TypeError:
                try:
                    df = _call_akshare_silently(func, symbol=category)
                except Exception:
                    continue
            except Exception:
                continue

            if df is None or df.empty:
                continue

            tmp = df.copy()
            if "代码" in tmp.columns:
                tmp["代码"] = tmp["代码"].astype(str).str.extract(r"(\d{6})", expand=False)
                tmp = tmp[tmp["代码"] == str(symbol)]
            elif "股票代码" in tmp.columns:
                tmp["股票代码"] = tmp["股票代码"].astype(str).str.extract(r"(\d{6})", expand=False)
                tmp = tmp[tmp["股票代码"] == str(symbol)]
            else:
                continue

            if tmp.empty:
                continue

            norm = _normalize_notice_df(tmp)
            if not norm.empty:
                records.extend(norm.to_dict("records"))
                day_hit = True
                if len(records) >= EVENT_NOTICE_MAX_ITEMS:
                    dedup = pd.DataFrame(records)
                    dedup = _normalize_notice_df(dedup)
                    items = dedup.to_dict("records")
                    items = _filter_recent_items(items, EVENT_HISTORY_LOOKBACK_DAYS)
                    return _sort_items_by_publish_time(items)[:EVENT_NOTICE_MAX_ITEMS]

        if day_hit:
            empty_streak = 0
        else:
            empty_streak += 1
            if empty_streak >= EVENT_NOTICE_EMPTY_BREAK_DAYS:
                break

    dedup = pd.DataFrame(records)
    if dedup.empty:
        return []
    dedup = _normalize_notice_df(dedup)
    items = dedup.to_dict("records")
    items = _filter_recent_items(items, EVENT_HISTORY_LOOKBACK_DAYS)
    return _sort_items_by_publish_time(items)[:EVENT_NOTICE_MAX_ITEMS]


def get_recent_stock_notices(symbol: str) -> List[Dict]:
    cached = _load_notice_cache(symbol)
    if cached:
        return cached

    if not HAS_AK:
        return []

    try:
        stale_items = _load_notice_cache_any(symbol)
        refresh_days = EVENT_NOTICE_REFRESH_DAYS if stale_items else min(EVENT_NOTICE_BOOTSTRAP_DAYS, EVENT_NOTICE_LOOKBACK_DAYS)
        fresh_items = _fetch_notice_by_dates(symbol, days=refresh_days)
        merged_items = _merge_notice_items(stale_items, fresh_items)
        if merged_items:
            _save_notice_cache(symbol, merged_items)
            return merged_items
        return stale_items
    except Exception:
        return []
