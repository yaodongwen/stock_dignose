# -*- coding: utf-8 -*-
"""
data/fetch_events.py

获取个股近期新闻事件，用于辅助解释而不是替代主模型。
默认只在展示阶段对少量候选股做增强，避免拖慢市场扫描。
"""

from __future__ import annotations

import datetime as dt
import io
import json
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


def _yesterday_date() -> dt.date:
    return (dt.datetime.now() - dt.timedelta(days=1)).date()


def _cache_path(symbol: str) -> str:
    return os.path.join(EVENT_CACHE_DIR, f"{symbol}_news.csv")


def _notice_cache_path(symbol: str) -> str:
    return os.path.join(EVENT_CACHE_DIR, f"{symbol}_notice.csv")


def _news_meta_path(symbol: str) -> str:
    return os.path.join(EVENT_CACHE_DIR, f"{symbol}_news.meta")


def _notice_meta_path(symbol: str) -> str:
    return os.path.join(EVENT_CACHE_DIR, f"{symbol}_notice.meta")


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


def _latest_publish_date(items: List[Dict]) -> dt.date | None:
    latest = None
    for item in items:
        publish_time = _normalize_time_to_datetime(item.get("publish_time", ""))
        if publish_time is None:
            continue
        publish_date = publish_time.date()
        if latest is None or publish_date > latest:
            latest = publish_date
    return latest


def _publish_date_range(items: List[Dict]) -> tuple[dt.date | None, dt.date | None]:
    earliest = None
    latest = None
    for item in items:
        publish_time = _normalize_time_to_datetime(item.get("publish_time", ""))
        if publish_time is None:
            continue
        publish_date = publish_time.date()
        if earliest is None or publish_date < earliest:
            earliest = publish_date
        if latest is None or publish_date > latest:
            latest = publish_date
    return earliest, latest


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


def _load_cache_any(symbol: str) -> List[Dict]:
    path = _cache_path(symbol)
    if not os.path.exists(path):
        return []
    try:
        df = pd.read_csv(path)
        items = _normalize_news_df(df).to_dict("records")
        return _filter_recent_items(items, EVENT_HISTORY_LOOKBACK_DAYS)
    except Exception:
        return []


def _parse_meta_date(value) -> dt.date | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return dt.datetime.strptime(text, "%Y-%m-%d").date()
    except Exception:
        return None


def _load_cache_coverage(path: str) -> tuple[dt.date | None, dt.date | None]:
    if not os.path.exists(path):
        return None, None
    try:
        text = open(path, "r", encoding="utf-8").read().strip()
        if not text:
            return None, None
        if text.startswith("{"):
            payload = json.loads(text)
            return (
                _parse_meta_date(payload.get("start_date")),
                _parse_meta_date(payload.get("end_date")),
            )
        legacy_end = _parse_meta_date(text)
        return None, legacy_end
    except Exception:
        return None, None


def _save_cache_coverage(path: str, start_date: dt.date | None, end_date: dt.date | None) -> None:
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "start_date": start_date.strftime("%Y-%m-%d") if start_date else "",
                    "end_date": end_date.strftime("%Y-%m-%d") if end_date else "",
                },
                f,
                ensure_ascii=False,
            )
    except Exception:
        pass


def _cache_coverage(symbol: str, kind: str) -> tuple[dt.date | None, dt.date | None]:
    meta_path = _news_meta_path(symbol) if kind == "news" else _notice_meta_path(symbol)
    start_date, end_date = _load_cache_coverage(meta_path)
    if start_date is not None or end_date is not None:
        return start_date, end_date

    cache_path = _cache_path(symbol) if kind == "news" else _notice_cache_path(symbol)
    if os.path.exists(cache_path):
        try:
            cache_mtime = dt.datetime.fromtimestamp(os.path.getmtime(cache_path)).date()
            today = dt.datetime.now().date()
            if cache_mtime >= today:
                items = _load_cache_any(symbol) if kind == "news" else _load_notice_cache_any(symbol)
                inferred_start, inferred_end = _publish_date_range(items)
                return inferred_start, inferred_end or _yesterday_date()
        except Exception:
            return None, None
    return None, None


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
        normalized = _normalize_news_df(df)
        normalized.to_csv(_cache_path(symbol), index=False, encoding="utf-8-sig")
        start_date, _ = _publish_date_range(normalized.to_dict("records"))
        _save_cache_coverage(_news_meta_path(symbol), start_date, _yesterday_date())
    except Exception:
        pass


def _save_notice_cache(symbol: str, items: List[Dict]) -> None:
    try:
        df = pd.DataFrame(items)
        normalized = _normalize_notice_df(df)
        normalized.to_csv(_notice_cache_path(symbol), index=False, encoding="utf-8-sig")
        start_date, _ = _publish_date_range(normalized.to_dict("records"))
        _save_cache_coverage(_notice_meta_path(symbol), start_date, _yesterday_date())
    except Exception:
        pass


def _mark_cache_covered(symbol: str, kind: str, items: List[Dict], end_date: dt.date | None = None) -> None:
    start_date, latest_item_date = _publish_date_range(items)
    if end_date is None:
        end_date = latest_item_date or _yesterday_date()
    meta_path = _news_meta_path(symbol) if kind == "news" else _notice_meta_path(symbol)
    _save_cache_coverage(meta_path, start_date, end_date)


def _merge_news_items(base_items: List[Dict], new_items: List[Dict]) -> List[Dict]:
    merged = pd.DataFrame([*base_items, *new_items])
    if merged.empty:
        return []
    merged = _normalize_news_df(merged)
    items = merged.to_dict("records")
    items = _filter_recent_items(items, EVENT_HISTORY_LOOKBACK_DAYS)
    items = _sort_items_by_publish_time(items)
    return items[: max(EVENT_NEWS_LIMIT * 4, EVENT_NEWS_LIMIT)]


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


def get_recent_stock_events(symbol: str, cache_only: bool = False) -> List[Dict]:
    cached = _load_cache(symbol)
    if cached:
        return cached
    if cache_only:
        return _load_cache_any(symbol)

    if not HAS_AK:
        return []

    try:
        df = _call_akshare_silently(ak.stock_news_em, symbol=symbol)
        items = _normalize_news_df(df).to_dict("records")
        items = _filter_recent_items(items, EVENT_HISTORY_LOOKBACK_DAYS)
        if items:
            _save_cache(symbol, items)
        else:
            _mark_cache_covered(symbol, "news", [], _yesterday_date())
        return items
    except Exception:
        return []


def get_recent_stock_events_incremental(symbol: str) -> List[Dict]:
    stale_items = _load_cache_any(symbol)
    _, covered_end = _cache_coverage(symbol, "news")
    if covered_end is not None and covered_end >= _yesterday_date():
        return stale_items

    if not HAS_AK:
        return stale_items

    try:
        df = _call_akshare_silently(ak.stock_news_em, symbol=symbol)
        fresh_items = _normalize_news_df(df).to_dict("records")
        merged_items = _merge_news_items(stale_items, fresh_items)
        if merged_items:
            _save_cache(symbol, merged_items)
            return merged_items
        _mark_cache_covered(symbol, "news", stale_items, _yesterday_date())
        return stale_items
    except Exception:
        return stale_items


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


def _fetch_notice_by_dates(symbol: str, days: int, start_offset: int = 0) -> List[Dict]:
    categories = list(EVENT_NOTICE_CATEGORIES or ["全部"])
    records: List[Dict] = []
    empty_streak = 0
    started_at = time.time()
    func = getattr(ak, "stock_notice_report", None)
    if func is None:
        return []

    for delta in range(start_offset, start_offset + days):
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


def get_recent_stock_notices(symbol: str, cache_only: bool = False) -> List[Dict]:
    cached = _load_notice_cache(symbol)
    if cached:
        return cached
    if cache_only:
        return _load_notice_cache_any(symbol)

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
        _mark_cache_covered(symbol, "notice", stale_items, _yesterday_date())
        return stale_items
    except Exception:
        return []


def get_recent_stock_notices_incremental(symbol: str) -> List[Dict]:
    stale_items = _load_notice_cache_any(symbol)
    yesterday = _yesterday_date()
    _, covered_end = _cache_coverage(symbol, "notice")
    if covered_end is not None and covered_end >= yesterday:
        return stale_items

    if not HAS_AK:
        return stale_items

    try:
        latest_cached = _latest_publish_date(stale_items)
        if latest_cached is None:
            refresh_days = min(EVENT_NOTICE_BOOTSTRAP_DAYS, EVENT_NOTICE_LOOKBACK_DAYS)
            fresh_items = _fetch_notice_by_dates(symbol, days=refresh_days, start_offset=1)
        else:
            missing_days = max((yesterday - latest_cached).days, 0)
            if missing_days <= 0:
                _mark_cache_covered(symbol, "notice", stale_items, yesterday)
                return stale_items
            fresh_items = _fetch_notice_by_dates(symbol, days=missing_days, start_offset=1)
        merged_items = _merge_notice_items(stale_items, fresh_items)
        if merged_items:
            _save_notice_cache(symbol, merged_items)
            return merged_items
        _mark_cache_covered(symbol, "notice", stale_items, yesterday)
        return stale_items
    except Exception:
        return stale_items
