# -*- coding: utf-8 -*-
"""
data/fetch_spot.py

作用：
1. 获取 A 股实时行情
2. 提供：
   - 量比
   - 动态PE
   - PB
   - 换手率
   - 市值
   - 最新价
   - 涨跌幅
3. 内置缓存（避免每只股票重复请求）

优先级：
1. 直连 Eastmoney 接口（禁用系统代理）
2. akshare 兜底
"""

from __future__ import annotations

import contextlib
import os
from typing import Dict, Iterator, Optional

import pandas as pd
import requests
from rich.console import Console

from config import CACHE_DIR, HTTP_TIMEOUT, REQUEST_HEADERS

console = Console()

try:
    import akshare as ak

    HAS_AK = True
except Exception:
    HAS_AK = False


_spot_cache_df: Optional[pd.DataFrame] = None
_code_list_cache_df: Optional[pd.DataFrame] = None
_spot_fetch_attempted = False
_spot_warning_printed = False
_code_list_warning_printed = False

EASTMONEY_SNAPSHOT_URLS = [
    "https://82.push2.eastmoney.com/api/qt/clist/get",
    "https://77.push2.eastmoney.com/api/qt/clist/get",
    "https://72.push2.eastmoney.com/api/qt/clist/get",
    "https://push2.eastmoney.com/api/qt/clist/get",
]
TENCENT_QUOTE_URL = "https://qt.gtimg.cn/q="
CODE_LIST_CACHE_PATH = os.path.join(CACHE_DIR, "a_share_code_list.csv")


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


def _requests_session_without_proxy() -> requests.Session:
    session = requests.Session()
    session.trust_env = False
    session.headers.update(REQUEST_HEADERS)
    return session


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


def _fetch_eastmoney_snapshot() -> Optional[pd.DataFrame]:
    params = {
        "pn": "1",
        "pz": "6000",
        "po": "1",
        "np": "1",
        "ut": "bd1d9ddb04089700cf9c27f6f7426281",
        "fltt": "2",
        "invt": "2",
        "fid": "f12",
        "fs": "m:0+t:6,m:0+t:80,m:1+t:2,m:1+t:23,m:0+t:81+s:2048",
        "fields": "f2,f3,f8,f9,f10,f12,f14,f20,f21,f23",
    }

    session = _requests_session_without_proxy()
    for url in EASTMONEY_SNAPSHOT_URLS:
        try:
            resp = session.get(url, params=params, timeout=HTTP_TIMEOUT)
            resp.raise_for_status()
            payload = resp.json()
            diff = payload.get("data", {}).get("diff", [])
            if not diff:
                continue

            rows = []
            for item in diff:
                rows.append(
                    {
                        "代码": str(item.get("f12", "")).strip(),
                        "名称": item.get("f14"),
                        "最新价": _safe_float(item.get("f2")),
                        "涨跌幅": _safe_float(item.get("f3")),
                        "换手率": _safe_float(item.get("f8")),
                        "市盈率-动态": _safe_float(item.get("f9")),
                        "量比": _safe_float(item.get("f10")),
                        "总市值": _safe_float(item.get("f20")),
                        "流通市值": _safe_float(item.get("f21")),
                        "市净率": _safe_float(item.get("f23")),
                    }
                )

            df = pd.DataFrame(rows)
            if df.empty:
                continue
            df = df[df["代码"].astype(str).str.len() == 6].copy()
            if not df.empty:
                return df
        except Exception:
            continue

    return None


def _fetch_akshare_snapshot() -> Optional[pd.DataFrame]:
    if not HAS_AK:
        return None

    try:
        with _without_proxy_env():
            df = ak.stock_zh_a_spot_em()
        if df is None or df.empty:
            return None
        return df.copy()
    except Exception:
        return None


def _fetch_akshare_code_list() -> Optional[pd.DataFrame]:
    if not HAS_AK:
        return None

    func_names = [
        "stock_info_a_code_name",
        "stock_info_sh_name_code",
        "stock_info_sz_name_code",
        "stock_info_bj_name_code",
    ]
    frames = []

    for func_name in func_names:
        func = getattr(ak, func_name, None)
        if func is None:
            continue
        try:
            with _without_proxy_env():
                df = func()
            if df is None or df.empty:
                continue

            df = df.copy()
            rename_map = {}
            if "code" in df.columns:
                rename_map["code"] = "代码"
            if "证券代码" in df.columns:
                rename_map["证券代码"] = "代码"
            if "name" in df.columns:
                rename_map["name"] = "名称"
            if "证券简称" in df.columns:
                rename_map["证券简称"] = "名称"
            if rename_map:
                df = df.rename(columns=rename_map)

            if "代码" not in df.columns:
                continue
            if "名称" not in df.columns:
                df["名称"] = df["代码"]

            frames.append(df[["代码", "名称"]].copy())
        except Exception:
            continue

    if not frames:
        return None

    merged = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["代码"])
    merged["代码"] = merged["代码"].astype(str).str.extract(r"(\d{6})", expand=False)
    merged = merged.dropna(subset=["代码"])
    merged = merged[merged["代码"].astype(str).str.len() == 6].copy()
    return merged if not merged.empty else None


def _generate_full_a_share_universe() -> pd.DataFrame:
    """
    在在线列表失效时，生成一个尽量覆盖 A 股主要板块的静态代码池。
    这不是精确上市名单，但能作为本地候选宇宙缓存使用。
    """

    codes: list[str] = []
    ranges = [
        (1, 3333),
        (2000, 3999),
        (300001, 301999),
        (600000, 605999),
        (688001, 689999),
        (830000, 839999),
    ]

    for start, end in ranges:
        codes.extend([f"{num:06d}" for num in range(start, end + 1)])

    df = pd.DataFrame({"代码": codes})
    df["名称"] = df["代码"]
    df = df.drop_duplicates(subset=["代码"]).reset_index(drop=True)
    return df


def _normalize_code_list_df(df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    if df is None or df.empty:
        return None

    df = df.copy()
    rename_map = {}
    if "code" in df.columns:
        rename_map["code"] = "代码"
    if "证券代码" in df.columns:
        rename_map["证券代码"] = "代码"
    if "name" in df.columns:
        rename_map["name"] = "名称"
    if "证券简称" in df.columns:
        rename_map["证券简称"] = "名称"
    if rename_map:
        df = df.rename(columns=rename_map)

    if "代码" not in df.columns:
        return None
    if "名称" not in df.columns:
        df["名称"] = df["代码"]

    df["代码"] = df["代码"].astype(str).str.extract(r"(\d{6})", expand=False)
    df = df.dropna(subset=["代码"])
    df = df[df["代码"].astype(str).str.len() == 6].copy()
    df["名称"] = df["名称"].astype(str).str.strip()
    df = df.drop_duplicates(subset=["代码"]).reset_index(drop=True)
    return df if not df.empty else None


def _load_code_list_cache() -> Optional[pd.DataFrame]:
    if not os.path.exists(CODE_LIST_CACHE_PATH):
        return None

    try:
        df = pd.read_csv(CODE_LIST_CACHE_PATH, dtype={"代码": str})
        return _normalize_code_list_df(df)
    except Exception:
        return None


def _save_code_list_cache(df: pd.DataFrame) -> None:
    try:
        norm_df = _normalize_code_list_df(df)
        if norm_df is not None and not norm_df.empty:
            norm_df.to_csv(CODE_LIST_CACHE_PATH, index=False, encoding="utf-8-sig")
    except Exception:
        pass


def _get_tencent_symbol(symbol: str) -> str:
    if str(symbol).startswith("6"):
        return f"sh{symbol}"
    return f"sz{symbol}"


def _fetch_tencent_metrics(symbol: str) -> Dict:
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

    try:
        session = _requests_session_without_proxy()
        resp = session.get(f"{TENCENT_QUOTE_URL}{_get_tencent_symbol(symbol)}", timeout=HTTP_TIMEOUT)
        resp.raise_for_status()
        text = resp.text.strip()
        if not text or "~" not in text:
            return metrics

        payload = text.split('"')
        if len(payload) < 2:
            return metrics
        fields = payload[1].split("~")
        if len(fields) < 50:
            return metrics

        metrics["最新价"] = _safe_float(fields[3])
        metrics["涨跌幅"] = _safe_float(fields[32])
        metrics["换手率"] = _safe_float(fields[38])
        metrics["市盈率_动态"] = _safe_float(fields[39])
        metrics["总市值"] = _safe_float(fields[44])
        metrics["流通市值"] = _safe_float(fields[45])
        metrics["市净率"] = _safe_float(fields[46])
        metrics["量比"] = _safe_float(fields[49])
    except Exception:
        return metrics

    return metrics


def fetch_spot_dataframe(force_refresh: bool = False) -> Optional[pd.DataFrame]:
    """
    获取全市场实时行情（一次性）
    """

    global _spot_cache_df, _spot_fetch_attempted, _spot_warning_printed

    if not force_refresh and _spot_cache_df is not None:
        return _spot_cache_df
    if not force_refresh and _spot_fetch_attempted:
        return None

    _spot_fetch_attempted = True

    df = _fetch_eastmoney_snapshot()
    if df is None or df.empty:
        df = _fetch_akshare_snapshot()

    if df is None or df.empty:
        if not _spot_warning_printed:
            console.print("[yellow]⚠️ 实时行情接口不可用，已退化为仅基于K线分析[/yellow]")
            _spot_warning_printed = True
        return None

    _spot_cache_df = df.copy()
    return _spot_cache_df


def fetch_a_share_code_list(force_refresh: bool = False) -> Optional[pd.DataFrame]:
    """
    获取 A 股代码清单。
    优先复用实时快照中的代码列表，失败时退化到 akshare 的代码清单接口。
    """

    global _code_list_cache_df, _code_list_warning_printed

    if not force_refresh and _code_list_cache_df is not None:
        return _code_list_cache_df

    if not force_refresh:
        cached_df = _load_code_list_cache()
        if cached_df is not None and not cached_df.empty:
            _code_list_cache_df = cached_df.copy()
            return _code_list_cache_df

    code_df = _fetch_akshare_code_list()
    code_df = _normalize_code_list_df(code_df)
    if code_df is not None and not code_df.empty:
        _save_code_list_cache(code_df)
        _code_list_cache_df = code_df.copy()
        return _code_list_cache_df

    spot_df = fetch_spot_dataframe(force_refresh=force_refresh)
    if spot_df is not None and not spot_df.empty and "代码" in spot_df.columns:
        code_df = spot_df[["代码"]].copy()
        if "名称" in spot_df.columns:
            code_df["名称"] = spot_df["名称"]
        else:
            code_df["名称"] = spot_df["代码"]
        code_df = _normalize_code_list_df(code_df)
        if code_df is not None and not code_df.empty:
            _save_code_list_cache(code_df)
            _code_list_cache_df = code_df.copy()
            return _code_list_cache_df

    cached_df = _load_code_list_cache()
    if cached_df is not None and not cached_df.empty:
        if not _code_list_warning_printed:
            console.print("[yellow]⚠️ 在线股票列表不可用，已使用本地缓存股票列表[/yellow]")
            _code_list_warning_printed = True
        _code_list_cache_df = cached_df.copy()
        return _code_list_cache_df

    fallback_df = _generate_full_a_share_universe()
    if not _code_list_warning_printed:
        console.print("[yellow]⚠️ 在线股票列表不可用，已退化为本地静态A股代码池[/yellow]")
        _code_list_warning_printed = True
    _save_code_list_cache(fallback_df)
    _code_list_cache_df = fallback_df.copy()
    return _code_list_cache_df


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

    df = fetch_spot_dataframe()
    if df is None or df.empty or "代码" not in df.columns:
        tencent_metrics = _fetch_tencent_metrics(symbol)
        for key, value in tencent_metrics.items():
            if value is not None:
                metrics[key] = value
        return metrics

    try:
        row = df[df["代码"].astype(str) == str(symbol)]
        if row.empty:
            tencent_metrics = _fetch_tencent_metrics(symbol)
            for key, value in tencent_metrics.items():
                if value is not None:
                    metrics[key] = value
            return metrics

        row = row.iloc[0]

        def pick(name: str):
            return row[name] if name in row.index else None

        metrics["量比"] = _safe_float(pick("量比"))
        metrics["市盈率_动态"] = _safe_float(pick("市盈率-动态"))
        metrics["市净率"] = _safe_float(pick("市净率"))
        metrics["换手率"] = _safe_float(pick("换手率"))
        metrics["总市值"] = _safe_float(pick("总市值"))
        metrics["流通市值"] = _safe_float(pick("流通市值"))
        metrics["最新价"] = _safe_float(pick("最新价"))
        metrics["涨跌幅"] = _safe_float(pick("涨跌幅"))
        if any(value is None for value in metrics.values()):
            tencent_metrics = _fetch_tencent_metrics(symbol)
            for key, value in tencent_metrics.items():
                if metrics.get(key) is None and value is not None:
                    metrics[key] = value
        return metrics
    except Exception:
        tencent_metrics = _fetch_tencent_metrics(symbol)
        for key, value in tencent_metrics.items():
            if value is not None:
                metrics[key] = value
        return metrics


def refresh_spot_cache() -> Optional[pd.DataFrame]:
    """
    强制刷新缓存
    """

    global _spot_fetch_attempted
    _spot_fetch_attempted = False
    return fetch_spot_dataframe(force_refresh=True)


if __name__ == "__main__":
    test_symbol = "600309"
    metrics = get_spot_metrics(test_symbol)
    print(test_symbol, metrics)
