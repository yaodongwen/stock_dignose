# -*- coding: utf-8 -*-
"""
analyzers/event_signals.py

将异动和新闻事件转成更易读的辅助信息。
"""

from __future__ import annotations

import datetime as dt
from typing import Dict, List, Optional, Tuple

from config import (
    EVENT_BIAS_WEIGHT_NEWS,
    EVENT_BIAS_WEIGHT_NOTICE,
    EVENT_RECENCY_HALF_LIFE_DAYS,
    EVENT_SCORE_LOOKBACK_DAYS,
    EVENT_TODAY_REPORT_EXTRA_WEIGHT,
)


POSITIVE_EVENT_KEYWORDS = [
    "回购",
    "增持",
    "中标",
    "订单",
    "大单",
    "签约",
    "业绩预增",
    "业绩增长",
    "扭亏",
    "分红",
    "红利",
    "战略合作",
]

NEGATIVE_EVENT_KEYWORDS = [
    "减持",
    "高管减持",
    "董事减持",
    "监事减持",
    "核心人员减持",
    "问询",
    "处罚",
    "立案",
    "诉讼",
    "违规",
    "亏损",
    "下滑",
    "终止",
    "失败",
    "质押",
    "冻结",
    "风险提示",
]

POSITIVE_NOTICE_KEYWORDS = [
    "回购",
    "增持",
    "中标",
    "订单",
    "分红",
    "业绩预增",
    "业绩快报",
    "年度报告",
    "半年度报告",
    "一季度报告",
    "三季度报告",
    "重大合同",
    "战略合作",
]

NEGATIVE_NOTICE_KEYWORDS = [
    "减持",
    "高管减持",
    "董事减持",
    "监事减持",
    "核心人员减持",
    "问询函",
    "监管函",
    "处罚",
    "立案",
    "终止",
    "风险提示",
    "亏损",
    "下修",
    "质押",
    "冻结",
    "诉讼",
]

NOTICE_TYPE_WEIGHTS = {
    "年报": 1.8,
    "中报": 1.4,
    "一季报": 1.1,
    "三季报": 1.1,
    "业绩预告": 1.8,
    "业绩快报": 1.6,
    "回购": 2.0,
    "增持": 1.6,
    "减持": -2.2,
    "高管减持": -3.0,
    "问询函": -1.0,
    "监管处罚": -1.3,
    "立案诉讼": -1.2,
    "风险提示": -1.0,
    "重大合同": 2.0,
    "中标订单": 2.2,
    "分红": 0.8,
    "股权质押": -0.8,
    "其他": 0.0,
}

REPORT_TYPES = {"年报", "中报", "一季报", "三季报", "业绩预告", "业绩快报"}


def build_abnormal_tags(result: Dict) -> List[str]:
    tags: List[str] = []

    volume_ratio = result.get("量比")
    turnover = result.get("换手率")
    short_score = result.get("短线评分", 0)
    rr = result.get("风险收益比", 0)
    short_signal = str(result.get("短线信号", ""))
    warning = str(result.get("预警信号", ""))

    if volume_ratio is not None and volume_ratio >= 2:
        tags.append("明显放量")
    if turnover is not None and turnover >= 5:
        tags.append("换手活跃")
    if short_score >= 55:
        tags.append("短线强势")
    elif short_score >= 35:
        tags.append("短线偏强")
    if rr is not None and rr >= 2:
        tags.append("盈亏比优秀")
    if "放量上涨" in warning or "放量长阳" in warning:
        tags.append("量价共振")
    if "短线偏强" in short_signal:
        tags.append("趋势强化")

    return tags[:5]


def summarize_event_news(news_items: List[Dict]) -> Tuple[List[str], str, int]:
    if not news_items:
        return [], "暂无可用事件新闻", 0

    tags: List[str] = []
    summary_titles: List[str] = []
    bias_score = 0

    for item in news_items[:5]:
        title = str(item.get("title", "")).strip()
        if not title:
            continue
        summary_titles.append(title)

        for kw in POSITIVE_EVENT_KEYWORDS:
            if kw in title:
                tags.append(f"利多:{kw}")
                bias_score += 1
                break

        for kw in NEGATIVE_EVENT_KEYWORDS:
            if kw in title:
                tags.append(f"风险:{kw}")
                bias_score -= 1
                break

    summary = "；".join(summary_titles[:3]) if summary_titles else "暂无可用事件新闻"
    tags = list(dict.fromkeys(tags))[:6]
    return tags, summary, bias_score


def summarize_notice_events(notice_items: List[Dict]) -> Tuple[List[str], str, int]:
    if not notice_items:
        return [], "暂无可用公告事件", 0

    tags: List[str] = []
    summary_titles: List[str] = []
    bias_score = 0

    for item in notice_items[:5]:
        title = str(item.get("title", "")).strip()
        if not title:
            continue
        summary_titles.append(title)

        for kw in POSITIVE_NOTICE_KEYWORDS:
            if kw in title:
                tags.append(f"公告利多:{kw}")
                bias_score += 1
                break

        for kw in NEGATIVE_NOTICE_KEYWORDS:
            if kw in title:
                tags.append(f"公告风险:{kw}")
                bias_score -= 1
                break

    summary = "；".join(summary_titles[:3]) if summary_titles else "暂无可用公告事件"
    tags = list(dict.fromkeys(tags))[:6]
    return tags, summary, bias_score


def classify_notice_type(title: str) -> str:
    text = str(title).strip()
    if not text:
        return "其他"

    if "年度报告" in text or "年报" in text:
        return "年报"
    if "半年度报告" in text or "半年报" in text or "中报" in text:
        return "中报"
    if "一季度报告" in text or "一季报" in text:
        return "一季报"
    if "三季度报告" in text or "三季报" in text:
        return "三季报"
    if "业绩预告" in text or "预增" in text or "预减" in text or "扭亏" in text:
        return "业绩预告"
    if "业绩快报" in text:
        return "业绩快报"
    if "回购" in text:
        return "回购"
    if "增持" in text:
        return "增持"
    if any(k in text for k in ["高管减持", "董事减持", "监事减持", "核心人员减持"]):
        return "高管减持"
    if "减持" in text:
        return "减持"
    if "问询函" in text or "问询" in text:
        return "问询函"
    if "处罚" in text or "监管函" in text:
        return "监管处罚"
    if "立案" in text or "诉讼" in text:
        return "立案诉讼"
    if "风险提示" in text:
        return "风险提示"
    if "中标" in text or "订单" in text:
        return "中标订单"
    if "重大合同" in text:
        return "重大合同"
    if "分红" in text or "派息" in text:
        return "分红"
    if "质押" in text or "冻结" in text:
        return "股权质押"
    return "其他"


def _is_today_notice(item: Dict) -> bool:
    text = str(item.get("publish_time", "")).strip()
    if not text:
        return False
    today = dt.datetime.now().date()
    for fmt in ("%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%Y%m%d", "%Y/%m/%d", "%Y/%m/%d %H:%M:%S"):
        try:
            return dt.datetime.strptime(text, fmt).date() == today
        except Exception:
            continue
    try:
        return dt.datetime.fromisoformat(text).date() == today
    except Exception:
        return False


def _extract_report_signal(title: str) -> str:
    text = str(title).strip()
    if any(k in text for k in ["预增", "增长", "扭亏", "超预期"]):
        return "偏利多"
    if any(k in text for k in ["预减", "下滑", "亏损", "由盈转亏", "不及预期"]):
        return "偏利空"
    return "中性待解读"


def summarize_notice_events_weighted(
    notice_items: List[Dict],
) -> Tuple[List[str], str, float, List[str], List[str]]:
    if not notice_items:
        return [], "暂无可用公告事件", 0.0, [], []

    tags: List[str] = []
    summary_titles: List[str] = []
    notice_types: List[str] = []
    weighted_score = 0.0
    today_report_bonus = 0.0
    today_report_titles: List[str] = []

    for item in notice_items[:5]:
        title = str(item.get("title", "")).strip()
        if not title:
            continue
        summary_titles.append(title)

        notice_type = classify_notice_type(title)
        notice_types.append(notice_type)
        type_weight = NOTICE_TYPE_WEIGHTS.get(notice_type, 0.0)
        is_today_report = notice_type in REPORT_TYPES and _is_today_notice(item)
        report_signal = _extract_report_signal(title) if is_today_report else ""
        if is_today_report:
            today_report_titles.append(title)

        matched = False
        for kw in POSITIVE_NOTICE_KEYWORDS:
            if kw in title:
                tags.append(f"公告利多:{notice_type}")
                weighted_score += abs(type_weight) if type_weight != 0 else 0.6
                if is_today_report:
                    tags.append(f"今日财报:{report_signal}")
                    if report_signal == "偏利多":
                        today_report_bonus += EVENT_TODAY_REPORT_EXTRA_WEIGHT
                    elif report_signal == "偏利空":
                        today_report_bonus -= EVENT_TODAY_REPORT_EXTRA_WEIGHT
                matched = True
                break

        if matched:
            continue

        for kw in NEGATIVE_NOTICE_KEYWORDS:
            if kw in title:
                tags.append(f"公告风险:{notice_type}")
                weighted_score -= abs(type_weight) if type_weight != 0 else 0.8
                if is_today_report:
                    tags.append(f"今日财报:{report_signal}")
                    if report_signal == "偏利多":
                        today_report_bonus += EVENT_TODAY_REPORT_EXTRA_WEIGHT
                    elif report_signal == "偏利空":
                        today_report_bonus -= EVENT_TODAY_REPORT_EXTRA_WEIGHT
                matched = True
                break

        if not matched and type_weight != 0:
            if type_weight > 0:
                tags.append(f"公告利多:{notice_type}")
            else:
                tags.append(f"公告风险:{notice_type}")
            weighted_score += type_weight
            if is_today_report:
                tags.append(f"今日财报:{report_signal}")
                if report_signal == "偏利多":
                    today_report_bonus += EVENT_TODAY_REPORT_EXTRA_WEIGHT
                elif report_signal == "偏利空":
                    today_report_bonus -= EVENT_TODAY_REPORT_EXTRA_WEIGHT

    summary = "；".join(summary_titles[:3]) if summary_titles else "暂无可用公告事件"
    tags = list(dict.fromkeys(tags))[:6]
    notice_types = list(dict.fromkeys(notice_types))[:5]
    total_score = round(weighted_score + today_report_bonus, 2)
    today_report_titles = list(dict.fromkeys(today_report_titles))[:3]
    return tags, summary, total_score, notice_types, today_report_titles


def combine_event_bias(news_bias: int, notice_bias: int) -> float:
    return round(news_bias * EVENT_BIAS_WEIGHT_NEWS + notice_bias * EVENT_BIAS_WEIGHT_NOTICE, 2)


def _keyword_bias(title: str, positive_keywords: List[str], negative_keywords: List[str]) -> float:
    text = str(title).strip()
    if not text:
        return 0.0
    for kw in positive_keywords:
        if kw in text:
            return 1.0
    for kw in negative_keywords:
        if kw in text:
            return -1.0
    return 0.0


def _recency_weight(published: Optional[dt.datetime], ref: dt.datetime) -> float:
    if published is None:
        return 0.35
    delta_days = max((ref - published).total_seconds() / 86400.0, 0.0)
    half_life = max(float(EVENT_RECENCY_HALF_LIFE_DAYS), 0.5)
    return round(0.5 ** (delta_days / half_life), 4)


def extract_event_themes(items: List[Dict]) -> List[str]:
    themes: List[str] = []
    for item in items[:8]:
        title = str(item.get("title", "")).strip()
        if not title:
            continue
        notice_type = classify_notice_type(title)
        if notice_type in {"中标订单", "重大合同"}:
            themes.append("订单中标")
        elif notice_type in {"回购", "增持"}:
            themes.append("回购增持")
        elif notice_type in {"年报", "中报", "一季报", "三季报", "业绩预告", "业绩快报"}:
            signal = _extract_report_signal(title)
            if signal == "偏利多":
                themes.append("业绩利多")
            elif signal == "偏利空":
                themes.append("业绩利空")
            else:
                themes.append("财报披露")
        elif notice_type in {"高管减持", "减持"}:
            themes.append("减持风险")
        elif notice_type in {"监管处罚", "立案诉讼", "问询函", "风险提示"}:
            themes.append("监管风险")

        if any(k in title for k in ["回购", "增持"]):
            themes.append("回购增持")
        if any(k in title for k in ["中标", "订单", "签约", "重大合同"]):
            themes.append("订单中标")
        if any(k in title for k in ["业绩预增", "扭亏", "增长", "超预期"]):
            themes.append("业绩利多")
        if any(k in title for k in ["高管减持", "董事减持", "监事减持", "核心人员减持", "减持"]):
            themes.append("减持风险")
    return list(dict.fromkeys(themes))[:5]


def parse_event_time(value: str) -> Optional[dt.datetime]:
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none"}:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%Y%m%d", "%Y/%m/%d %H:%M:%S", "%Y/%m/%d"):
        try:
            return dt.datetime.strptime(text, fmt)
        except Exception:
            continue
    try:
        parsed = dt.datetime.fromisoformat(text)
        return parsed
    except Exception:
        return None


def filter_event_items_as_of(
    items: List[Dict],
    as_of_date,
    lookback_days: int = EVENT_SCORE_LOOKBACK_DAYS,
) -> List[Dict]:
    if not items:
        return []
    ref = as_of_date
    if hasattr(ref, "to_pydatetime"):
        ref = ref.to_pydatetime()
    if isinstance(ref, dt.date) and not isinstance(ref, dt.datetime):
        ref = dt.datetime.combine(ref, dt.time.max)
    if not isinstance(ref, dt.datetime):
        return []
    cutoff = ref - dt.timedelta(days=max(int(lookback_days), 1))

    kept: List[Tuple[dt.datetime, Dict]] = []
    undated: List[Dict] = []
    for item in items:
        published = parse_event_time(item.get("publish_time", ""))
        if published is None:
            undated.append(item)
            continue
        if cutoff <= published <= ref:
            kept.append((published, item))
    kept.sort(key=lambda x: x[0], reverse=True)
    return [item for _, item in kept] + undated[:2]


def score_event_bias_as_of(
    news_items: List[Dict],
    notice_items: List[Dict],
    as_of_date,
) -> Dict:
    ref = as_of_date
    if hasattr(ref, "to_pydatetime"):
        ref = ref.to_pydatetime()
    if isinstance(ref, dt.date) and not isinstance(ref, dt.datetime):
        ref = dt.datetime.combine(ref, dt.time.max)

    hist_news = filter_event_items_as_of(news_items, ref)
    hist_notice = filter_event_items_as_of(notice_items, ref)
    news_tags, news_summary, _, = summarize_event_news(hist_news)
    notice_tags, notice_summary, _, notice_types, _ = summarize_notice_events_weighted(hist_notice)

    news_bias = 0.0
    for item in hist_news[:8]:
        title = str(item.get("title", "")).strip()
        published = parse_event_time(item.get("publish_time", ""))
        news_bias += _keyword_bias(title, POSITIVE_EVENT_KEYWORDS, NEGATIVE_EVENT_KEYWORDS) * _recency_weight(published, ref)

    notice_bias = 0.0
    for item in hist_notice[:8]:
        title = str(item.get("title", "")).strip()
        published = parse_event_time(item.get("publish_time", ""))
        notice_type = classify_notice_type(title)
        type_weight = NOTICE_TYPE_WEIGHTS.get(notice_type, 0.0)
        signed = _keyword_bias(title, POSITIVE_NOTICE_KEYWORDS, NEGATIVE_NOTICE_KEYWORDS)
        if signed == 0.0 and type_weight != 0:
            signed = 1.0 if type_weight > 0 else -1.0
        base_score = abs(type_weight) if type_weight != 0 else 0.8
        notice_bias += signed * base_score * _recency_weight(published, ref)

    news_bias = round(news_bias, 2)
    notice_bias = round(notice_bias, 2)
    combined = round(news_bias * EVENT_BIAS_WEIGHT_NEWS + notice_bias * EVENT_BIAS_WEIGHT_NOTICE, 2)
    return {
        "news_items": hist_news,
        "notice_items": hist_notice,
        "themes": extract_event_themes([*hist_notice, *hist_news]),
        "news_tags": news_tags,
        "notice_tags": notice_tags,
        "news_summary": news_summary,
        "notice_summary": notice_summary,
        "notice_types": notice_types,
        "news_bias": news_bias,
        "notice_bias": notice_bias,
        "event_bias": combined,
    }
