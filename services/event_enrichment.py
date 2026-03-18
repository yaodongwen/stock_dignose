# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import Dict, List, Optional

from rich.progress import Progress

from analyzers.event_signals import (
    build_abnormal_tags,
    combine_event_bias,
    summarize_event_news,
    summarize_notice_events_weighted,
)
from config import EVENT_ENRICH_ENABLED
from data.fetch_events import get_recent_stock_events, get_recent_stock_notices


def enrich_results_with_events(
    results: List[Dict],
    limit: int,
    progress: Optional[Progress] = None,
    task_id=None,
    detail_task_id=None,
) -> List[Dict]:
    if not EVENT_ENRICH_ENABLED or not results:
        return results

    enriched: List[Dict] = []
    for idx, result in enumerate(results):
        item = dict(result)
        if idx < limit:
            stock_label = f"{item['代码']} {item['名称']}"
            if progress is not None and task_id is not None:
                progress.update(
                    task_id,
                    stage=f"事件增强 {idx + 1}/{limit} {stock_label}",
                )
            if progress is not None and detail_task_id is not None:
                progress.update(
                    detail_task_id,
                    visible=True,
                    total=3,
                    completed=0,
                    stage=f"{stock_label} 抓取新闻",
                )
            abnormal_tags = build_abnormal_tags(item)
            news_items = get_recent_stock_events(item["代码"])
            if progress is not None and task_id is not None:
                progress.update(task_id, advance=1, stage=f"事件增强 {idx + 1}/{limit} {stock_label}")
            if progress is not None and detail_task_id is not None:
                progress.update(detail_task_id, advance=1, stage=f"{stock_label} 抓取公告")
            notice_items = get_recent_stock_notices(item["代码"])
            if progress is not None and task_id is not None:
                progress.update(task_id, advance=1, stage=f"事件增强 {idx + 1}/{limit} {stock_label}")
            if progress is not None and detail_task_id is not None:
                progress.update(detail_task_id, advance=1, stage=f"{stock_label} 整理结果")
            news_tags, news_summary, news_bias = summarize_event_news(news_items)
            notice_tags, notice_summary, notice_bias, notice_types, today_report_titles = summarize_notice_events_weighted(
                notice_items
            )
            event_bias = combine_event_bias(news_bias, notice_bias)
            event_tags = [*news_tags, *notice_tags]
            item["异动标签"] = "、".join(abnormal_tags) if abnormal_tags else "暂无明显异动"
            item["事件标签"] = "、".join(event_tags) if event_tags else "暂无明确事件标签"
            item["公告类型"] = "、".join(notice_types) if notice_types else "暂无明确公告类型"
            item["新闻摘要"] = news_summary
            item["公告摘要"] = notice_summary
            item["今日财报重点"] = "是" if today_report_titles else "否"
            item["今日财报标题"] = "；".join(today_report_titles) if today_report_titles else "无"
            item["事件摘要"] = f"新闻：{news_summary} | 公告：{notice_summary}"
            item["新闻事件分"] = news_bias
            item["公告事件分"] = notice_bias
            item["综合事件分"] = event_bias
            item["事件偏向分"] = event_bias
        else:
            item["异动标签"] = "未展开"
            item["事件标签"] = "未展开"
            item["公告类型"] = "未展开"
            item["新闻摘要"] = "未展开"
            item["公告摘要"] = "未展开"
            item["今日财报重点"] = "未展开"
            item["今日财报标题"] = "未展开"
            item["事件摘要"] = "未展开"
            item["新闻事件分"] = 0
            item["公告事件分"] = 0
            item["综合事件分"] = 0
            item["事件偏向分"] = 0
        enriched.append(item)

    if progress is not None and detail_task_id is not None:
        progress.update(detail_task_id, visible=False, completed=0, total=3, stage="等待事件增强")

    return enriched
