# -*- coding: utf-8 -*-
"""
reviewers/deepseek.py

使用 DeepSeek 对候选股票做二次复核。
该模块是可选增强层：
- 未配置 API Key 时不影响主流程
- 本地规则先筛候选，再交给 DeepSeek 输出更详细建议
"""

from __future__ import annotations

import os
from typing import Dict, Optional

import requests
from config import DEEPSEEK_BASE_URL, DEEPSEEK_MODEL_NAME, DEEPSEEK_TIMEOUT


def has_deepseek_key() -> bool:
    return bool(os.environ.get("DEEPSEEK_API_KEY"))


def build_review_prompt(result: Dict) -> str:
    return f"""
请你作为一个审慎的A股交易复核助手，对下面这只股票做“二次验证”。

要求：
1. 不要只复述输入数据，要判断这只股票今天到底适不适合买。
2. 明确给出结论：可买 / 仅观察 / 不建议买。
3. 如果可买，要给出更细的买法：更适合低吸、回踩确认还是突破跟随。
4. 必须指出最关键的2-4个风险点。
5. 用简洁但专业的中文输出。
6. 不要承诺收益，不要使用绝对化表达。

股票信息：
- 代码：{result.get('代码')}
- 名称：{result.get('名称')}
- 现价：{result.get('现价')}
- 综合得分：{result.get('综合得分')}
- 短线评分：{result.get('短线评分')}
- 短线信号：{result.get('短线信号')}
- 短线建议：{result.get('短线建议')}
- 长期评分：{result.get('长期评分')}
- 长期信号：{result.get('长期信号')}
- 长期建议：{result.get('长期建议')}
- 综合建议：{result.get('综合建议')}
- 估值风格：{result.get('估值风格')}
- 候选类型：{result.get('候选类型', '未分类')}
- 候选标签：{result.get('候选标签')}
- 综合事件分：{result.get('综合事件分')}
- 公告类型：{result.get('公告类型')}
- 今日财报重点：{result.get('今日财报重点')}
- 今日财报标题：{result.get('今日财报标题')}
- 新闻摘要：{result.get('新闻摘要')}
- 公告摘要：{result.get('公告摘要')}
- 风险收益比：{result.get('风险收益比')}
- 短线买点区间：{result.get('短线买点区间')}
- 长期参考买点：{result.get('长期参考买点')}
- 止损点：{result.get('止损点')}
- 止盈1：{result.get('止盈1')}
- 止盈2：{result.get('止盈2')}
- 量比：{result.get('量比')}
- 换手率：{result.get('换手率')}
- 动态PE：{result.get('动态PE')}
- PB：{result.get('PB')}
- 股息率：{result.get('股息率')}
- MACD柱：{result.get('MACD柱')}
- K/D/J：{result.get('K')}/{result.get('D')}/{result.get('J')}
- RSI14：{result.get('RSI14')}
- ADX：{result.get('ADX')}
- MA20：{result.get('MA20')}
- MA60：{result.get('MA60')}
- 风险标签：{result.get('风险标签')}
- 量价预警：{result.get('预警信号')}
- 买入原因：{result.get('买入原因')}
- 卖出原因：{result.get('卖出原因')}

请按这个结构输出：
1. 结论
2. 为什么这样判断
3. 更细的操作建议
4. 关键风险
5. 明天最该观察的信号
""".strip()


def review_stock_with_deepseek(
    result: Dict,
    model: str = DEEPSEEK_MODEL_NAME,
    base_url: str = DEEPSEEK_BASE_URL,
    timeout: int = DEEPSEEK_TIMEOUT,
) -> Optional[str]:
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        return None

    url = base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "stream": False,
        "messages": [
            {
                "role": "system",
                "content": "你是一个谨慎、专业、偏交易实战的A股复核助手。你的任务是复核候选股票，而不是盲目支持买入。",
            },
            {
                "role": "user",
                "content": build_review_prompt(result),
            },
        ],
    }

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=timeout)
        response.raise_for_status()
        data = response.json()
        choices = data.get("choices", [])
        if not choices:
            return None
        message = choices[0].get("message", {})
        content = message.get("content")
        return str(content).strip() if content else None
    except Exception:
        return None
