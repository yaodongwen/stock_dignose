# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse

from config import DEEPSEEK_ENABLED_BY_DEFAULT, DEEPSEEK_MODEL_NAME, DEEPSEEK_REVIEW_TOP_N

MARKET_SCAN_DEFAULT_PRELIMIT = 300
MARKET_SCAN_DEFAULT_TOPN = 20


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="A股技术分析与买点筛选工具")
    parser.add_argument(
        "--scope",
        choices=["watchlist", "market"],
        default="watchlist",
        help="扫描范围：watchlist=自选池，market=全市场预筛后扫描",
    )
    parser.add_argument(
        "--mode",
        choices=["rank", "buy"],
        default="rank",
        help="输出模式：rank=完整排序，buy=只看今天候选池",
    )
    parser.add_argument("--top-n", type=int, default=MARKET_SCAN_DEFAULT_TOPN, help="展示前N只结果")
    parser.add_argument(
        "--market-prelimit",
        type=int,
        default=MARKET_SCAN_DEFAULT_PRELIMIT,
        help="全市场模式下先预筛多少只再做完整分析",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="不生成图表，市场扫描时建议开启以加快速度",
    )
    parser.add_argument(
        "--detail-n",
        type=int,
        default=5,
        help="详情面板展示前几只",
    )
    parser.add_argument(
        "--refresh-code-list",
        action="store_true",
        help="强制刷新本地A股股票列表缓存",
    )
    parser.add_argument(
        "--refresh-kline",
        action="store_true",
        help="强制全量刷新K线历史数据，不使用本地K线缓存",
    )
    deepseek_group = parser.add_mutually_exclusive_group()
    deepseek_group.add_argument(
        "--deepseek-review",
        dest="deepseek_review",
        action="store_true",
        help="使用 DeepSeek 对候选股票做二次复核",
    )
    deepseek_group.add_argument(
        "--no-deepseek-review",
        dest="deepseek_review",
        action="store_false",
        help="关闭 DeepSeek 二次复核",
    )
    parser.add_argument(
        "--deepseek-top-n",
        type=int,
        default=DEEPSEEK_REVIEW_TOP_N,
        help="使用 DeepSeek 复核前几只候选股票",
    )
    parser.add_argument(
        "--deepseek-model",
        type=str,
        default=DEEPSEEK_MODEL_NAME,
        help="DeepSeek 模型名",
    )
    parser.set_defaults(deepseek_review=DEEPSEEK_ENABLED_BY_DEFAULT)
    return parser.parse_args()
