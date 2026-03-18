# -*- coding: utf-8 -*-
"""
全局配置文件
作用：
1. 存放自选股列表
2. 存放股票名称映射
3. 存放模型参数
4. 存放输出目录、默认窗口参数等
"""

import os

# ========== 项目根目录 ==========
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "stock_charts")
CACHE_DIR = os.path.join(BASE_DIR, "cache")
KLINE_CACHE_DIR = os.path.join(CACHE_DIR, "kline")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(KLINE_CACHE_DIR, exist_ok=True)

# ========== 自选股映射 ==========
STOCK_MAP = {
    "600309": "万华化学",
    "601012": "隆基绿能",
    "002064": "华峰化学",
    "601288": "农业银行",
    # "000001": "平安银行",
    # "002055": "ST得润",
    "002218": "拓日新能",
    "601088": "中国神华",
    "601398": "工商银行",
    "603105": "芯能科技",
    # "601231": "环旭电子",
    "000050": "深天马A",
    # "601908": "京运通",
    "000537": "绿发电力"
}

# ========== 默认自选股 ==========
WATCHLIST = [
    "600309",
    "601012",
    "002064",
    "601288",
    # "000001",
    # "002055",
    "002218",
    "601088",
    "601398",
    "603105",
    # "601231",
    "000050",
    # "601908",
    "000537",
]

# ========== 数据参数 ==========
DEFAULT_KLINE_LENGTH = 500
MIN_KLINE_REQUIRED = 300
MIN_ANALYZE_REQUIRED = 300
HTTP_TIMEOUT = 10
KLINE_CACHE_EXPIRE_HOURS = 6
KLINE_LIMIT_456_THRESHOLD = 3
KLINE_LIMIT_456_SLEEP_SECONDS = 180
KLINE_EMPTY_THRESHOLD = 12
KLINE_EMPTY_SLEEP_SECONDS = 30
KLINE_BACKUP_FAIL_THRESHOLD = 8
KLINE_BACKUP_FAIL_SLEEP_SECONDS = 90
REQUEST_HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Referer": "https://finance.sina.com.cn",
}

# ========== 技术指标参数 ==========
MA_WINDOWS = [5, 10, 20, 30, 60, 120]
EMA_WINDOWS = [12, 26]

MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9

KDJ_LENGTH = 9
KDJ_SIGNAL = 3

RSI_SHORT = 6
RSI_MID = 14

BOLL_LENGTH = 20
BOLL_STD = 2

ATR_LENGTH = 14
ADX_LENGTH = 14

VOLUME_MA_WINDOWS = [5, 10, 20]

RET_WINDOWS = [10, 20]
RANGE_WINDOW = 20

# ========== 短线模型参数 ==========
SHORT_SCORE_WEIGHTS = {
    "trend_major": 16,
    "trend_minor": 8,
    "macd_strong": 12,
    "macd_mid": 6,
    "kdj_strong": 14,
    "kdj_mid": 8,
    "rsi_oversold": 10,
    "rsi_healthy": 5,
    "boll_edge": 6,
    "adx_strong": 6,
    "volume_ratio_good": 8,
    "breakout_near": 6,
    "pullback_near": 4,
    "momentum_good": 5,
    "momentum_bad": -5,
    "st_penalty": -12,
}

# ========== 长线模型参数 ==========
LONG_SCORE_WEIGHTS = {
    "trend_good": 15,
    "trend_mid": 8,
    "trend_bad": -15,
    "low_volatility_bonus": 3,
    "high_volatility_penalty": -5,
    "stable_volume_bonus": 2,
    "ret20_bad": -5,
    "st_penalty": -25,
}

# ========== 估值模型参数 ==========
VALUATION_THRESHOLDS = {
    "pe_low_1": 8,
    "pe_low_2": 15,
    "pe_mid": 25,
    "pe_high": 40,
    "pb_low": 1.2,
    "pb_mid": 2.5,
    "pb_high": 5.0,
    "dividend_high": 5.0,
    "dividend_mid": 3.0,
    "dividend_low": 1.0,
}

# ========== 风险收益比 ==========
MIN_RISK_REWARD_RATIO = 1.2

# ========== 图表参数 ==========
CHART_LOOKBACK = 120
CHART_STYLE = "yahoo"
CHART_FIGSIZE = (14, 10)

# ========== 综合排序参数 ==========
FINAL_RANK_WEIGHTS = {
    "short_term": 0.55,
    "long_term": 0.45,
}

# ========== DeepSeek 复核配置 ==========
DEEPSEEK_ENABLED_BY_DEFAULT = True
DEEPSEEK_REVIEW_TOP_N = 5
DEEPSEEK_BASE_URL = "https://models.sjtu.edu.cn/api"
DEEPSEEK_MODEL_NAME = "deepseek-v3"
DEEPSEEK_TIMEOUT = 60

# ========== 异动 / 事件增强 ==========
EVENT_ENRICH_ENABLED = True
EVENT_ENRICH_TOP_N = 10
EVENT_NEWS_LIMIT = 8
EVENT_NEWS_CACHE_EXPIRE_HOURS = 6
EVENT_HISTORY_LOOKBACK_DAYS = 100
EVENT_NOTICE_LOOKBACK_DAYS = 100
EVENT_FETCH_TIMEOUT_SECONDS = 8
EVENT_NOTICE_TOTAL_TIMEOUT_SECONDS = 15
EVENT_NOTICE_BOOTSTRAP_DAYS = 10
EVENT_NOTICE_REFRESH_DAYS = 3
EVENT_NOTICE_EMPTY_BREAK_DAYS = 2
EVENT_NOTICE_MAX_ITEMS = 30
EVENT_NOTICE_CATEGORIES = ["全部"]
EVENT_BIAS_WEIGHT_NEWS = 1.0
EVENT_BIAS_WEIGHT_NOTICE = 1.6
EVENT_TODAY_REPORT_EXTRA_WEIGHT = 4.0
