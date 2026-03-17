# -*- coding: utf-8 -*-
"""
增强版 A 股自选股技术分析脚本
功能：
1. 获取新浪财经 K 线数据
2. 计算 MACD / KDJ / RSI / BOLL / MA / ATR / 成交量均线
3. 输出：建议、买点、止损、止盈、买卖原因
4. 生成更美观的终端表格
5. 为每只股票保存分析图

注意：
- 本脚本仅供学习研究，不构成投资建议
- 新浪接口可能存在变动，如失效需更换数据源
"""

import os
import time
import warnings
from typing import Optional, Dict, List

import requests
import pandas as pd
import pandas_ta as ta
import matplotlib.pyplot as plt
import mplfinance as mpf

from tabulate import tabulate
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

warnings.filterwarnings("ignore")
console = Console()

# ========== 基础配置 ==========
OUTPUT_DIR = "stock_charts"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# matplotlib 中文显示
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "SimHei", "Microsoft YaHei", "Heiti TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

stock_map = {
        "600309":  "万华化学",
        "601012":  "隆基绿能",
        "002064":  "华峰化学",
        "601288":  "农业银行",
        "000001":  "平安银行",
        "002055":  "ST得润",
        "002218":  "拓日新能",
        "601088":  "中国神华",
        "601398":  "工商银行",
        "603105":  "芯能科技",
        "601231":  "环旭电子",
        "000050":  "深天马A",
        "601908":  "京运通",
}

# ========== 数据获取 ==========
def get_sina_symbol(symbol: str) -> str:
    """转为新浪代码格式"""
    if symbol.startswith("6"):
        return f"sh{symbol}"
    elif symbol.startswith(("0", "3")):
        return f"sz{symbol}"
    else:
        return f"sh{symbol}"


def get_data_sina(symbol: str, datalen: int = 500) -> Optional[pd.DataFrame]:
    """
    获取新浪 K 线数据
    scale=240 对 A 股通常可近似视为日线
    """
    code = get_sina_symbol(symbol)
    url = (
        "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/"
        f"CN_MarketData.getKLineData?symbol={code}&scale=240&ma=no&datalen={datalen}"
    )

    headers = {
        "User-Agent": "Mozilla/5.0",
        "Referer": "https://finance.sina.com.cn"
    }

    try:
        resp = requests.get(url, headers=headers, timeout=10)
        resp.raise_for_status()

        text = resp.text.strip()
        if not text:
            return None

        data = resp.json()
        if not isinstance(data, list) or len(data) < 120:
            return None

        df = pd.DataFrame(data)

        if "day" in df.columns:
            df.rename(columns={"day": "date"}, inplace=True)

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
        df.set_index("date", inplace=True)
        df = df.sort_index()
        df = df[~df.index.duplicated(keep="last")]

        if len(df) < 120:
            return None

        return df

    except Exception as e:
        console.print(f"[red]获取 {symbol} 数据失败：{e}[/red]")
        return None


# ========== 指标计算 ==========
def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """添加技术指标"""
    df = df.copy()

    # 均线
    for n in [5, 10, 20, 30, 60]:
        df[f"MA{n}"] = ta.sma(df["close"], length=n)

    # MACD
    macd = ta.macd(df["close"], fast=12, slow=26, signal=9)
    df = pd.concat([df, macd], axis=1)

    # KDJ
    kdj = ta.kdj(df["high"], df["low"], df["close"], length=9, signal=3)
    df = pd.concat([df, kdj], axis=1)

    # RSI
    df["RSI6"] = ta.rsi(df["close"], length=6)
    df["RSI14"] = ta.rsi(df["close"], length=14)

    # 布林带
    boll = ta.bbands(df["close"], length=20, std=2)
    df = pd.concat([df, boll], axis=1)

    # ATR
    df["ATR14"] = ta.atr(df["high"], df["low"], df["close"], length=14)

    # 成交量均线
    df["VMA5"] = ta.sma(df["volume"], length=5)
    df["VMA10"] = ta.sma(df["volume"], length=10)

    return df


def safe_float(x, default=0.0):
    try:
        if pd.isna(x):
            return default
        return float(x)
    except Exception:
        return default


def clamp(x, low, high):
    return max(low, min(high, x))


# ========== 核心分析 ==========
def analyze_stock(symbol: str) -> Optional[Dict]:
    df = get_data_sina(symbol)
    if df is None:
        return None

    try:
        df = add_indicators(df).dropna()
        if len(df) < 80:
            return None

        last = df.iloc[-1]
        prev = df.iloc[-2]

        close = safe_float(last["close"])
        volume = safe_float(last["volume"])

        ma5 = safe_float(last["MA5"])
        ma10 = safe_float(last["MA10"])
        ma20 = safe_float(last["MA20"])
        ma60 = safe_float(last["MA60"])

        macd = safe_float(last.get("MACD_12_26_9", 0))
        macds = safe_float(last.get("MACDs_12_26_9", 0))
        macdh = safe_float(last.get("MACDh_12_26_9", 0))
        prev_macdh = safe_float(prev.get("MACDh_12_26_9", 0))

        k = safe_float(last.get("K_9_3", 0))
        d = safe_float(last.get("D_9_3", 0))
        j = safe_float(last.get("J_9_3", 0))

        prev_k = safe_float(prev.get("K_9_3", 0))
        prev_d = safe_float(prev.get("D_9_3", 0))

        rsi14 = safe_float(last["RSI14"])

        boll_upper = safe_float(last.get("BBU_20_2.0", 0))
        boll_mid = safe_float(last.get("BBM_20_2.0", 0))
        boll_lower = safe_float(last.get("BBL_20_2.0", 0))

        atr = safe_float(last["ATR14"])
        vma5 = safe_float(last["VMA5"])
        vma10 = safe_float(last["VMA10"])

        # ===== 趋势 =====
        trend_score = 0
        trend_reasons = []

        if close > ma20 > ma60:
            trend_score += 20
            trend_reasons.append("价格位于MA20和MA60上方，中期趋势偏强")
        elif close > ma20:
            trend_score += 10
            trend_reasons.append("价格站上MA20，短中期略偏强")
        elif close < ma20 < ma60:
            trend_score -= 20
            trend_reasons.append("价格跌破MA20且MA20在MA60下方，中期趋势偏弱")
        else:
            trend_reasons.append("均线趋势一般，方向不够明确")

        if ma5 > ma10 > ma20:
            trend_score += 10
            trend_reasons.append("短期均线多头排列")
        elif ma5 < ma10 < ma20:
            trend_score -= 10
            trend_reasons.append("短期均线空头排列")

        # ===== MACD =====
        macd_score = 0
        macd_reasons = []
        if macd > macds and macdh > prev_macdh:
            macd_score += 15
            macd_reasons.append("MACD快线位于慢线上方，红柱继续放大")
        elif macd > macds:
            macd_score += 8
            macd_reasons.append("MACD处于金叉后的强势区")
        elif macd < macds and macdh < prev_macdh:
            macd_score -= 15
            macd_reasons.append("MACD死叉且绿柱扩大")
        else:
            macd_reasons.append("MACD信号中性")

        # ===== KDJ =====
        kdj_score = 0
        kdj_reasons = []
        kdj_golden_cross = (prev_k <= prev_d) and (k > d)
        kdj_dead_cross = (prev_k >= prev_d) and (k < d)

        if j < 10 and kdj_golden_cross:
            kdj_score += 18
            kdj_reasons.append("KDJ在超卖区形成金叉，存在反弹概率")
        elif j < 20:
            kdj_score += 10
            kdj_reasons.append("KDJ处于低位区域")
        elif j > 100:
            kdj_score -= 18
            kdj_reasons.append("J值极高，短线过热风险大")
        elif j > 85 and kdj_dead_cross:
            kdj_score -= 15
            kdj_reasons.append("KDJ高位死叉，短线回调风险增加")
        else:
            kdj_reasons.append("KDJ中性")

        # ===== RSI =====
        rsi_score = 0
        rsi_reasons = []
        if rsi14 < 30:
            rsi_score += 12
            rsi_reasons.append("RSI14低于30，处于超卖区域")
        elif 30 <= rsi14 <= 55:
            rsi_score += 5
            rsi_reasons.append("RSI14处于可接受区间")
        elif rsi14 > 75:
            rsi_score -= 12
            rsi_reasons.append("RSI14高于75，存在超买风险")
        else:
            rsi_reasons.append("RSI信号中性")

        # ===== 布林带 =====
        boll_score = 0
        boll_reasons = []
        if close <= boll_lower * 1.02:
            boll_score += 8
            boll_reasons.append("价格接近布林下轨，存在均值回归机会")
        elif close >= boll_upper * 0.98:
            boll_score -= 8
            boll_reasons.append("价格接近布林上轨，追高风险偏大")
        else:
            boll_reasons.append("价格位于布林带中部")

        # ===== 量能 =====
        vol_score = 0
        vol_reasons = []
        prev_close = safe_float(prev["close"])
        if volume > vma5 > vma10 and close > prev_close:
            vol_score += 10
            vol_reasons.append("放量上涨，资金参与度较好")
        elif volume < vma5 and close < prev_close:
            vol_score -= 8
            vol_reasons.append("缩量下跌，短期承接偏弱")
        else:
            vol_reasons.append("量能信号一般")

        # ===== 位置 =====
        pos_score = 0
        pos_reasons = []
        recent_20_high = df["high"].tail(20).max()
        recent_20_low = df["low"].tail(20).min()

        if close > recent_20_high * 0.98:
            pos_score += 8
            pos_reasons.append("接近20日高点，若放量突破可能进入加速段")
        elif close < recent_20_low * 1.03:
            pos_score += 4
            pos_reasons.append("接近20日低点，属于低位观察区")
        else:
            pos_reasons.append("价格处于区间中部")

        # ===== 总分 =====
        score = trend_score + macd_score + kdj_score + rsi_score + boll_score + vol_score + pos_score
        score = clamp(score, -100, 100)

        if score >= 55:
            action = "重点关注 / 可分批买入"
            signal = "偏强买入"
        elif 35 <= score < 55:
            action = "谨慎低吸 / 小仓位试错"
            signal = "观察偏多"
        elif 10 <= score < 35:
            action = "继续观察"
            signal = "中性"
        elif -10 <= score < 10:
            action = "观望为主"
            signal = "偏弱震荡"
        elif -35 <= score < -10:
            action = "减仓或不参与"
            signal = "偏空"
        else:
            action = "回避 / 卖出优先"
            signal = "明显转弱"

        # ===== 买卖点 =====
        support_candidates = [x for x in [ma5, ma10, ma20, boll_mid, recent_20_low] if x > 0]
        resistance_candidates = [x for x in [boll_upper, recent_20_high] if x > 0]

        nearest_support = min(support_candidates, key=lambda x: abs(close - x)) if support_candidates else close * 0.97
        nearest_resistance = max(resistance_candidates) if resistance_candidates else close * 1.08

        if score >= 35:
            buy_low = min(close, nearest_support * 1.01)
            buy_high = max(close, nearest_support * 1.03)
        else:
            buy_low = nearest_support * 0.98
            buy_high = nearest_support * 1.01

        stop_loss = min(nearest_support - 1.2 * atr, close - 1.5 * atr)
        stop_loss = max(stop_loss, recent_20_low * 0.97)

        take_profit_1 = max(close + 1.5 * atr, nearest_resistance * 0.98)
        take_profit_2 = max(close + 3.0 * atr, nearest_resistance * 1.03)

        risk = max(close - stop_loss, 0.01)
        reward = max(take_profit_1 - close, 0.01)
        rr = reward / risk

        # ===== 理由 =====
        buy_reasons = []
        sell_reasons = []
        all_positive_reasons = []
        all_negative_reasons = []

        for reason_group, score_part in [
            (trend_reasons, trend_score),
            (macd_reasons, macd_score),
            (kdj_reasons, kdj_score),
            (rsi_reasons, rsi_score),
            (boll_reasons, boll_score),
            (vol_reasons, vol_score),
            (pos_reasons, pos_score),
        ]:
            if score_part >= 0:
                all_positive_reasons.extend(reason_group)
            else:
                all_negative_reasons.extend(reason_group)

        buy_reasons = all_positive_reasons[:4]
        sell_reasons = all_negative_reasons[:4]

        if rr < 1.2:
            sell_reasons.append("当前风险收益比偏低，不适合激进追高")
            score -= 5

        risk_tags = []
        if j > 90:
            risk_tags.append("短线过热")
        if rsi14 > 75:
            risk_tags.append("RSI超买")
        if close < ma20 and close < ma60:
            risk_tags.append("中期弱势")
        if volume < vma5 and close < prev_close:
            risk_tags.append("量能不足")
        if not risk_tags:
            risk_tags.append("风险可控")

        return {
            "代码": stock_map[symbol],
            "现价": round(close, 2),
            "评分": round(score, 1),
            "信号": signal,
            "操作建议": action,
            "买点区间": f"{buy_low:.2f} - {buy_high:.2f}",
            "止损点": round(stop_loss, 2),
            "止盈1": round(take_profit_1, 2),
            "止盈2": round(take_profit_2, 2),
            "风险收益比": round(rr, 2),
            "MACD柱": round(macdh, 4),
            "K": round(k, 2),
            "D": round(d, 2),
            "J": round(j, 2),
            "RSI14": round(rsi14, 2),
            "MA20": round(ma20, 2),
            "MA60": round(ma60, 2),
            "风险标签": "、".join(risk_tags),
            "买入原因": "；".join(buy_reasons) if buy_reasons else "暂无明显买入理由",
            "卖出原因": "；".join(sell_reasons) if sell_reasons else "暂无明显卖出理由",
            "df": df
        }

    except Exception as e:
        console.print(f"[red]分析 {symbol} 失败：{e}[/red]")
        return None


# ========== 图表绘制 ==========
def plot_stock_chart(symbol: str, result: Dict):
    """保存技术分析图"""
    df = result["df"].copy().tail(120)

    apds = []
    used_panels = set([0])  # 主图 panel

    # 主图：均线
    for col in ["MA5", "MA10", "MA20", "MA60"]:
        if col in df.columns:
            apds.append(mpf.make_addplot(df[col], panel=0, width=1))

    # 主图：布林带
    for col in ["BBU_20_2.0", "BBM_20_2.0", "BBL_20_2.0"]:
        if col in df.columns:
            apds.append(mpf.make_addplot(df[col], panel=0, width=0.8))

    next_panel = 1

    # MACD
    if all(col in df.columns for col in ["MACD_12_26_9", "MACDs_12_26_9", "MACDh_12_26_9"]):
        apds.append(mpf.make_addplot(df["MACD_12_26_9"], panel=next_panel, ylabel="MACD"))
        apds.append(mpf.make_addplot(df["MACDs_12_26_9"], panel=next_panel))
        apds.append(mpf.make_addplot(df["MACDh_12_26_9"], panel=next_panel, type="bar"))
        used_panels.add(next_panel)
        next_panel += 1

    # KDJ
    if all(col in df.columns for col in ["K_9_3", "D_9_3", "J_9_3"]):
        apds.append(mpf.make_addplot(df["K_9_3"], panel=next_panel, ylabel="KDJ"))
        apds.append(mpf.make_addplot(df["D_9_3"], panel=next_panel))
        apds.append(mpf.make_addplot(df["J_9_3"], panel=next_panel))
        used_panels.add(next_panel)
        next_panel += 1

    # RSI
    if "RSI14" in df.columns:
        apds.append(mpf.make_addplot(df["RSI14"], panel=next_panel, ylabel="RSI"))
        used_panels.add(next_panel)
        next_panel += 1

    title = (
        f"{symbol} | 现价:{result['现价']} | 评分:{result['评分']} | "
        f"{result['信号']} | 建议:{result['操作建议']}"
    )

    file_path = os.path.join(OUTPUT_DIR, f"{symbol}.png")

    # 动态设置 panel_ratios
    # panel 0 是主图，后面每个副图给较小比例
    panel_count = len(used_panels)
    panel_ratios = [6] + [2] * (panel_count - 1)

    try:
        mpf.plot(
            df,
            type="candle",
            volume=False,  # 先关掉，避免 panel 数混乱
            addplot=apds,
            figsize=(14, 10),
            title=title,
            style="yahoo",
            panel_ratios=tuple(panel_ratios),
            savefig=file_path,
            tight_layout=True
        )
    except Exception as e:
        console.print(f"[red]绘图 {symbol} 失败：{e}[/red]")

# ========== 展示 ==========
def show_rich_table(results: List[Dict]):
    table = Table(title="自选股技术分析结果", show_lines=True)
    columns = [
        "代码", "现价", "评分", "信号", "操作建议",
        "买点区间", "止损点", "止盈1", "止盈2", "风险收益比", "风险标签"
    ]
    for col in columns:
        table.add_column(col, justify="center")

    for r in results:
        table.add_row(
            str(r["代码"]),
            str(r["现价"]),
            str(r["评分"]),
            str(r["信号"]),
            str(r["操作建议"]),
            str(r["买点区间"]),
            str(r["止损点"]),
            str(r["止盈1"]),
            str(r["止盈2"]),
            str(r["风险收益比"]),
            str(r["风险标签"]),
        )

    console.print(table)


def show_detail_panels(results: List[Dict], top_n: int = 5):
    for r in results[:top_n]:
        content = (
            f"[bold]买入原因：[/bold]{r['买入原因']}\n\n"
            f"[bold]卖出原因：[/bold]{r['卖出原因']}\n\n"
            f"[bold]建议买点：[/bold]{r['买点区间']}\n"
            f"[bold]止损点：[/bold]{r['止损点']}\n"
            f"[bold]止盈1：[/bold]{r['止盈1']}\n"
            f"[bold]止盈2：[/bold]{r['止盈2']}\n"
            f"[bold]风险收益比：[/bold]{r['风险收益比']}"
        )
        console.print(Panel(content, title=f"{r['代码']} | {r['信号']} | {r['操作建议']}"))


# ========== 主程序 ==========
def main():
    # 在这里填写你的自选股列表
    watchlist = [
        "600309",  # 万华化学
        "601012",  # 隆基绿能
        "002064",  # 华峰化学
        "601288",  # 农业银行
        "000001",  # 平安银行
        "002055",  # ST得润
        "002218",  # 拓日新能
        "601088",
        "601398",
        "603105",
        "601231",
        "000050",
        "601908"
    ]

    console.print(f"\n[bold cyan]正在扫描 {len(watchlist)} 只股票...[/bold cyan]\n")

    results = []
    for i, symbol in enumerate(watchlist, 1):
        console.print(f"[yellow]({i}/{len(watchlist)}) 分析中：{symbol}[/yellow]")
        result = analyze_stock(symbol)
        if result:
            results.append(result)
            plot_stock_chart(symbol, result)
        else:
            console.print(f"[red]跳过 {symbol}：数据不足或指标计算失败[/red]")
        time.sleep(0.15)

    if not results:
        console.print("[bold red]未获取到有效结果，请检查网络或代码。[/bold red]")
        return

    display_results = sorted(results, key=lambda x: x["评分"], reverse=True)

    console.print("\n[bold green]扫描完成，按评分从高到低排序：[/bold green]\n")
    show_rich_table(display_results)

    df_show = pd.DataFrame([
        {
            "代码": r["代码"],
            "现价": r["现价"],
            "评分": r["评分"],
            "信号": r["信号"],
            "操作建议": r["操作建议"],
            "买点区间": r["买点区间"],
            "止损点": r["止损点"],
            "止盈1": r["止盈1"],
            "止盈2": r["止盈2"],
            "风险收益比": r["风险收益比"],
        }
        for r in display_results
    ])

    print("\n" + "=" * 120)
    print(tabulate(df_show, headers="keys", tablefmt="github", showindex=False))
    print("=" * 120)

    console.print("\n[bold magenta]前5名详细理由：[/bold magenta]\n")
    show_detail_panels(display_results, top_n=min(5, len(display_results)))

    console.print(f"\n[bold cyan]图表已保存到目录：{OUTPUT_DIR}[/bold cyan]")
    console.print("[bold white on red]免责声明：本脚本仅供学习研究，不构成投资建议。[/bold white on red]")


if __name__ == "__main__":
    main()