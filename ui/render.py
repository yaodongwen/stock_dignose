# -*- coding: utf-8 -*-
from __future__ import annotations

import os

import matplotlib.pyplot as plt
import mplfinance as mpf
import pandas as pd
from matplotlib import font_manager
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table

from config import CHART_FIGSIZE, CHART_LOOKBACK, CHART_STYLE, DEEPSEEK_BASE_URL, DEEPSEEK_TIMEOUT, OUTPUT_DIR
from reviewers.deepseek import has_deepseek_key, review_stock_with_deepseek
from utils.helpers import find_col, format_number

console = Console()

_FONT_CONFIGURED = False


def _configure_chinese_font() -> None:
    global _FONT_CONFIGURED
    if _FONT_CONFIGURED:
        return

    candidates = [
        "PingFang SC",
        "Hiragino Sans GB",
        "Heiti SC",
        "STHeiti",
        "Songti SC",
        "Arial Unicode MS",
        "SimHei",
        "Microsoft YaHei",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "WenQuanYi Zen Hei",
        "DejaVu Sans",
    ]
    available = {font.name for font in font_manager.fontManager.ttflist}
    picked = [name for name in candidates if name in available]
    if not picked:
        picked = ["DejaVu Sans"]
        console.print("[yellow]⚠️ 未检测到可用中文字体，图表中文可能仍显示异常。[/yellow]")

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = picked
    plt.rcParams["axes.unicode_minus"] = False
    _FONT_CONFIGURED = True


_configure_chinese_font()
plt.rcParams["axes.unicode_minus"] = False


def build_total_progress() -> Progress:
    return Progress(
        SpinnerColumn(),
        TextColumn("[bold]{task.description}[/bold]"),
        TextColumn("[bold cyan]{task.fields[stage]}[/bold cyan]"),
        BarColumn(bar_width=None),
        MofNCompleteColumn(),
        TextColumn("{task.percentage:>3.0f}%"),
        TextColumn("已耗时"),
        TimeElapsedColumn(),
        TextColumn("预计剩余"),
        TimeRemainingColumn(),
        console=console,
        transient=False,
    )


def plot_stock_chart(symbol: str, result: dict) -> None:
    _configure_chinese_font()
    df = result["df"].copy().tail(CHART_LOOKBACK)

    apds = []
    panels = 1

    for col in ["MA5", "MA10", "MA20", "MA60", "BOLL_UP", "BOLL_MID", "BOLL_LOW"]:
        if col in df.columns:
            apds.append(mpf.make_addplot(df[col], panel=0, width=0.9))

    macd_col = "MACD" if "MACD" in df.columns else find_col(df, ["macd_"])
    macd_signal_col = "MACD_SIGNAL" if "MACD_SIGNAL" in df.columns else find_col(df, ["macds_"])
    macd_hist_col = "MACD_HIST" if "MACD_HIST" in df.columns else find_col(df, ["macdh_"])
    if macd_col and macd_signal_col and macd_hist_col:
        apds.append(mpf.make_addplot(df[macd_col], panel=panels, ylabel="MACD"))
        apds.append(mpf.make_addplot(df[macd_signal_col], panel=panels))
        apds.append(mpf.make_addplot(df[macd_hist_col], panel=panels, type="bar"))
        panels += 1

    if all(col in df.columns for col in ["K", "D", "J"]):
        apds.append(mpf.make_addplot(df["K"], panel=panels, ylabel="KDJ"))
        apds.append(mpf.make_addplot(df["D"], panel=panels))
        apds.append(mpf.make_addplot(df["J"], panel=panels))
        panels += 1

    if "RSI14" in df.columns:
        apds.append(mpf.make_addplot(df["RSI14"], panel=panels, ylabel="RSI"))
        panels += 1

    title = (
        f"{result['名称']}({symbol}) | 现价:{result['现价']} | "
        f"短线:{result['短线评分']} | 长期:{result['长期评分']} | {result['综合建议']}"
    )
    file_path = os.path.join(OUTPUT_DIR, f"{symbol}.png")

    try:
        mpf.plot(
            df,
            type="candle",
            volume=False,
            addplot=apds,
            figsize=CHART_FIGSIZE,
            title=title,
            style=CHART_STYLE,
            panel_ratios=tuple([6] + [2] * (panels - 1)),
            savefig=file_path,
            tight_layout=True,
        )
    except Exception as e:
        console.print(f"[yellow]⚠️ 绘图 {symbol} 失败：{e}[/yellow]")


def _display_text(value, default: str = "-") -> str:
    if value is None:
        return default
    text = str(value).strip()
    if not text or text.lower() == "none":
        return default
    return text


def _score_style(score: float) -> str:
    if score >= 35:
        return "green"
    if score >= 10:
        return "yellow"
    if score >= -10:
        return "bright_yellow"
    return "red"


def short_action_label(text: str) -> str:
    mapping = {
        "可分批低吸 / 回踩参与做T": "低吸做T",
        "小仓位试错": "小仓试错",
        "观察为主": "观察",
        "不追高，等待信号": "等信号",
        "减仓或回避": "减仓/回避",
        "回避为主": "回避",
        "可考虑趋势持有 + 逢回调配置": "趋势持有",
        "适合观察，不宜重仓": "观察",
        "仅作备选": "备选",
        "暂不作为长期核心仓": "非核心",
        "长期配置回避": "回避",
    }
    return mapping.get(text, text)


def show_rich_table(results: list[dict]) -> None:
    table = Table(title="自选股双模型分析总览", box=box.SIMPLE_HEAVY, show_lines=False, pad_edge=False, expand=True)
    table.add_column("名称", style="bold cyan", no_wrap=True)
    table.add_column("现价", justify="right", no_wrap=True)
    table.add_column("短线", justify="center", no_wrap=True)
    table.add_column("长期", justify="center", no_wrap=True)
    table.add_column("综合建议", style="bold", overflow="fold")
    table.add_column("买点", no_wrap=True)
    table.add_column("止损", justify="right", no_wrap=True)
    table.add_column("止盈1", justify="right", no_wrap=True)
    table.add_column("风险标签", overflow="fold")

    for r in results:
        table.add_row(
            _display_text(r["名称"]),
            _display_text(format_number(r["现价"])),
            f"[{_score_style(r['短线评分'])}]{r['短线评分']:+.0f}[/{_score_style(r['短线评分'])}] {short_action_label(r['短线建议'])}",
            f"[{_score_style(r['长期评分'])}]{r['长期评分']:+.0f}[/{_score_style(r['长期评分'])}] {short_action_label(r['长期建议'])}",
            _display_text(r["综合建议"]),
            _display_text(r["短线买点区间"]),
            _display_text(format_number(r["止损点"])),
            _display_text(format_number(r["止盈1"])),
            _display_text(r["风险标签"]),
        )

    console.print(table)


def show_metric_table(results: list[dict]) -> None:
    table = Table(title="关键指标补充", box=box.MINIMAL_DOUBLE_HEAD, show_lines=False, pad_edge=False, expand=True)
    table.add_column("名称", style="bold cyan", no_wrap=True)
    table.add_column("量比", justify="right", no_wrap=True)
    table.add_column("换手率", justify="right", no_wrap=True)
    table.add_column("PE", justify="right", no_wrap=True)
    table.add_column("PB", justify="right", no_wrap=True)
    table.add_column("股息率", justify="right", no_wrap=True)
    table.add_column("风格", overflow="fold")

    for r in results:
        table.add_row(
            _display_text(r["名称"]),
            _display_text(format_number(r["量比"])),
            _display_text(format_number(r["换手率"])),
            _display_text(format_number(r["动态PE"])),
            _display_text(format_number(r["PB"])),
            _display_text(format_number(r["股息率"])),
            _display_text(r["估值风格"]),
        )

    console.print(table)


def show_candidate_table(results: list[dict], title: str = "今日候选池") -> None:
    table = Table(title=title, box=box.ROUNDED, show_lines=False, pad_edge=False, expand=True)
    table.add_column("类型", no_wrap=True)
    table.add_column("名称", style="bold cyan", no_wrap=True)
    table.add_column("现价", justify="right", no_wrap=True)
    table.add_column("综合分", justify="right", no_wrap=True)
    table.add_column("进场分", justify="right", no_wrap=True)
    table.add_column("短线", justify="center", no_wrap=True)
    table.add_column("长期", justify="center", no_wrap=True)
    table.add_column("事件分", justify="right", no_wrap=True)
    table.add_column("弱市形态", no_wrap=True)
    table.add_column("买点", no_wrap=True)
    table.add_column("RR", justify="right", no_wrap=True)
    table.add_column("建议仓位", justify="right", no_wrap=True)
    table.add_column("候选标签", overflow="fold")

    for r in results:
        cand_style = "green" if r["候选类型"] == "可买" else "yellow"
        table.add_row(
            f"[{cand_style}]{r['候选类型']}[/{cand_style}]",
            _display_text(r["名称"]),
            _display_text(format_number(r["现价"])),
            _display_text(format_number(r["综合得分"])),
            _display_text(format_number(r.get("进场时机分", 0))),
            f"[{_score_style(r['短线评分'])}]{r['短线评分']:+.0f}[/{_score_style(r['短线评分'])}]",
            f"[{_score_style(r['长期评分'])}]{r['长期评分']:+.0f}[/{_score_style(r['长期评分'])}]",
            _display_text(format_number(r.get("综合事件分", 0))),
            _display_text(r.get("弱市形态", "无")),
            _display_text(r["短线买点区间"]),
            _display_text(format_number(r["风险收益比"])),
            _display_text(r.get("建议仓位", "-")),
            _display_text(r["候选标签"]),
        )

    console.print(table)


def show_detail_panels(results: list[dict], top_n: int = 5) -> None:
    for r in results[:top_n]:
        content = (
            f"[bold]现价 / K线基准价：[/bold]{r['现价']} / {r.get('K线收盘价', r['现价'])}（{r.get('实时价来源', '未知')}）\n"
            f"[bold]K线获取方式：[/bold]{r.get('K线获取方式', '未知')}\n"
            f"[bold]市场状态 / 进场分：[/bold]{r.get('市场状态', '未知')} / {r.get('进场时机分', 0)}\n"
            f"[bold]弱市形态：[/bold]{r.get('弱市形态', '无')}\n"
            f"[bold]建议仓位 / 金额：[/bold]{r.get('建议仓位', '-')} / {r.get('建议买入金额', '-')}\n"
            f"[bold]短线信号：[/bold]{r['短线信号']} / {r['短线建议']}\n"
            f"[bold]长期信号：[/bold]{r['长期信号']} / {r['长期建议']}\n"
            f"[bold]综合建议：[/bold]{r['综合建议']}（{r['综合风格']}）\n\n"
            f"[bold]异动标签：[/bold]{r.get('异动标签', '暂无')}\n"
            f"[bold]事件标签：[/bold]{r.get('事件标签', '暂无')}\n"
            f"[bold]公告类型：[/bold]{r.get('公告类型', '暂无')}\n"
            f"[bold]新闻摘要：[/bold]{r.get('新闻摘要', '暂无')}\n"
            f"[bold]公告摘要：[/bold]{r.get('公告摘要', '暂无')}\n"
            f"[bold]综合事件分：[/bold]{r.get('综合事件分', 0)}\n\n"
            f"[bold]短线买点：[/bold]{r['短线买点区间']}\n"
            f"[bold]长期参考买点：[/bold]{r['长期参考买点']}\n"
            f"[bold]止损点：[/bold]{r['止损点']}\n"
            f"[bold]止盈1：[/bold]{r['止盈1']}\n"
            f"[bold]止盈2：[/bold]{r['止盈2']}\n"
            f"[bold]风险收益比：[/bold]{r['风险收益比']}\n\n"
            f"[bold]量比 / 换手率：[/bold]{r['量比']} / {r['换手率']}\n"
            f"[bold]动态PE / PB / 股息率：[/bold]{r['动态PE']} / {r['PB']} / {r['股息率']}\n\n"
            f"[bold]买入原因：[/bold]{r['买入原因']}\n\n"
            f"[bold]卖出原因：[/bold]{r['卖出原因']}\n\n"
            f"[bold]量价预警：[/bold]{r['预警信号']}"
        )
        console.print(Panel(content, title=f"{r['名称']} | 短线{r['短线评分']} / 长期{r['长期评分']}"))


def show_holdings_table(results: list[dict], title: str = "当前持仓管理") -> None:
    table = Table(title=title, box=box.HEAVY_HEAD, show_lines=False, pad_edge=False, expand=True)
    table.add_column("名称", style="bold cyan", no_wrap=True)
    table.add_column("持股数", justify="right", no_wrap=True)
    table.add_column("成本价", justify="right", no_wrap=True)
    table.add_column("现价", justify="right", no_wrap=True)
    table.add_column("浮盈亏%", justify="right", no_wrap=True)
    table.add_column("今天操作", no_wrap=True)
    table.add_column("明天计划", no_wrap=True)
    table.add_column("止损/止盈", no_wrap=True)
    table.add_column("判断依据", overflow="fold")

    for r in results:
        pnl_style = "green" if float(r.get("浮盈亏%", 0) or 0) >= 0 else "red"
        table.add_row(
            _display_text(r["名称"]),
            _display_text(format_number(r["持股数"])),
            _display_text(format_number(r["成本价"])),
            _display_text(format_number(r["现价"])),
            f"[{pnl_style}]{r['浮盈亏%']}[/{pnl_style}]",
            _display_text(r["今天操作"]),
            _display_text(r["明天计划"]),
            f"{r['参考止损']} / {r['参考止盈']}",
            _display_text(r["判断依据"]),
        )

    console.print(table)


def show_deepseek_reviews(results: list[dict], top_n: int, model: str, progress: Progress | None = None, task_id=None) -> None:
    if not results:
        return

    if not has_deepseek_key():
        console.print("[yellow]⚠️ 未检测到 DEEPSEEK_API_KEY，已跳过 DeepSeek 二次复核[/yellow]")
        return

    console.print(f"\n[bold blue]DeepSeek 二次复核中（前 {min(top_n, len(results))} 只）...[/bold blue]\n")
    reviewed = 0

    for result in results[:top_n]:
        reviewed += 1
        console.print(f"[blue]({reviewed}/{min(top_n, len(results))}) 复核中：{result['代码']} {result['名称']}[/blue]")
        review_text = review_stock_with_deepseek(
            result,
            model=model,
            base_url=DEEPSEEK_BASE_URL,
            timeout=DEEPSEEK_TIMEOUT,
        )
        if not review_text:
            review_text = "DeepSeek 复核失败，可能是 API Key 未配置、网络不可用，或接口调用被拒绝。"

        console.print(
            Panel(
                review_text,
                title=f"DeepSeek复核 | {result['名称']} | {result.get('候选类型', '候选')}",
                border_style="blue",
            )
        )
        if progress is not None and task_id is not None:
            progress.update(task_id, advance=1, stage=f"DeepSeek复核 {reviewed}/{min(top_n, len(results))}")
