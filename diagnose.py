# -*- coding: utf-8 -*-
"""
增强版 A 股自选股技术分析脚本

注意：
- 本脚本仅供学习研究，不构成投资建议
- 三方数据接口可能随时变动
"""

from __future__ import annotations

import time
import warnings

import pandas as pd
from tabulate import tabulate

from app.cli import parse_args
from config import EVENT_ENRICH_TOP_N, OUTPUT_DIR, WATCHLIST
from data.fetch_spot import HAS_AK, fetch_a_share_code_list
from services.event_enrichment import enrich_results_with_events
from services.screener import build_candidate_pool, get_market_symbols
from services.stock_analysis import analyze_stock
from ui.render import (
    build_total_progress,
    console,
    plot_stock_chart,
    short_action_label,
    show_candidate_table,
    show_deepseek_reviews,
    show_detail_panels,
    show_metric_table,
    show_rich_table,
)
from utils.helpers import get_stock_name

warnings.filterwarnings("ignore")


def main() -> None:
    args = parse_args()

    if not HAS_AK:
        console.print("[yellow]未安装 akshare，量比 / PE / PB / 股息率等维度将无法完整获取。[/yellow]")

    if args.refresh_code_list:
        refreshed = fetch_a_share_code_list(force_refresh=True)
        if refreshed is not None and not refreshed.empty:
            console.print(f"[green]已刷新本地股票列表缓存，共 {len(refreshed)} 只股票。[/green]")
        else:
            console.print("[yellow]未能刷新在线股票列表，将继续尝试使用已有缓存或兜底代码池。[/yellow]")

    if args.scope == "market":
        symbols = get_market_symbols(prelimit=args.market_prelimit)
        scan_desc = f"A股市场候选池 {len(symbols)} 只股票，目标拿到 {args.market_prelimit} 只有效分析结果"
    else:
        symbols = WATCHLIST
        scan_desc = f"自选池中的 {len(symbols)} 只股票"

    if not symbols:
        console.print("[bold red]没有可扫描的股票列表。[/bold red]")
        return

    console.print(f"\n[bold cyan]正在扫描 {scan_desc}...[/bold cyan]\n")

    results = []
    target_valid_results = args.market_prelimit if args.scope == "market" else len(symbols)
    scanned_count = 0
    enrich_limit = min(EVENT_ENRICH_TOP_N, max(args.top_n, args.detail_n, args.deepseek_top_n))
    estimated_event_steps = enrich_limit * 3
    total_steps = len(symbols) + estimated_event_steps + (args.deepseek_top_n if args.deepseek_review else 0)

    with build_total_progress() as progress:
        total_task = progress.add_task("总进度", total=max(total_steps, 1), stage="准备扫描")
        detail_task = progress.add_task("事件子进度", total=3, completed=0, stage="等待事件增强", visible=False)

        for symbol in symbols:
            scanned_count += 1
            if args.scope == "market":
                progress.update(
                    total_task,
                    stage=f"扫描中 已扫{scanned_count}/{len(symbols)} 有效{len(results)}/{target_valid_results}",
                )
                console.print(
                    f"[yellow](已扫{scanned_count}/{len(symbols)}，有效{len(results)}/{target_valid_results}) "
                    f"分析中：{symbol} {get_stock_name(symbol)}[/yellow]"
                )
            else:
                progress.update(total_task, stage=f"扫描中 {scanned_count}/{len(symbols)}")
                console.print(f"[yellow]({scanned_count}/{len(symbols)}) 分析中：{symbol} {get_stock_name(symbol)}[/yellow]")

            result = analyze_stock(symbol, force_refresh_kline=args.refresh_kline)
            progress.update(total_task, advance=1)

            if result:
                results.append(result)
                if not args.no_plot and args.scope == "watchlist":
                    plot_stock_chart(symbol, result)
                if args.scope == "market" and len(results) >= target_valid_results:
                    break
            else:
                console.print(f"[red]跳过 {symbol}：数据不足或分析失败[/red]")

            time.sleep(0.08 if args.scope == "market" else 0.15)

        if not results:
            progress.update(total_task, stage="未拿到有效结果", completed=progress.tasks[0].completed)
            console.print("[bold red]未获取到有效结果，请检查网络、股票代码或依赖环境。[/bold red]")
            return

        display_results = sorted(results, key=lambda x: x["综合得分"], reverse=True)

        actual_enrich_targets = min(enrich_limit, len(display_results))
        actual_enrich_steps = actual_enrich_targets * 3
        progress.update(
            total_task,
            total=max(scanned_count + actual_enrich_steps, 1),
            stage=f"事件增强 0/{actual_enrich_targets}",
        )

        display_results = enrich_results_with_events(
            display_results,
            limit=EVENT_ENRICH_TOP_N,
            progress=progress,
            task_id=total_task,
            detail_task_id=detail_task,
        )
        candidate_pool = build_candidate_pool(display_results)

        if args.mode == "buy":
            review_targets = candidate_pool[: args.top_n]
        else:
            review_targets = candidate_pool if candidate_pool else display_results[: args.top_n]

        review_target_count = min(args.deepseek_top_n, len(review_targets)) if args.deepseek_review else 0
        progress.update(
            total_task,
            total=max(scanned_count + actual_enrich_steps + review_target_count, 1),
            stage="结果整理中",
        )

        console.print("\n[bold green]扫描完成。[/bold green]\n")

        if args.mode == "buy":
            limited_candidates = candidate_pool[: args.top_n]
            if limited_candidates:
                title = "今日可买候选" if any(x["候选类型"] == "可买" for x in limited_candidates) else "今日观察候选"
                show_candidate_table(limited_candidates, title=title)
                console.print()
                show_detail_panels(limited_candidates, top_n=min(args.detail_n, len(limited_candidates)))
                if args.deepseek_review:
                    show_deepseek_reviews(
                        limited_candidates,
                        top_n=args.deepseek_top_n,
                        model=args.deepseek_model,
                        progress=progress,
                        task_id=total_task,
                    )
            else:
                console.print("[yellow]今天没有筛出满足条件的买入候选，建议继续观察。[/yellow]")
            progress.update(total_task, stage="已完成", completed=progress.tasks[0].total)
            console.print("[bold white on red]免责声明：本脚本仅供学习研究，不构成投资建议。[/bold white on red]")
            return

        limited_results = display_results[: args.top_n]
        show_rich_table(limited_results)
        console.print()
        show_metric_table(limited_results)
        if candidate_pool:
            console.print()
            show_candidate_table(candidate_pool[: min(args.top_n, len(candidate_pool))], title="今日候选池")

        df_show = pd.DataFrame(
            [
                {
                    "名称": r["名称"],
                    "现价": r["现价"],
                    "短线评分": r["短线评分"],
                    "短线建议": short_action_label(r["短线建议"]),
                    "长期评分": r["长期评分"],
                    "长期建议": short_action_label(r["长期建议"]),
                    "买点": r["短线买点区间"],
                    "止损点": r["止损点"],
                    "止盈1": r["止盈1"],
                    "综合建议": r["综合建议"],
                    "风险标签": r["风险标签"],
                }
                for r in limited_results
            ]
        ).fillna("-")

        print("\n" + "=" * 120)
        print(tabulate(df_show, headers="keys", tablefmt="github", showindex=False))
        print("=" * 120)

        console.print("\n[bold magenta]前5名详细理由：[/bold magenta]\n")
        show_detail_panels(limited_results, top_n=min(args.detail_n, len(limited_results)))
        if args.deepseek_review:
            show_deepseek_reviews(
                review_targets,
                top_n=args.deepseek_top_n,
                model=args.deepseek_model,
                progress=progress,
                task_id=total_task,
            )

        progress.update(total_task, stage="已完成", completed=progress.tasks[0].total)

        if not args.no_plot and args.scope == "watchlist":
            console.print(f"\n[bold cyan]图表已保存到目录：{OUTPUT_DIR}[/bold cyan]")
        console.print("[bold white on red]免责声明：本脚本仅供学习研究，不构成投资建议。[/bold white on red]")


if __name__ == "__main__":
    main()
