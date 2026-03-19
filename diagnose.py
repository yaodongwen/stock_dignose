# -*- coding: utf-8 -*-
"""
增强版 A 股自选股技术分析脚本

注意：
- 本脚本仅供学习研究，不构成投资建议
- 三方数据接口可能随时变动
"""

from __future__ import annotations

import os
import time
import warnings
from datetime import datetime

import pandas as pd
from tabulate import tabulate

from app.cli import parse_args
from config import BACKTEST_RESULT_DIR, EVENT_ENRICH_TOP_N, OUTPUT_DIR, WATCHLIST
from data.fetch_spot import HAS_AK, fetch_a_share_code_list
from services.backtest import run_backtest
from services.event_enrichment import enrich_results_with_events
from services.market_context import get_market_context
from services.portfolio import (
    enrich_results_with_position_size,
    evaluate_current_holding,
    get_configured_holdings,
)
from services.screener import build_candidate_pool, get_market_symbols
from services.stock_analysis import analyze_stock
from services.watchlist_manager import append_buyables_to_watchlist, append_observes_to_watchlist
from ui.render import (
    build_total_progress,
    console,
    plot_stock_chart,
    short_action_label,
    show_candidate_table,
    show_deepseek_reviews,
    show_detail_panels,
    show_holdings_table,
    show_metric_table,
    show_rich_table,
)
from utils.helpers import get_stock_name

warnings.filterwarnings("ignore")


def _save_backtest_outputs(args, backtest_result: dict) -> str:
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(BACKTEST_RESULT_DIR, f"{args.scope}_{args.backtest_style}_{args.backtest_days}d_{run_id}")
    os.makedirs(run_dir, exist_ok=True)

    csv_targets = {
        "portfolio.csv": backtest_result.get("portfolio", pd.DataFrame()),
        "benchmark.csv": backtest_result.get("benchmark", pd.DataFrame()),
        "summary.csv": backtest_result.get("summary", pd.DataFrame()),
        "trades.csv": backtest_result.get("trades", pd.DataFrame()),
        "holdings.csv": backtest_result.get("holdings", pd.DataFrame()),
        "loss_attribution.csv": backtest_result.get("loss_attribution", pd.DataFrame()),
    }
    for filename, df in csv_targets.items():
        if isinstance(df, pd.DataFrame):
            df.to_csv(os.path.join(run_dir, filename), index=False, encoding="utf-8-sig")

    report_parts = [
        f"# 回测结果",
        "",
        f"- 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 范围：{args.scope}",
        f"- 策略：{args.backtest_style}",
        f"- 区间：过去{args.backtest_days}天",
        "",
        "## 说明",
        "",
        "- 无未来函数规则：买在信号日收盘，卖在卖出信号触发后的次日开盘。",
        "- 回测默认优先使用本地日线缓存，并对事件缓存只做增量补齐到昨天。",
        "- 回测仅使用截至昨天收盘的K线。",
        "",
    ]

    report_sections = [
        ("策略账户汇总", backtest_result.get("portfolio", pd.DataFrame())),
        ("基准指数对比", backtest_result.get("benchmark", pd.DataFrame())),
        ("个股策略明细", backtest_result.get("summary", pd.DataFrame())),
        ("亏损交易归因", backtest_result.get("loss_attribution", pd.DataFrame())),
        ("交易明细", backtest_result.get("trades", pd.DataFrame())),
        ("回测截止仍持仓", backtest_result.get("holdings", pd.DataFrame())),
    ]
    for title, df in report_sections:
        report_parts.extend([f"## {title}", ""])
        if isinstance(df, pd.DataFrame) and not df.empty:
            report_parts.append(tabulate(df, headers="keys", tablefmt="github", showindex=False))
        else:
            report_parts.append("无")
        report_parts.append("")

    report_parts.append("免责声明：回测仅供研究，不构成投资建议。")
    with open(os.path.join(run_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(report_parts))

    return run_dir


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

    if args.backtest:
        console.print(
            f"\n[bold cyan]开始回测：范围={args.scope}，策略={args.backtest_style}，区间=过去{args.backtest_days}天[/bold cyan]\n"
        )
        with build_total_progress() as progress:
            backtest_task = progress.add_task("回测进度", total=max(len(symbols), 1), stage="准备K线数据")

            def _on_backtest_progress(stage: str, completed: int, total: int) -> None:
                progress.update(
                    backtest_task,
                    total=max(total, 1),
                    completed=min(completed, max(total, 1)),
                    stage=stage,
                )

            backtest_result = run_backtest(
                symbols=symbols,
                style=args.backtest_style,
                days=args.backtest_days,
                force_refresh_kline=args.refresh_kline,
                progress_callback=_on_backtest_progress,
            )
            progress.update(backtest_task, completed=progress.tasks[0].total, stage="回测完成")
        console.print(
            "[cyan]无未来函数规则：买在信号日收盘，卖在卖出信号触发后的次日开盘。"
            " 回测默认优先使用本地日线缓存，并对事件缓存只做增量补齐到昨天。"
            " 回测仅使用截至昨天收盘的K线。"
            " 回测已按资金账户方式计算现金、持仓市值、手续费和印花税。[/cyan]\n"
        )
        output_dir = _save_backtest_outputs(args, backtest_result)
        console.print(f"[bold green]回测结果已保存到：[/bold green]{output_dir}")
        console.print("[dim]已生成 report.md、portfolio.csv、benchmark.csv、summary.csv、loss_attribution.csv、trades.csv、holdings.csv[/dim]")
        console.print("[bold white on red]免责声明：回测仅供研究，不构成投资建议。[/bold white on red]")
        return

    console.print(f"\n[bold cyan]正在扫描 {scan_desc}...[/bold cyan]\n")
    market_context = get_market_context()
    console.print(
        f"[cyan]市场环境：{market_context.get('状态', '未知')} | "
        f"中位涨跌幅 {market_context.get('中位涨跌幅', '-')}% | "
        f"上涨占比 {market_context.get('上涨占比', '-')}% | "
        f"{market_context.get('备注', '')}[/cyan]\n"
    )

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

            result = analyze_stock(symbol, force_refresh_kline=args.refresh_kline, market_context=market_context)
            progress.update(total_task, advance=1)

            if result:
                console.print(f"[dim]K线：{result.get('K线获取方式', '未知')}[/dim]")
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
        display_results = enrich_results_with_position_size(display_results)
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

        configured_holdings = get_configured_holdings()
        if configured_holdings:
            result_map = {item["代码"]: item for item in display_results}
            holding_reviews = []
            for holding in configured_holdings:
                symbol = holding["symbol"]
                holding_result = result_map.get(symbol)
                if holding_result is None:
                    holding_result = analyze_stock(symbol, force_refresh_kline=args.refresh_kline, market_context=market_context)
                    if holding_result is None:
                        continue
                    holding_result = enrich_results_with_position_size([holding_result])[0]
                    result_map[symbol] = holding_result
                holding_reviews.append(evaluate_current_holding(holding, holding_result))
            if holding_reviews:
                show_holdings_table(holding_reviews)
                console.print()

        if args.mode == "buy":
            limited_candidates = candidate_pool[: args.top_n]
            buyable_candidates = [item for item in candidate_pool if item.get("候选类型") == "可买"]
            observe_candidates = [item for item in candidate_pool if item.get("候选类型") == "可观察"]
            if args.append_buy_watchlist:
                if buyable_candidates:
                    updated = append_buyables_to_watchlist(
                        {item["代码"]: item["名称"] for item in buyable_candidates}
                    )
                    console.print(
                        f"[green]已将 {updated['added']} 只可买股票追加到自选列表，当前自选共 {updated['total']} 只。[/green]\n"
                    )
                else:
                    console.print("[yellow]本次没有筛出‘可买’股票，未追加到自选列表。[/yellow]\n")
            if args.append_observe_watchlist:
                if observe_candidates:
                    updated = append_observes_to_watchlist(
                        {item["代码"]: item["名称"] for item in observe_candidates}
                    )
                    console.print(
                        f"[green]已将 {updated['added']} 只可观察股票追加到自选列表，当前自选共 {updated['total']} 只。[/green]\n"
                    )
                else:
                    console.print("[yellow]本次没有筛出‘可观察’股票，未追加到自选列表。[/yellow]\n")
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
