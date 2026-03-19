# -*- coding: utf-8 -*-
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict

from config import STOCK_MAP, WATCHLIST


CONFIG_FILE = Path(__file__).resolve().parents[1] / "config.py"


def _format_stock_map(stock_map: Dict[str, str]) -> str:
    lines = ["STOCK_MAP = {"]
    for symbol, name in sorted(stock_map.items(), key=lambda item: item[0]):
        lines.append(f'    "{symbol}": "{name}",')
    lines.append("}")
    return "\n".join(lines)


def _format_watchlist(watchlist: list[str]) -> str:
    lines = ["WATCHLIST = ["]
    for symbol in watchlist:
        lines.append(f'    "{symbol}",')
    lines.append("]")
    return "\n".join(lines)


def append_buyables_to_watchlist(symbol_name_map: Dict[str, str]) -> Dict[str, int]:
    if not symbol_name_map:
        return {"added": 0, "total": len(WATCHLIST)}

    current_map = dict(STOCK_MAP)
    current_watchlist = list(WATCHLIST)

    added = 0
    for symbol, name in symbol_name_map.items():
        symbol = str(symbol).strip()
        if not symbol:
            continue
        current_map[symbol] = str(name).strip() or symbol
        if symbol not in current_watchlist:
            current_watchlist.append(symbol)
            added += 1

    config_text = CONFIG_FILE.read_text(encoding="utf-8")
    new_stock_map_block = _format_stock_map(current_map)
    new_watchlist_block = _format_watchlist(current_watchlist)

    config_text = re.sub(
        r"STOCK_MAP = \{.*?^\}",
        new_stock_map_block,
        config_text,
        flags=re.S | re.M,
    )
    config_text = re.sub(
        r"WATCHLIST = \[.*?^\]",
        new_watchlist_block,
        config_text,
        flags=re.S | re.M,
    )

    CONFIG_FILE.write_text(config_text, encoding="utf-8")
    return {"added": added, "total": len(current_watchlist)}


def append_observes_to_watchlist(symbol_name_map: Dict[str, str]) -> Dict[str, int]:
    return append_buyables_to_watchlist(symbol_name_map)
