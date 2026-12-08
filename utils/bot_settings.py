"""Runtime settings for the autonomous bot, editable from the dashboard.

The bot runs in its own process, so values kept only in ``config.py`` need a
restart to change. This module persists overrides to a small JSON file that
the bot reads on each scan, letting the dashboard apply new limits live.
"""

from __future__ import annotations

import json
from pathlib import Path

from config import (
    MAX_TRADE_VALUE_CASH,
    MAX_PORTFOLIO_VALUE_CASH,
    MAX_STOCK_EXPOSURE_PCT,
    MAX_SECTOR_EXPOSURE_PCT,
    BROKER_FOR_CHARGES,
    MIN_NET_EDGE_PCT,
    MIN_NET_REWARD_RISK,
)

SETTINGS_FILE = Path("memory/bot_settings.json")

DEFAULTS = {
    "max_trade_value_cash": float(MAX_TRADE_VALUE_CASH),
    "max_portfolio_value_cash": float(MAX_PORTFOLIO_VALUE_CASH),
    "max_stock_exposure_pct": float(MAX_STOCK_EXPOSURE_PCT),
    "max_sector_exposure_pct": float(MAX_SECTOR_EXPOSURE_PCT),
    "broker_for_charges": str(BROKER_FOR_CHARGES),
    "min_net_edge_pct": float(MIN_NET_EDGE_PCT),
    "min_net_reward_risk": float(MIN_NET_REWARD_RISK),
}


def load_settings() -> dict:
    """Return defaults overlaid with any saved overrides."""
    data = dict(DEFAULTS)
    try:
        with open(SETTINGS_FILE, "r", encoding="utf-8") as handle:
            stored = json.load(handle)
        if isinstance(stored, dict):
            for key, default in DEFAULTS.items():
                if key in stored:
                    try:
                        data[key] = type(default)(stored[key])
                    except (TypeError, ValueError):
                        pass
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        pass
    return data


def save_settings(**updates) -> dict:
    """Persist a partial update and return the merged settings."""
    data = load_settings()
    for key, value in updates.items():
        if key in DEFAULTS:
            data[key] = type(DEFAULTS[key])(value)
    SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    temp = SETTINGS_FILE.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temp.replace(SETTINGS_FILE)
    return data


def get(key: str):
    return load_settings()[key]
