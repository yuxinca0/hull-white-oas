"""Read config.yaml, the single place where run parameters such as the trade date are set.

TRADE_DATE is used by every module: curve time starts on it, and the names of the market data files contain it.
"""

from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


def load_config(path: Path) -> dict[str, Any]:
    """Load the YAML config and return it with trade_date as a pandas Timestamp."""
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}

    if "trade_date" not in cfg:
        raise ValueError(f"{Path(path).name} must set trade_date")
    cfg["trade_date"] = pd.Timestamp(str(cfg["trade_date"]))
    return cfg


def fill_path(template: str, trade_date: pd.Timestamp) -> str:
    """Fill {year} and {date} in a path template from the trade date.

    Example: "daily-treasury-rates-{year}.csv" -> "daily-treasury-rates-2026.csv"
    """
    return template.format(year=trade_date.year, date=trade_date.strftime("%Y-%m-%d"))


ROOT = Path(__file__).resolve().parents[2]
CONFIG = load_config(ROOT / "config.yaml")
TRADE_DATE: date = CONFIG["trade_date"].date()
