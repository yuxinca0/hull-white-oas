from pathlib import Path

import pandas as pd

from hwoas.config import load_config

REPO_CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"


def test_repo_config_trade_date():
    cfg = load_config(REPO_CONFIG)
    assert cfg["trade_date"] == pd.Timestamp("2026-11-23")
    assert "treasury_raw" in cfg["paths"]
