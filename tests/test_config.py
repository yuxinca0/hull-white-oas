from pathlib import Path

import pandas as pd
import pytest

from hwoas.config import load_config

REPO_CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"


def test_repo_config_trade_date():
    cfg = load_config(REPO_CONFIG)
    assert cfg["trade_date"] == pd.Timestamp("2026-11-23")
    assert "treasury_raw" in cfg["paths"]


def test_missing_trade_date_raises(tmp_path):
    bad = tmp_path / "config.yaml"
    bad.write_text("paths: {}\n")
    with pytest.raises(ValueError, match="trade_date"):
        load_config(bad)
