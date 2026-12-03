import pandas as pd

from hwoas.config import load_config


def test_trade_date_read_as_timestamp(tmp_path):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text("trade_date: 2025-03-14\npaths: {}\n")
    cfg = load_config(cfg_file)
    assert cfg["trade_date"] == pd.Timestamp("2025-03-14")
