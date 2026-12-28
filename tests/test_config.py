"""The trade date is set in config.yaml only; the other dates follow from it."""

import ast
from datetime import date

import pandas as pd

from hwoas.config import CONFIG, ROOT, TRADE_DATE, load_config
from hwoas.curve.sofr_curve import CUTOFF_DATE, FOMC_UNTIL


def test_trade_date_read_as_timestamp(tmp_path):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text("trade_date: 2025-03-14\npaths: {}\n")
    cfg = load_config(cfg_file)
    assert cfg["trade_date"] == pd.Timestamp("2025-03-14")


def test_curve_dates_follow_from_the_trade_date():
    """2026-11-23: accrual end of the 3Y swap and payment date of the 1Y swap, as on Bloomberg."""
    assert TRADE_DATE == CONFIG["trade_date"].date()
    if TRADE_DATE == date(2026, 11, 23):
        assert (CUTOFF_DATE, FOMC_UNTIL) == (date(2029, 11, 26), date(2027, 11, 30))


def test_trade_date_is_not_repeated_in_the_code():
    """No string or date(...) in src/ and scripts/ holds the trade date; docstrings may name the date of the results."""
    found = []
    for path in [*(ROOT / "src").rglob("*.py"), *(ROOT / "scripts").rglob("*.py")]:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        docs = {id(n.body[0].value) for n in ast.walk(tree) if isinstance(n, ast.Module | ast.ClassDef | ast.FunctionDef)
                and n.body and isinstance(n.body[0], ast.Expr)}
        for n in ast.walk(tree):
            text = isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs and str(TRADE_DATE) in n.value
            call = isinstance(n, ast.Call) and [getattr(a, "value", None) for a in n.args] == [*TRADE_DATE.timetuple()[:3]]
            if text or call:
                found.append(f"{path.name}:{n.lineno}")
    assert found == []
