"""Treasury Daily Par Yield Curve: read, keep point-in-time rows, extract the T-date curve.

These functions only read and validate data and return DataFrames. Writing output
files is left to the caller (see scripts/load_par_yields.py).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# Treasury column header -> (standard label, tenor in years).
# Month tenors use months / 12; this is the tenor label, not a day count.
TENORS: dict[str, tuple[str, float]] = {
    "1 Mo": ("1M", 1 / 12),
    "1.5 Month": ("1.5M", 1.5 / 12),
    "2 Mo": ("2M", 2 / 12),
    "3 Mo": ("3M", 3 / 12),
    "4 Mo": ("4M", 4 / 12),
    "6 Mo": ("6M", 6 / 12),
    "1 Yr": ("1Y", 1.0),
    "2 Yr": ("2Y", 2.0),
    "3 Yr": ("3Y", 3.0),
    "5 Yr": ("5Y", 5.0),
    "7 Yr": ("7Y", 7.0),
    "10 Yr": ("10Y", 10.0),
    "20 Yr": ("20Y", 20.0),
    "30 Yr": ("30Y", 30.0),
}


def read_raw(path: Path) -> pd.DataFrame:
    """Read the Treasury CSV and return a date-indexed frame of par yields in percent."""
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]

    missing = [c for c in TENORS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing tenor columns in {Path(path).name}: {missing}")

    df["Date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y")
    if df["Date"].duplicated().any():
        raise ValueError("Duplicate dates in raw file")

    df = df.set_index("Date").sort_index()[list(TENORS)]
    return df.apply(pd.to_numeric, errors="coerce")


def filter_point_in_time(df: pd.DataFrame, trade_date: pd.Timestamp) -> pd.DataFrame:
    """Keep only data published on or before T (no look-ahead)."""
    return df.loc[df.index <= trade_date]


def extract_trade_date(hist: pd.DataFrame, trade_date: pd.Timestamp) -> pd.DataFrame:
    """Return the T-date curve as one row per tenor, yields in decimals."""
    if trade_date not in hist.index:
        raise ValueError(f"No curve for trade date {trade_date.date()} (holiday or not downloaded?)")

    row = hist.loc[trade_date]
    if row.isna().any():
        raise ValueError(f"Missing yields on {trade_date.date()}: {list(row[row.isna()].index)}")

    curve = pd.DataFrame(
        {
            "tenor": [TENORS[c][0] for c in row.index],
            "tenor_years": [TENORS[c][1] for c in row.index],
            "par_yield": row.values / 100.0,  # percent -> decimal
        }
    )

    # Sanity checks: plausible level, tenors strictly increasing.
    if not curve["par_yield"].between(0.0, 0.20).all():
        raise ValueError("Par yield outside [0%, 20%] - check units")
    if not curve["tenor_years"].is_monotonic_increasing:
        raise ValueError("Tenors are not in increasing order")
    return curve


def history_in_decimals(hist: pd.DataFrame) -> pd.DataFrame:
    """Return the point-in-time history with standard tenor labels and decimal yields."""
    return (hist / 100.0).rename(columns={c: TENORS[c][0] for c in TENORS})
