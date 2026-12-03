"""Step I.1 - Trade Date & Treasury Par Yields.

Read the Treasury "Daily Treasury Par Yield Curve Rates" CSV downloaded from
treasury.gov, keep only rows on or before the trade date T (point-in-time,
no look-ahead), and save:

  data/par_yields_<T>.csv               the T-date curve, one row per tenor
  data/par_yields_history_to_<T>.csv    all rows up to T (for sigma estimation)
  data/par_yields_<T>.meta.json         source file, checksum, run time

Usage:
  python scripts/load_par_yields.py
  python scripts/load_par_yields.py --raw data/raw/daily-treasury-rates.csv --trade-date 2026-11-23
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW = ROOT / "data" / "raw" / "daily-treasury-rates.csv"
DEFAULT_OUT = ROOT / "data"
DEFAULT_TRADE_DATE = "2026-11-23"

# Treasury column header -> (standard label, tenor in years).
# Month tenors use months / 12; this is the tenor label, not a day count.
TENORS = {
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
    """Read the Treasury CSV and return a date-indexed frame in percent."""
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]

    missing = [c for c in TENORS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing tenor columns in {path.name}: {missing}")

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

    # Sanity checks: positive, plausible level, tenors strictly increasing.
    if not curve["par_yield"].between(0.0, 0.20).all():
        raise ValueError("Par yield outside [0%, 20%] - check units")
    if not curve["tenor_years"].is_monotonic_increasing:
        raise ValueError("Tenors are not in increasing order")
    return curve


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW, help="Treasury par yield CSV")
    parser.add_argument("--trade-date", default=DEFAULT_TRADE_DATE, help="Trade date T, YYYY-MM-DD")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    trade_date = pd.Timestamp(args.trade_date)
    tag = trade_date.strftime("%Y-%m-%d")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    raw = read_raw(args.raw)
    hist = filter_point_in_time(raw, trade_date)
    curve = extract_trade_date(hist, trade_date)

    curve_path = args.out_dir / f"par_yields_{tag}.csv"
    hist_path = args.out_dir / f"par_yields_history_to_{tag}.csv"
    meta_path = args.out_dir / f"par_yields_{tag}.meta.json"

    curve.to_csv(curve_path, index=False, float_format="%.6f")
    (hist / 100.0).rename(columns={c: TENORS[c][0] for c in TENORS}).to_csv(
        hist_path, float_format="%.6f", date_format="%Y-%m-%d"
    )
    meta = {
        "trade_date": tag,
        "source": "U.S. Treasury, Daily Treasury Par Yield Curve Rates (treasury.gov)",
        "raw_file": args.raw.name,
        "raw_sha256": sha256(args.raw),
        "raw_date_range": [raw.index.min().strftime("%Y-%m-%d"), raw.index.max().strftime("%Y-%m-%d")],
        "rows_after_T_dropped": int((raw.index > trade_date).sum()),
        "history_rows_kept": int(len(hist)),
        "units": "decimal, bond-equivalent (semiannual) par yields",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    meta_path.write_text(json.dumps(meta, indent=2))

    print(f"Trade date T = {tag}")
    print(f"Raw rows {len(raw)}, kept {len(hist)} (<= T), dropped {meta['rows_after_T_dropped']} after T")
    print(curve.to_string(index=False, formatters={"tenor_years": "{:.4f}".format, "par_yield": "{:.4%}".format}))
    print(f"Saved {curve_path.relative_to(ROOT)}, {hist_path.relative_to(ROOT)}, {meta_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
