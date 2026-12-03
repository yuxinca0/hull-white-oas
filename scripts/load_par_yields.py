"""Step I.1 - Trade Date & Treasury Par Yields (command-line entry point).

Calls hwoas.marketdata.treasury to read the Treasury CSV, keep rows on or before T,
and extract the T-date curve, then writes:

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

from hwoas.marketdata.treasury import (
    extract_trade_date,
    filter_point_in_time,
    history_in_decimals,
    read_raw,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW = ROOT / "data" / "raw" / "daily-treasury-rates.csv"
DEFAULT_OUT = ROOT / "data"
DEFAULT_TRADE_DATE = "2026-11-23"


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
    history_in_decimals(hist).to_csv(hist_path, float_format="%.6f", date_format="%Y-%m-%d")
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
