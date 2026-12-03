"""Step I.1 - Trade Date & Treasury Par Yields (command-line entry point).

Calls hwoas.marketdata.treasury to read the Treasury CSV, keep rows on or before T,
and extract the T-date curve, then writes:

  data/processed/par_yields_<T>.csv               the T-date curve, one row per tenor
  data/processed/par_yields_history_to_<T>.csv    all rows up to T (for sigma estimation)
  data/processed/par_yields_<T>.meta.json         source file, checksum, run time

The trade date and paths come from config.yaml; flags override them for one run.

Usage:
  python scripts/load_par_yields.py
  python scripts/load_par_yields.py --trade-date 2026-11-20

The Treasury file is looked up by the trade date's year (see paths in config.yaml).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from hwoas.config import fill_path, load_config
from hwoas.marketdata.treasury import (
    extract_trade_date,
    filter_point_in_time,
    history_in_decimals,
    read_raw,
)

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml", help="Config file")
    parser.add_argument("--raw", type=Path, help="Treasury par yield CSV (overrides config)")
    parser.add_argument("--trade-date", help="Trade date T, YYYY-MM-DD (overrides config)")
    parser.add_argument("--out-dir", type=Path, help="Output folder (overrides config)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    trade_date = pd.Timestamp(args.trade_date) if args.trade_date else cfg["trade_date"]
    raw_path = args.raw or ROOT / fill_path(cfg["paths"]["treasury_raw"], trade_date)
    if not raw_path.exists():
        raise FileNotFoundError(
            f"No Treasury file for {trade_date.year}: expected {raw_path}. "
            "Download that year's Daily Treasury Par Yield Curve Rates from treasury.gov."
        )
    out_dir = args.out_dir or ROOT / cfg["paths"]["output_dir"]

    tag = trade_date.strftime("%Y-%m-%d")
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = read_raw(raw_path)
    hist = filter_point_in_time(raw, trade_date)
    curve = extract_trade_date(hist, trade_date)

    curve_path = out_dir / f"par_yields_{tag}.csv"
    hist_path = out_dir / f"par_yields_history_to_{tag}.csv"
    meta_path = out_dir / f"par_yields_{tag}.meta.json"

    curve.to_csv(curve_path, index=False, float_format="%.6f")
    history_in_decimals(hist).to_csv(hist_path, float_format="%.6f", date_format="%Y-%m-%d")
    meta = {
        "trade_date": tag,
        "source": "U.S. Treasury, Daily Treasury Par Yield Curve Rates (treasury.gov)",
        "raw_file": raw_path.name,
        "raw_sha256": sha256(raw_path),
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
    print(f"Saved {curve_path.name}, {hist_path.name}, {meta_path.name} in {out_dir}")


if __name__ == "__main__":
    main()
