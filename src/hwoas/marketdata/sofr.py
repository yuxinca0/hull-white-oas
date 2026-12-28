"""Read the Bloomberg SOFR curve inputs (S490) and the FOMC calendar.

All rates are returned in decimals. File layouts are described in data/DATA_SOURCES.md.
"""

from __future__ import annotations

from datetime import date

import openpyxl
import pandas as pd

from hwoas.config import ROOT, TRADE_DATE
from hwoas.dates import subtract_business_days

RAW = ROOT / "data" / "raw"
BLOOMBERG = RAW / "bloomberg"

MEMBERS = {
    "futures_ois": BLOOMBERG / f"s490_members_futures_ois_{TRADE_DATE}.xlsx",   # version B
    "ois": BLOOMBERG / f"s490_members_ois_default_{TRADE_DATE}.xlsx",          # version A
}
STRIPPED = {
    "futures_ois": BLOOMBERG / f"icvs_s490_stripped_futures_ois_{TRADE_DATE}.csv",
    "ois": BLOOMBERG / f"icvs_s490_stripped_ois_default_{TRADE_DATE}.csv",
}
# from the start of the Sep26 contract to the last fixing published by the trade date
FIXINGS = BLOOMBERG / f"sofr_fixings_2026-09-16_{subtract_business_days(TRADE_DATE, 1)}.csv"
SR3 = BLOOMBERG / f"sr3_settlements_{TRADE_DATE}.csv"
SWPM_1Y = BLOOMBERG / f"swpm_1y_cashflows_{TRADE_DATE}.csv"
FOMC = RAW / "fed" / "fomc_decisions.csv"

# Bloomberg member ticker -> SR3 ticker used in the settlement file
FUTURES_TICKERS = {"SFRU26": "SFRU6", "SFRZ26": "SFRZ6", "SFRH27": "SFRH7", "SFRM27": "SFRM7"}


def read_members(version: str) -> pd.DataFrame:
    """S490 member table: one row per instrument with bid, ask and mid (decimals).

    Columns: term, unit, ticker, kind ('futures' or 'swap'), bid, ask, mid.
    For futures, 'term' is the end of the reference period (yyyymmdd) and the rates are
    Bloomberg's convexity-adjusted forward rates (for a contract already fixing: the
    forward for the rest of the period).
    """
    ws = openpyxl.load_workbook(MEMBERS[version], data_only=True).active
    rows = list(ws.iter_rows(values_only=True))
    head = rows[0]
    df = pd.DataFrame(rows[1:], columns=head)
    out = pd.DataFrame({
        "term": df["Term"].astype(int),
        "unit": df["Unit"],
        "ticker": df["Ticker"],
        "kind": df["Rate Type"].map({"Contiguous Futures": "futures", "Swap Rates": "swap"}),
        "bid": df["Bid"].astype(float) / 100,
        "ask": df["Ask"].astype(float) / 100,
    })
    if out["kind"].isna().any():
        raise ValueError("unknown Rate Type in member table")
    out["mid"] = 0.5 * (out["bid"] + out["ask"])
    return out


def read_fixings() -> pd.DataFrame:
    """Published SOFR fixings: date, rate (decimal), day_weight (calendar days it covers)."""
    df = pd.read_csv(FIXINGS, parse_dates=["date"])
    return pd.DataFrame({"date": df["date"].dt.date, "rate": df["sofr_pct"] / 100, "days": df["day_weight"]})


def read_sr3() -> pd.DataFrame:
    """SR3 settlement prices with reference periods (dates as datetime.date)."""
    df = pd.read_csv(SR3)
    for c in ("ref_start", "ref_end"):
        df[c] = pd.to_datetime(df[c]).dt.date
    df["used_in_curve"] = df["used_in_curve"] == "yes"
    return df


def read_stripped(version: str) -> pd.DataFrame:
    """Bloomberg's stripped curve: date, instrument, market rate, zero rate (decimals), discount."""
    df = pd.read_csv(STRIPPED[version])
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["market_rate"] = df.pop("market_rate_pct") / 100
    df["zero_rate"] = df.pop("zero_rate_pct") / 100
    return df


def read_fomc(policy_only: bool = True) -> list[date]:
    """FOMC decision dates (a rate change takes effect the next day)."""
    df = pd.read_csv(FOMC)
    if policy_only:
        df = df[df["policy_decision"] == "yes"]
    return [d.date() for d in pd.to_datetime(df["decision_date"])]
