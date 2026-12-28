"""Swaption volatilities: Bloomberg VCUB, USD SOFR, ATM, normal (bp), on the trade date."""

from __future__ import annotations

import numpy as np
import pandas as pd

from hwoas.config import TRADE_DATE
from hwoas.marketdata.sofr import BLOOMBERG

VCUB = BLOOMBERG / f"vcub_usd_sofr_atm_normal_{TRADE_DATE}.csv"


def label_months(label: str) -> int:
    """'9M' -> 9, '2Y' -> 24."""
    n, unit = int(label[:-1]), label[-1]
    return n if unit == "M" else 12 * n


def _years(label: str) -> float:
    return label_months(label) / 12.0


def read_vcub() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (expiries in years, tenors in years, normal vols in decimals [expiry x tenor])."""
    df = pd.read_csv(VCUB)
    expiries = np.array([_years(e) for e in df["expiry"]])
    tenors = np.array([_years(c) for c in df.columns[1:]])
    return expiries, tenors, df.iloc[:, 1:].to_numpy(dtype=float) / 1e4


def atm_normal_vol(expiry: float, tenor: float) -> float:
    """Bilinear interpolation in (expiry, tenor) years; flat outside the grid.

    Tenors below 1Y (the shortest VCUB column) take the 1Y value.
    """
    E, T, V = read_vcub()
    e = float(np.clip(expiry, E[0], E[-1]))
    t = float(np.clip(tenor, T[0], T[-1]))
    i = min(max(np.searchsorted(E, e) - 1, 0), len(E) - 2)
    j = min(max(np.searchsorted(T, t) - 1, 0), len(T) - 2)
    we = (e - E[i]) / (E[i + 1] - E[i])
    wt = (t - T[j]) / (T[j + 1] - T[j])
    return float((1 - we) * (1 - wt) * V[i, j] + we * (1 - wt) * V[i + 1, j]
                 + (1 - we) * wt * V[i, j + 1] + we * wt * V[i + 1, j + 1])
