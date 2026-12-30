"""Read the MBS inputs of the trade date.

They live in private/mbs/ because the Bloomberg, PoolTalk and Freddie Mac terms do not allow publishing them:
    inputs.yaml                    security terms and prices, settlement, mortgage rate, Bloomberg OAS1 values
    fred_mortgage30us_*.csv        weekly PMMS 30-year mortgage rate
"""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd
import yaml

from hwoas.config import CONFIG, ROOT, TRADE_DATE
from hwoas.curve.bootstrap import bootstrap
from hwoas.curve.sofr_curve import formal_inputs, year
from hwoas.mbs.passthrough import Collateral
from hwoas.mbs.prepayment import BURNOUT_MONTHS, load_model, size_class
from hwoas.mbs.valuation import Market, Setup
from hwoas.model.calibration import MeanReversionFit, calibrate_mean_reversion, vcub_swaptions

PRIVATE = ROOT / "private" / "mbs"
INPUTS = PRIVATE / "inputs.yaml"
SETTINGS = CONFIG["mbs"]


def read_inputs() -> dict[str, Any]:
    if not INPUTS.exists():
        raise FileNotFoundError(f"{INPUTS} is missing: the MBS inputs are licensed and are not in the repository")
    return yaml.safe_load(INPUTS.read_text())


def monthly_mortgage_rates(until: date = TRADE_DATE) -> pd.Series:
    """Monthly averages of the weekly PMMS rate in percent, using only weeks published by `until`."""
    path = next(PRIVATE.glob("fred_mortgage30us_*.csv"))
    weekly = pd.read_csv(path, parse_dates=[0]).set_axis(["date", "rate"], axis=1)
    weekly = weekly[weekly["date"] <= pd.Timestamp(until)]
    return weekly.groupby(weekly["date"].dt.to_period("M"))["rate"].mean()


def collateral(row: dict[str, Any], size: int | None = None) -> Collateral:
    return Collateral(row["name"], row["coupon"], row["wac"], row["wam"], row["wala"],
                      size_class(row["loan_size"]) if size is None else size, row["price"])


def calibrate_mbs(curve: Any, expiries: tuple[str, ...] | None = None, tenors: tuple[int, ...] | None = None) -> MeanReversionFit:
    """One a and one sigma, least squares on ATM swaptions; by default the 2Y and 10Y tenors, expiries 6M to 10Y."""
    swaptions = vcub_swaptions(expiries or tuple(SETTINGS["expiries"]), tenors or tuple(SETTINGS["tenors"]))
    return calibrate_mean_reversion(curve, swaptions, sigma_by_expiry=False)


def load_setup() -> Setup:
    """The base case."""
    raw = read_inputs()
    ci = formal_inputs()
    curve = bootstrap(ci.instruments, ci.knots, ci.constraints, cutoff=ci.cutoff)
    fit = calibrate_mbs(curve)
    history = monthly_mortgage_rates().to_numpy()[-BURNOUT_MONTHS:]
    market = Market(year(raw["settle"]), year(raw["first_payment"]), raw["accrued_days"], raw["mortgage_rate"], history,
                    first_month=TRADE_DATE.month % 12)
    return Setup(curve, fit.a, float(fit.sigmas[0]), market, load_model(SETTINGS["period"], SETTINGS["lag"]),
                 collateral(raw["tba"]), collateral(raw["pool"]), n_paths=SETTINGS["paths"])


SEEDS = range(SETTINGS["randomizations"])
