"""Build the SOFR curve inputs (instruments, knots, constraints) from the Bloomberg data.

Three set-ups share the same solver:

formal      : the curve used for pricing. SOFR OIS par swaps only. Short-end knots at the days
              FOMC rate decisions take effect, one OIS quote per segment (SHORT_OIS), no further
              assumptions. Swap knots after that; cubic spline beyond the 3Y knot.
futures     : comparison only. FixedIncome lecture notes, chapter 12: SR3 futures at the short
              end, same knots; the first segment is fixed at the latest SOFR fixing; an equal-step
              assumption closes each futures quarter that holds two unknown segments.
replication : knots at each instrument's last date, TR linear everywhere
              (Bloomberg ICVS "Step Forward (Cont)"); used to check the implementation.

Curve time: years from the trade date (config.yaml), ACT/365.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from hwoas.config import CONFIG, TRADE_DATE
from hwoas.curve.instruments import LinearConstraint, OISSwap, SOFRFuture, equal_step, fixed_forward
from hwoas.dates import act360, act365, add_business_days, swap_schedule
from hwoas.marketdata import sofr as md

SPOT_LAG = 2      # swaps start T+2 business days
PAY_DELAY = 2     # business days from accrual end to payment


def year(d: date, settle: date = TRADE_DATE) -> float:
    return act365(settle, d)


@dataclass
class CurveInputs:
    instruments: list[SOFRFuture | OISSwap]
    knots: np.ndarray
    knot_dates: list[date]
    knot_labels: list[str]
    constraints: list[LinearConstraint]
    cutoff: float | None


def realized_growth(fixings: pd.DataFrame, start: date, end: date) -> float:
    """Compounded growth prod(1 + r_i d_i / 360) of the published fixings on [start, end)."""
    g = 1.0
    covered = 0
    for d, r, n in fixings.itertuples(index=False):
        if start <= d < end:
            g *= 1.0 + r * n / 360.0
            covered += n
    if covered != (end - start).days:
        raise ValueError(f"fixings cover {covered} days, need {(end - start).days}")
    return g


def futures(version: str = "futures_ois", settle: date = TRADE_DATE,
            price: str = "settlement_price") -> list[SOFRFuture]:
    """The four SR3 contracts Sep26-Jun27, quoted as 100 - price - convexity.

    price : "settlement_price" or "bid_price" (column of the SR3 file).

    Convexity adjustments are those implied by Bloomberg's member rates
    (100 - settlement - Bloomberg rate); the contract already fixing has none.
    """
    members = md.read_members(version).set_index("ticker")
    sr3 = md.read_sr3()
    fixings = md.read_fixings()
    out = []
    for bbg, tk in md.FUTURES_TICKERS.items():
        row = sr3.set_index("ticker").loc[tk]
        s, e = row["ref_start"], row["ref_end"]
        settlement_rate = (100.0 - row["settlement_price"]) / 100.0
        futures_rate = (100.0 - row[price]) / 100.0
        if s < settle:
            conv, growth = 0.0, realized_growth(fixings, s, settle)
        else:
            conv, growth = settlement_rate - members.loc[bbg, "mid"], 1.0
        out.append(SOFRFuture(label=row["contract"], start=year(s, settle), end=year(e, settle),
                              accrual=act360(s, e), quote=futures_rate - conv, realized_growth=growth,
                              end_date=e, convexity=conv))
    return out


def swaps(version: str, settle: date = TRADE_DATE) -> list[OISSwap]:
    """SOFR OIS par swaps at mid, with Bloomberg's schedule conventions."""
    members = md.read_members(version)
    effective = add_business_days(settle, SPOT_LAG)
    out = []
    for m in members[members["kind"] == "swap"].itertuples():
        periods = swap_schedule(effective, m.term, m.unit, PAY_DELAY)
        s, e, p = zip(*periods)
        label = {"WK": "W", "MO": "M", "YR": "Y"}[m.unit]
        label = "1Y" if (m.term, m.unit) == (12, "MO") else f"{m.term}{label}"
        out.append(OISSwap(label=label, starts=[year(d, settle) for d in s], ends=[year(d, settle) for d in e],
                           pays=[year(d, settle) for d in p], taus=[act360(a, b) for a, b in zip(s, e)],
                           quote=m.mid, end_date=e[-1]))
    return out


def replication_inputs(version: str) -> CurveInputs:
    """Bloomberg set-up: one knot at each instrument's last date, TR linear everywhere."""
    instr = (futures(version) if version == "futures_ois" else []) + swaps(version)
    dates = [i.end_date for i in instr]
    return CurveInputs(instr, np.array([year(d) for d in dates]), dates,
                       [i.label for i in instr], [], None)


def fomc_effective_dates(after: date, until: date) -> list[date]:
    """Days FOMC decisions take effect (decision day + 1) in (after, until]."""
    eff = [d + timedelta(days=1) for d in md.read_fomc(policy_only=True)]
    return [d for d in eff if after < d <= until]


def last_fixing_forward() -> float:
    """Latest published SOFR (ACT/360, one day) as a continuous ACT/365 forward."""
    fx = md.read_fixings().iloc[-1]
    return 365.0 * np.log1p(fx["rate"] / 360.0)


def _last_period(months: int) -> tuple[date, date, date]:
    """Accrual start, accrual end and payment date of the last period of a swap traded on the trade date."""
    return swap_schedule(add_business_days(TRADE_DATE, SPOT_LAG), months, "MO", PAY_DELAY)[-1]


CUTOFF_DATE = _last_period(round(12 * CONFIG["curve"]["cutoff_years"]))[1]   # linear in TR up to this swap knot, cubic spline beyond
FOMC_UNTIL = _last_period(12)[2]                                             # FOMC knots cover the swaps up to 1Y

# One quote per FOMC segment, in segment order.
SHORT_OIS = ("2W", "2M", "4M", "5M", "6M", "8M", "10M", "1Y")


def _fomc_then_swap_knots(long_swaps: list[OISSwap]) -> tuple[list[date], list[str]]:
    """Knot dates and labels: FOMC effective days up to FOMC_UNTIL, then swap last accrual dates."""
    fomc = fomc_effective_dates(TRADE_DATE, FOMC_UNTIL)
    dates = fomc + [s.end_date for s in long_swaps]
    return dates, [f"FOMC {d:%m/%d/%y}" for d in fomc] + [s.label for s in long_swaps]


def formal_inputs(short: tuple[str, ...] = SHORT_OIS) -> CurveInputs:
    """Formal curve: SOFR OIS par swaps from Bloomberg's default S490 members.

    Knots: days FOMC decisions take effect, from 12/10/2026 to 11/18/2027 (8), then the last
    accrual date of each swap from 18M to 50Y (17).
    Equations: the 8 swaps in `short` and the 17 swaps from 18M to 50Y; no constraints.
    """
    ois = {s.label: s for s in swaps("ois")}
    long_sw = [s for s in ois.values() if s.end_date > FOMC_UNTIL]
    dates, labels = _fomc_then_swap_knots(long_sw)
    return CurveInputs([ois[k] for k in short] + long_sw, np.array([year(d) for d in dates]), dates, labels,
                       [], year(CUTOFF_DATE))


def held_out_swaps(short: tuple[str, ...] = SHORT_OIS) -> list[OISSwap]:
    """The OIS quotes up to 1Y that `formal_inputs(short)` does not use."""
    return [s for s in swaps("ois") if s.end_date <= FOMC_UNTIL and s.label not in short]


def futures_inputs(price: str = "settlement_price", drop: tuple[str, ...] = ("11M",)) -> CurveInputs:
    """Comparison curve with SR3 futures at the short end, FixedIncome lecture notes chapter 12.

    Same knots as the formal curve.
    Equations: 4 futures, the swaps from 1Y not in `drop`, and three assumptions:
      - first segment (today to 12/10/2026) fixed at the latest SOFR fixing;
      - equal forward steps across the Mar27 contract (segments from 1/28, 3/18, 4/29);
      - equal forward steps across the Jun27 contract (segments from 4/29, 6/10, 7/29).
    The October 2027 meeting takes no policy decision, so 9/16-11/18/2027 is one segment;
    11M and 1Y both fall in it and cannot both be fitted, hence the default drop of 11M.
    """
    sw = [s for s in swaps("futures_ois") if s.label not in drop]
    dates, labels = _fomc_then_swap_knots([s for s in sw if s.end_date > FOMC_UNTIL])
    knots = np.array([year(d) for d in dates])
    t = knots
    constraints = [
        fixed_forward("first segment = latest SOFR", 0.0, t[0], last_fixing_forward()),
        equal_step("equal steps, Mar27 contract", t[1], t[2], t[3], t[4]),
        equal_step("equal steps, Jun27 contract", t[3], t[4], t[5], t[6]),
    ]
    return CurveInputs(futures("futures_ois", price=price) + sw, knots, dates, labels,
                       constraints, year(CUTOFF_DATE))
