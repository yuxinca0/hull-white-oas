"""Build the SOFR curve inputs (instruments, knots, constraints) from the Bloomberg data.

Two set-ups share the same instruments and solver:

replication : knots at each instrument's last date, TR linear everywhere
              (Bloomberg ICVS "Step Forward (Cont)"); used to check the implementation.
formal      : FixedIncome lecture notes, chapter 12. Short-end knots at the days FOMC
              rate decisions take effect; the first segment is fixed at the latest SOFR
              fixing; an equal-step assumption closes each futures quarter that holds two
              unknown segments. Swap knots after that; cubic spline beyond the 3Y knot.

Curve time: years from the settle (trade) date, ACT/365.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

from hwoas.curve.instruments import OISSwap, SOFRFuture, equal_step, fixed_forward
from hwoas.dates import act360, act365, add_business_days, swap_schedule
from hwoas.marketdata import sofr as md

SETTLE = date(2026, 11, 23)
SPOT_LAG = 2      # swaps start T+2 business days
PAY_DELAY = 2     # business days from accrual end to payment


def year(d: date, settle: date = SETTLE) -> float:
    return act365(settle, d)


@dataclass
class CurveInputs:
    instruments: list
    knots: np.ndarray
    knot_dates: list
    knot_labels: list
    constraints: list
    cutoff: float | None


def realized_growth(fixings, start: date, end: date) -> float:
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


def futures(version: str = "futures_ois", settle: date = SETTLE) -> list[SOFRFuture]:
    """The four SR3 contracts used in the curve, quoted as 100 - price - convexity.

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
        futures_rate = (100.0 - row["settlement_price"]) / 100.0
        if s < settle:
            conv, growth = 0.0, realized_growth(fixings, s, settle)
        else:
            conv, growth = futures_rate - members.loc[bbg, "mid"], 1.0
        out.append(SOFRFuture(label=row["contract"], start=year(s, settle), end=year(e, settle),
                              accrual=act360(s, e), quote=futures_rate - conv, realized_growth=growth))
        out[-1].end_date = e
        out[-1].convexity = conv
    return out


def swaps(version: str, settle: date = SETTLE) -> list[OISSwap]:
    """SOFR OIS par swaps at mid, with Bloomberg's schedule conventions."""
    members = md.read_members(version)
    effective = add_business_days(settle, SPOT_LAG)
    out = []
    for m in members[members["kind"] == "swap"].itertuples():
        periods = swap_schedule(effective, m.term, m.unit, PAY_DELAY)
        s, e, p = zip(*periods)
        label = {"WK": "W", "MO": "M", "YR": "Y"}[m.unit]
        label = "1Y" if (m.term, m.unit) == (12, "MO") else f"{m.term}{label}"
        sw = OISSwap(label=label, starts=[year(d, settle) for d in s], ends=[year(d, settle) for d in e],
                     pays=[year(d, settle) for d in p], taus=[act360(a, b) for a, b in zip(s, e)],
                     quote=m.mid)
        sw.end_date = e[-1]
        out.append(sw)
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


CUTOFF_DATE = date(2029, 11, 26)   # 3Y swap knot: linear in TR up to here, cubic spline beyond
FOMC_UNTIL = date(2027, 11, 30)    # FOMC knots cover the futures and the 1Y swap


def formal_inputs(drop: tuple[str, ...] = ("11M",)) -> CurveInputs:
    """Formal curve, FixedIncome lecture notes chapter 12, on the futures + OIS members.

    Knots: days FOMC decisions take effect, from 12/10/2026 to 11/18/2027, then the last
    accrual date of each swap after that.
    Equations: 4 futures, the swaps not in `drop`, and three assumptions:
      - first segment (today to 12/10/2026) fixed at the latest SOFR fixing;
      - equal forward steps across the Mar27 contract (segments from 1/28, 3/18, 4/29);
      - equal forward steps across the Jun27 contract (segments from 4/29, 6/10, 7/29).
    The October 2027 meeting takes no policy decision, so 9/16-11/18/2027 is one segment;
    11M and 1Y both fall in it and cannot both be fitted, hence the default drop of 11M.
    """
    fut = futures("futures_ois")
    sw = [s for s in swaps("futures_ois") if s.label not in drop]
    fomc = fomc_effective_dates(SETTLE, FOMC_UNTIL)
    long_sw = [s for s in sw if s.end_date > FOMC_UNTIL]   # 1Y is fitted by the last FOMC segment
    knot_dates = fomc + [s.end_date for s in long_sw]
    labels = [f"FOMC {d:%m/%d/%y}" for d in fomc] + [s.label for s in long_sw]
    t = [year(d) for d in fomc]
    constraints = [
        fixed_forward("first segment = latest SOFR", 0.0, t[0], last_fixing_forward()),
        equal_step("equal steps, Mar27 contract", t[1], t[2], t[3], t[4]),
        equal_step("equal steps, Jun27 contract", t[3], t[4], t[5], t[6]),
    ]
    return CurveInputs(fut + sw, np.array([year(d) for d in knot_dates]), knot_dates, labels,
                       constraints, year(CUTOFF_DATE))
