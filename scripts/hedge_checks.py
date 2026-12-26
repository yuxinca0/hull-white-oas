"""Checks of the duration and of the swap hedge of FHLB 5 09/28/29 (data of 2026-11-23, BVAL mid, OAS held fixed).

Stages and outputs (results/):
  duration      duration_checks.csv      effective duration under other bump sizes, curves bumped, volatility rules, a and sigma
  backtest      duration_backtest.csv    daily BVAL price changes of six bonds, 10/30 to 11/23/2026, against the changes predicted
                                         by the model and by the same bond without the call
  curve_moves   hedge_curve_moves.csv    hedged P&L under every 1-, 5- and 21-day change of the Treasury curve in 2026, by hedge
                hedge_buckets.csv        price change of the bond, of the three swaps and of both per OIS quote (+1 bp each)
  rebalancing   hedge_rebalancing.csv    21-day P&L when the swaps are reset every 1, 5, 10 or 21 days
  overlay       hedge_overlay.csv        hedge with receiver swaptions that also match the vega

Definitions:
- prices by quadrature over the notice dates (pricing/quadrature.py, 201 nodes); a and sigma of the production calibration.
- curve moves: changes of the Treasury par yields at 1M, 3M, 6M, 1Y, 2Y, 3Y and 5Y, applied to the SOFR zero rates (linear in
  between, flat outside). They stand in for SOFR changes, for which there is no history in the data. Only dates up to T are used.
- P&L: USD for USD 10 million face; instantaneous moves, so no carry, no passage of time and no change of the OAS or sigma.
- hedges: pay-fixed annual par swaps. "1Y+2Y+3Y" matches the three key-rate DV01s; one swap alone matches the total DV01;
  "3Y, yield to maturity" matches the modified duration to maturity and "3Y, yield to first call" the one to the first call.
- backtest: slope of actual on predicted changes through the origin, with its OLS standard error; share explained = 1 - RSS / TSS
  about zero of the prediction itself (slope 1).
- overlay: receiver swaption struck at the money, expiry = first call date, swap to maturity; notional matches the vega.

Usage: python scripts/hedge_checks.py [duration | backtest | curve_moves | rebalancing | overlay]     (all: about 3 minutes on 4 cores)
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache

import numpy as np
import pandas as pd

from hwoas.curve.bootstrap import bootstrap
from hwoas.curve.sofr_curve import formal_inputs
from hwoas.marketdata.sofr import BLOOMBERG
from hwoas.marketdata.treasury import TENORS, filter_point_in_time, read_raw
from hwoas.model.calibration import calibrate_sigma, coterminal_swaptions
from hwoas.model.gaussian import GaussianModel
from hwoas.model.hull_white import HullWhite
from hwoas.numerics.linalg import lu_factor, lu_solve
from hwoas.pricing.callable_bond import market_dirty_price
from hwoas.pricing.conventions import flows_to, modified_duration, yield_from_price
from hwoas.pricing.quadrature import QuadraturePricer, solve_oas_quadrature
from investor_analysis import FACE, KEYS, RES, ROOT, TRADE, setup
from oas_checks import shifted_curve, tenor_years
from pricing_analysis import load_extended_peers

N = 201
COLUMNS = ("1 Mo", "3 Mo", "6 Mo", "1 Yr", "2 Yr", "3 Yr", "5 Yr")
NODES = np.array([TENORS[c][1] for c in COLUMNS])
USD = FACE / 100                                    # USD per point


class MovedCurve:
    """Curve with zero rates raised by `move` (bp at NODES, linear in between, flat outside)."""

    def __init__(self, base, move):
        self.base, self.move = base, np.asarray(move, dtype=float)

    def df(self, t):
        t = np.asarray(t, dtype=float)
        return self.base.df(t) * np.exp(-np.interp(t, NODES, self.move) * t / 1e4)


def treasury_history() -> pd.DataFrame:
    """Treasury par yields at NODES in bp, up to the trade date."""
    return 100 * filter_point_in_time(read_raw(ROOT / "data/raw/treasury/daily-treasury-rates-2026.csv"), TRADE)[list(COLUMNS)]


def bval_mids() -> pd.DataFrame:
    h = pd.read_csv(BLOOMBERG / "fhlb_bval_history_2026-10-30_2026-11-23.csv", parse_dates=["date"])
    h["mid"] = (h["bval_bid"] + h["bval_ask"]) / 2
    return h.pivot(index="date", columns="name", values="mid")


class Position:
    """The bond at its OAS and the hedge swaps, valued on moved curves. Prices per 100."""

    def __init__(self, curve, a, sigma, bond, clean):
        self.curve, self.a, self.sigma, self.bond = curve, a, sigma, bond
        self.spread = solve_oas_quadrature(GaussianModel(curve, a, sigma ** 2), bond, clean, N)[0] / 1e4
        self.dirty = market_dirty_price(bond, clean)
        self.par = {n: float((1 - curve.df(n)) / curve.df(np.arange(1, n + 1)).sum()) for n in map(int, KEYS)}

    def price(self, move=None, sigma=None, callable_=True, curve=None, a=None, spread=None) -> float:
        c = curve or self.curve
        model = GaussianModel(c if move is None else MovedCurve(c, move), a or self.a, (sigma or self.sigma) ** 2)
        return QuadraturePricer(model, self.bond, N).dirty_price(self.spread if spread is None else spread, callable_)

    def swaps(self, move) -> np.ndarray:
        """Value of the pay-fixed swaps, struck at today's par rates."""
        c = MovedCurve(self.curve, move)
        return np.array([100 * (1 - k * c.df(np.arange(1, n + 1)).sum() - c.df(n)) for n, k in self.par.items()])

    def key_rates(self, move, h=10.0):
        """(key-rate DV01s of the bond, matrix of swap key-rate gains: rows keys, columns swaps), points per bp."""
        hats = h * np.array([np.interp(NODES, KEYS, [float(j == k) for j in KEYS]) for k in KEYS])
        bond = np.array([(self.price(move - d) - self.price(move + d)) / (2 * h) for d in hats])
        return bond, np.array([(self.swaps(move + d) - self.swaps(move - d)) / (2 * h) for d in hats])


def duration(pos: Position, up: float, down: float, h: float) -> float:
    return (down - up) / (2 * pos.dirty * h / 1e4)


@lru_cache(maxsize=1)
def deep_dive():
    curve, a, sigma, bonds = setup()
    return Position(curve, a, sigma, bonds[0][0], bonds[0][1]["mid"]), bonds


def flat(h: float) -> np.ndarray:
    return np.full(len(NODES), float(h))


# -- duration ------------------------------------------------------------------------------------
def stage_duration():
    pos, bonds = deep_dive()
    bond, clean, ci = pos.bond, bonds[0][1]["mid"], formal_inputs()
    sws = coterminal_swaptions(bond.call_dates, bond.coupon_dates[-1])
    level = coterminal_swaptions(bond.call_dates[:1], bond.coupon_dates[-1])[0].forward_rate(HullWhite(pos.curve, pos.a, pos.sigma))
    rows = [("zero rates, +-25 bp, sigma fixed (production definition)", duration(pos, pos.price(flat(25)), pos.price(flat(-25)), 25))]
    rows += [(f"zero rates, +-{h} bp", duration(pos, pos.price(flat(h)), pos.price(flat(-h)), h)) for h in (5, 10, 50, 100)]
    for recalibrate in (False, True):
        p = {}
        for h in (-25, 25):
            c = shifted_curve(ci, lambda t, h=h: h)
            p[h] = pos.price(curve=c, sigma=calibrate_sigma(c, pos.a, sws).sigma if recalibrate else None)
        rows.append((f"OIS quotes, +-25 bp, {'sigma recalibrated to the same normal vols' if recalibrate else 'sigma fixed'}",
                     duration(pos, p[25], p[-25], 25)))
    for beta in (0.5, 1.0):
        p = {h: pos.price(flat(h), pos.sigma * (1 + h / 1e4 / level) ** beta) for h in (-25, 25)}
        rows.append((f"zero rates, +-25 bp, sigma proportional to (rate level)^{beta:g}", duration(pos, p[25], p[-25], 25)))
    for label, a, sigma in [(f"a = {a:.2f}, sigma recalibrated", a, calibrate_sigma(pos.curve, a, sws).sigma) for a in (0.03, 0.10)] \
            + [(f"sigma x {k:g}", pos.a, k * pos.sigma) for k in (0.8, 1.2)]:
        s = solve_oas_quadrature(GaussianModel(pos.curve, a, sigma ** 2), bond, clean, N)[0] / 1e4
        rows.append((label, duration(pos, *(pos.price(flat(h), sigma, a=a, spread=s) for h in (25, -25)), 25)))
    t = pd.DataFrame(rows, columns=["case", "effective_duration"])
    t.to_csv(RES / "duration_checks.csv", index=False, float_format="%.4f")
    print(t.round(4).to_string(index=False), "\n")


# -- backtest ------------------------------------------------------------------------------------
def predicted(args):
    """Model price of one bond at fixed OAS on every date: with and without the call."""
    curve, a, sigma, bond, clean, moves = args
    pos = Position(curve, a, sigma, bond, clean)
    return np.array([[pos.price(m, callable_=c) for c in (True, False)] for m in moves])


def slope_fit(x, y):
    """Slope through the origin, its standard error, and 1 - RSS/TSS (about zero) of y = x."""
    b = float(x @ y / (x @ x))
    return b, float(np.sqrt(((y - b * x) ** 2).sum() / (len(x) - 1) / (x @ x))), float(1 - ((y - x) ** 2).sum() / (y @ y))


def stage_backtest():
    pos, bonds = deep_dive()
    bonds, mids, ust = bonds + load_extended_peers(), bval_mids(), treasury_history()
    moves = (ust.loc[mids.index] - ust.loc[TRADE]).to_numpy()
    with ProcessPoolExecutor() as ex:
        model = list(ex.map(predicted, [(pos.curve, pos.a, pos.sigma, b, p["mid"], moves) for b, p in bonds]))
    rows = []
    for (b, _), m in zip(bonds, model):
        actual = mids[b.name].diff().dropna().to_numpy()
        for j, kind in enumerate(("model", "no call")):
            pred = np.diff(m[:, j])
            s, se, r = slope_fit(pred, actual)
            rows.append({"bond": b.name, "prediction": kind, "n_changes": len(actual), "slope": s, "slope_se": se, "share_explained": r,
                         "rms_actual": np.sqrt(np.mean(actual ** 2)), "rms_error": np.sqrt(np.mean((actual - pred) ** 2))})
    t = pd.DataFrame(rows)
    t.to_csv(RES / "duration_backtest.csv", index=False, float_format="%.4f")
    print(t.round(3).to_string(index=False), "\n")


# -- hedge under curve moves ---------------------------------------------------------------------
def hedges(pos: Position) -> dict[str, np.ndarray]:
    """Notional of the 1Y, 2Y and 3Y pay-fixed swaps per unit of bond face."""
    kr, M = pos.key_rates(flat(0))
    only = lambda j, dv01: np.eye(len(KEYS))[j] * dv01 / M[:, j].sum()
    out = {"none": np.zeros(len(KEYS)), "1Y+2Y+3Y": lu_solve(lu_factor(M), kr)}
    out |= {f"{int(k)}Y": only(j, kr.sum()) for j, k in enumerate(KEYS)}
    for label, end in (("maturity", pos.bond.coupon_dates[-1]), ("first call", pos.bond.call_dates[0])):
        n, cf = flows_to(pos.bond, end)
        out[f"3Y, yield to {label}"] = only(2, modified_duration(n, cf, yield_from_price(n, cf, pos.dirty)) * pos.dirty / 1e4)
    return out


def value_job(args):
    pos, move = args
    return pos.price(move), pos.swaps(move)


def values(pos, moves):
    with ProcessPoolExecutor() as ex:
        r = list(ex.map(value_job, [(pos, m) for m in moves], chunksize=16))
    return np.array([x[0] for x in r]), np.array([x[1] for x in r])


def stage_curve_moves():
    pos, _ = deep_dive()
    ust, hs, base, rows = treasury_history(), hedges(pos), pos.price(), []
    for days in (1, 5, 21):
        moves = ust.diff(days).dropna().to_numpy()
        bond, swaps = values(pos, moves)
        gross = (bond - base) * USD
        for name, x in hs.items():
            pnl = gross + swaps @ x * USD
            rows.append({"horizon_days": days, "n_moves": len(moves), "hedge": name, **{f"swap_{int(k)}y_mm": v * FACE / 1e6 for k, v in zip(KEYS, x)},
                         "rms_pnl_usd": np.sqrt(np.mean(pnl ** 2)), "mean_pnl_usd": pnl.mean(), "worst_pnl_usd": pnl.min(),
                         "share_removed": 1 - (pnl @ pnl) / (gross @ gross)})
    t = pd.DataFrame(rows)
    t.to_csv(RES / "hedge_curve_moves.csv", index=False, float_format="%.4f")
    print(t.round(3).to_string(index=False), "\n")

    ci, x, rows = formal_inputs(), hs["1Y+2Y+3Y"], []
    for q in ci.instruments:
        if tenor_years(q.label) > 5:
            continue
        v = {}
        for h in (-1, 1):
            c = bootstrap([replace(i, quote=i.quote + h / 1e4 * (i.label == q.label)) for i in ci.instruments], ci.knots, ci.constraints,
                          cutoff=ci.cutoff)
            s = np.array([100 * (1 - k * c.df(np.arange(1, n + 1)).sum() - c.df(n)) for n, k in pos.par.items()])
            v[h] = np.array([pos.price(curve=c), s @ x]) * USD
        d = (v[1] - v[-1]) / 2
        rows.append({"quote": q.label, "bond_usd_per_bp": d[0], "swaps_usd_per_bp": d[1], "net_usd_per_bp": d.sum()})
    b = pd.DataFrame(rows)
    b.to_csv(RES / "hedge_buckets.csv", index=False, float_format="%.4f")
    print(b.round(1).to_string(index=False), "\n")


# -- rebalancing ---------------------------------------------------------------------------------
def state_job(args):
    pos, move = args
    kr, M = pos.key_rates(move)
    return pos.price(move), pos.swaps(move), lu_solve(lu_factor(M), kr)


def stage_rebalancing(window: int = 21):
    pos, _ = deep_dive()
    y = treasury_history().to_numpy()
    starts = range(len(y) - window)
    with ProcessPoolExecutor() as ex:
        r = list(ex.map(state_job, [(pos, y[i + k] - y[i]) for i in starts for k in range(window + 1)], chunksize=32))
    shape = (len(starts), window + 1, -1)
    bond = np.array([v[0] for v in r]).reshape(shape[:2])
    swaps, x = (np.array([v[j] for v in r]).reshape(shape) for j in (1, 2))
    rows = []
    for every in (1, 5, 10, window):
        pnl = np.zeros(len(starts))
        for k in range(0, window, every):
            e = min(k + every, window)
            pnl += bond[:, e] - bond[:, k] + (x[:, k] * (swaps[:, e] - swaps[:, k])).sum(axis=1)
        pnl *= USD
        rows.append({"reset_every_days": every, "n_windows": len(pnl), "rms_pnl_usd": np.sqrt(np.mean(pnl ** 2)),
                     "mean_pnl_usd": pnl.mean(), "worst_pnl_usd": pnl.min()})
    t = pd.DataFrame(rows)
    t.to_csv(RES / "hedge_rebalancing.csv", index=False, float_format="%.1f")
    print(t.round(0).to_string(index=False), "\n")


# -- overlay -------------------------------------------------------------------------------------
def stage_overlay(h: float = 10.0):
    pos, _ = deep_dive()
    sw = coterminal_swaptions(pos.bond.call_dates[:1], pos.bond.coupon_dates[-1])[0]
    hw = lambda move, sigma: HullWhite(MovedCurve(pos.curve, move), pos.a, sigma)
    strike = sw.forward_rate(hw(flat(0), pos.sigma))
    rec = lambda move, sigma=pos.sigma: 100 * hw(move, sigma).swaption(sw.expiry, sw.pay_times, sw.taus, strike, payer=False)
    vega = lambda f: (f(pos.sigma + 1e-4) - f(pos.sigma - 1e-4)) / 2
    n = -vega(lambda s: pos.price(sigma=s)) / vega(lambda s: rec(flat(0), s))
    kr, M = pos.key_rates(flat(0))
    hats = h * np.array([np.interp(NODES, KEYS, [float(j == k) for j in KEYS]) for k in KEYS])
    kr_rec = np.array([(rec(-d) - rec(d)) / (2 * h) for d in hats])
    lu = lu_factor(M)
    x = {"swaps": (lu_solve(lu, kr), 0.0), "swaps + receivers": (lu_solve(lu, kr + n * kr_rec), n)}
    rows = []
    for name, (s, r) in x.items():
        for bp in (-200, -100, -50, 50, 100, 200):
            m = flat(bp)
            pnl = pos.price(m) - pos.price() + pos.swaps(m) @ s + r * (rec(m) - rec(flat(0)))
            rows.append({"hedge": name, "shift_bp": bp, "net_usd": pnl * USD, "receiver_mm": r * FACE / 1e6,
                         "receiver_premium_usd": r * rec(flat(0)) * USD, **{f"swap_{int(k)}y_mm": v * FACE / 1e6 for k, v in zip(KEYS, s)}})
    t = pd.DataFrame(rows)
    t.to_csv(RES / "hedge_overlay.csv", index=False, float_format="%.2f")
    print("strike", round(100 * strike, 4), "\n", t.round(1).to_string(index=False))


STAGES = {"duration": stage_duration, "backtest": stage_backtest, "curve_moves": stage_curve_moves,
          "rebalancing": stage_rebalancing, "overlay": stage_overlay}

if __name__ == "__main__":
    if len(sys.argv) > 2 or (len(sys.argv) == 2 and sys.argv[1] not in STAGES):
        sys.exit(__doc__)
    for name in sys.argv[1:] or STAGES:
        STAGES[name]()
