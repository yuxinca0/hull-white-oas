"""Rate, spread, volatility and prepayment risk of a pass-through, by bump and reprice at a fixed OAS.

Curve moves raise the par OIS quotes and bootstrap again. Mortgage rates follow the bumped 10Y swap rate, the paths keep
their random numbers, and prices include accrued interest. With h the move in decimals:
    duration   (P- - P+) / (2 h P)          convexity   (P- + P+ - 2 P) / (h^2 P) / 100
Convexity is divided by 100, as on Bloomberg.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace

import numpy as np

from hwoas.curve.bootstrap import BootstrapResult, bootstrap
from hwoas.curve.sofr_curve import CurveInputs
from hwoas.mbs.valuation import Pricer, Setup, pricers, spot_swap_rate

KEYS = (0.5, 2.0, 5.0, 10.0, 20.0, 30.0)       # key-rate tenors, years
Move = Callable[[np.ndarray], np.ndarray]      # tenors in years -> move of the par quotes in bp


# -- curve moves -----------------------------------------------------------------------------------
def parallel_move(bp: float) -> Move:
    return lambda tenor: np.full_like(tenor, bp)


def key_move(key: float, bp: float) -> Move:
    """Triangular weight around one key tenor, flat before the first and after the last; the weights add up to 1."""
    return lambda tenor: bp * np.interp(tenor, KEYS, [float(k == key) for k in KEYS])


def steepener(bp: float) -> Move:
    """2Y down and 10Y up by bp / 2, linear in between."""
    return lambda tenor: np.interp(tenor, (2.0, 10.0), (-bp / 2, bp / 2))


def moved_curve(inputs: CurveInputs, move: Move) -> BootstrapResult:
    tenor = np.array([i.times[-1] for i in inputs.instruments])
    quotes = [replace(i, quote=i.quote + d / 1e4) for i, d in zip(inputs.instruments, move(tenor))]
    return bootstrap(quotes, inputs.knots, inputs.constraints, cutoff=inputs.cutoff)


def with_base(setup: Setup) -> Setup:
    """Fix today's swap rates, so that a bumped curve also moves the mortgage rate."""
    return replace(setup, base_swap={n: spot_swap_rate(setup.curve, n) for n in (2, 10)})


# -- measures --------------------------------------------------------------------------------------
def dirty(p: Pricer, oas: float) -> float:
    return p.clean(oas) + p.accrued


def risk_once(setup: Setup, curves: dict[str, BootstrapResult], seed: int, bp: float = 25.0) -> dict[str, tuple[float, float]]:
    """Every measure for (TBA, pool) on one randomization, each security at the OAS of its own market price.

    `curves` holds the moved curves "up", "down" and "key<k> up" / "key<k> down" for every k in KEYS.
    """
    base = pricers(setup, seed)
    oas = [p.oas(c.price) for p, c in zip(base, (setup.tba, setup.pool))]
    p0 = np.array([dirty(p, s) for p, s in zip(base, oas)])
    h = bp / 1e4

    def price(changed: Setup, rate_shift: float = 0.0) -> np.ndarray:
        return np.array([dirty(p, s) for p, s in zip(pricers(changed, seed, rate_shift), oas)])

    def slope(down: np.ndarray, up: np.ndarray) -> np.ndarray:
        return (down - up) / (2 * h * p0)

    up, down = (price(replace(setup, curve=curves[k])) for k in ("up", "down"))
    out = {"oas_bp": 1e4 * np.array(oas), "dirty_price": p0, "duration": slope(down, up), "convexity": (down + up - 2 * p0) / (h * h * p0) / 100}
    for k in KEYS:
        out[f"key_rate_{k:g}y"] = slope(*(price(replace(setup, curve=curves[f"key{k:g} {side}"])) for side in ("down", "up")))
    out["spread_duration"] = slope(*(np.array([dirty(p, s + d) for p, s in zip(base, oas)]) for d in (-h, h)))
    out["mortgage_rate_duration"] = slope(price(setup, -bp / 100), price(setup, bp / 100))
    out["vega_per_bp"] = (price(replace(setup, sigma=setup.sigma + 1e-4)) - price(replace(setup, sigma=setup.sigma - 1e-4))) / 2
    for name, args in (("refi_plus_10pct", (1.0, 1.1)), ("turnover_plus_10pct", (1.1, 1.0))):
        out[name] = price(replace(setup, prepayment=setup.prepayment.scaled(*args))) - p0
    return {k: (float(v[0]), float(v[1])) for k, v in out.items()}


def risk_curves(inputs: CurveInputs, bp: float = 25.0) -> dict[str, BootstrapResult]:
    curves = {name: moved_curve(inputs, parallel_move(s * bp)) for name, s in (("up", 1), ("down", -1))}
    for k in KEYS:
        curves |= {f"key{k:g} {name}": moved_curve(inputs, key_move(k, s * bp)) for name, s in (("up", 1), ("down", -1))}
    return curves


def scenarios_once(setup: Setup, curves: dict[str, BootstrapResult], seed: int, spreads: Sequence[float] = (-25, -10, 10, 25)) -> dict[str, list[float]]:
    """Full revaluation: [TBA price change, pool price change, change of their difference in 1/32, CPR 1Y x2, WAL x2]."""
    base = pricers(setup, seed)
    oas = [p.oas(c.price) for p, c in zip(base, (setup.tba, setup.pool))]
    p0 = [p.clean(s) for p, s in zip(base, oas)]

    def row(ps: Sequence[Pricer], shift: float = 0.0) -> list[float]:
        change = [p.clean(s + shift / 1e4) - q for p, s, q in zip(ps, oas, p0)]
        return [*change, 32 * (change[1] - change[0]), *(p.flows.cpr(12) for p in ps), *(p.flows.wal(p.paths.times, p.settle) for p in ps)]

    out = {"base": row(base)}
    out |= {name: row(pricers(replace(setup, curve=c), seed)) for name, c in curves.items()}
    out |= {f"spread {s:+g} bp": row(base, s) for s in spreads}
    return out
