"""Moved curves, hedge construction and the stored results of scripts/hedge_checks.py."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import hedge_checks as hc                                          # noqa: E402
from investor_analysis import BumpedCurve                          # noqa: E402

read = lambda f: pd.read_csv(ROOT / "results" / f"{f}.csv")


@pytest.fixture(scope="module")
def pos():
    return hc.deep_dive()[0]


def test_flat_and_key_rate_moves_match_the_production_bumps(pos):
    t = np.array([0.1, 0.8, 1.3, 2.0, 2.85])
    assert hc.MovedCurve(pos.curve, hc.flat(25)).df(t) == pytest.approx(BumpedCurve(pos.curve, 25).df(t), rel=1e-14)
    for k in hc.KEYS:
        move = 10 * np.interp(hc.NODES, hc.KEYS, [float(j == k) for j in hc.KEYS])
        assert hc.MovedCurve(pos.curve, move).df(t) == pytest.approx(BumpedCurve(pos.curve, 10, k).df(t), rel=1e-14)


def test_treasury_history_stops_at_the_trade_date(pos):
    h = hc.treasury_history()
    assert h.index.max() == hc.TRADE and not h.isna().any().any()


def test_swaps_start_at_zero_and_hedge_matches_the_key_rates(pos):
    assert np.abs(pos.swaps(hc.flat(0))).max() < 1e-12
    kr, M = pos.key_rates(hc.flat(0))
    x = hc.hedges(pos)["1Y+2Y+3Y"]
    assert x == pytest.approx(np.linalg.solve(M, kr), rel=1e-12)
    stored = read("hedge_deep_dive").set_index("measure")["value"]
    assert x * hc.FACE / 1e6 == pytest.approx([stored[f"swap_notional_{k}y"] for k in (1, 2, 3)], abs=0.01)


def test_slope_fit_matches_numpy():
    rng = np.random.default_rng(1)
    x = rng.normal(size=20)
    y = 0.8 * x + 0.1 * rng.normal(size=20)
    b, res, *_ = np.linalg.lstsq(x[:, None], y, rcond=None)
    s, se, _ = hc.slope_fit(x, y)
    assert s == pytest.approx(b[0], rel=1e-12) and se == pytest.approx(np.sqrt(res[0] / 19 / (x @ x)), rel=1e-12)


def test_stored_duration_and_backtest():
    d = read("duration_checks").set_index("case")["effective_duration"]
    prod = read("risk_deep_dive").set_index("bond").loc["callable", "effective_duration"]
    assert d.iloc[0] == pytest.approx(prod, abs=1e-3)
    assert d.filter(like="zero rates, +-").filter(regex="bp$").sub(d.iloc[0]).abs().max() < 0.005
    b = read("duration_backtest").set_index(["bond", "prediction"])
    m, n = b.loc[("FHLB 5 09/28/29", "model")], b.loc[("FHLB 5 09/28/29", "no call")]
    assert abs(m["slope"] - 1) < m["slope_se"] and 1 - n["slope"] > 4 * n["slope_se"]
    assert m["rms_error"] < n["rms_error"]


def test_stored_hedges():
    c = read("hedge_curve_moves").set_index(["horizon_days", "hedge"])["share_removed"]
    assert c[(1, "1Y+2Y+3Y")] > 0.995 > c[(1, "3Y")] > c[(1, "3Y, yield to maturity")]
    q = read("hedge_buckets")
    total = read("duration_checks").set_index("case").loc["OIS quotes, +-25 bp, sigma fixed", "effective_duration"]
    assert -q["bond_usd_per_bp"].sum() == pytest.approx(total * 1001.58, rel=5e-3)      # dirty price 100.158, USD 10 million face
    r = read("hedge_rebalancing").set_index("reset_every_days")
    assert r.loc[1, "worst_pnl_usd"] > r.loc[21, "worst_pnl_usd"]
    static = read("hedge_curve_moves").set_index(["horizon_days", "hedge"]).loc[(21, "1Y+2Y+3Y"), "rms_pnl_usd"]
    assert r.loc[21, "rms_pnl_usd"] == pytest.approx(static, rel=1e-3)
    o = read("hedge_overlay").set_index(["hedge", "shift_bp"])["net_usd"]
    assert (o["swaps"] < 0).all() and (o["swaps + receivers"] > 0).all()
