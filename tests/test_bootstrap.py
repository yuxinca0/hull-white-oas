"""Tests for hwoas.curve.bootstrap.

V2 known answers: FixedIncome lecture notes ch.12 (futures with FOMC steps, swaps).
Solver: analytic Jacobian vs finite differences; Newton vs scipy.optimize.root (benchmark).
Replication: Bloomberg ICVS curve 490 (versions A and B), TR linear everywhere.
V3: formal curve reprices every input, positive forwards, no jump at 3Y, FOMC steps, OIS quotes
    held out of the fit, quote sensitivities vs bump-and-rebuild (lecture notes ch.6 and ch.12).
Comparison: futures curve (lecture notes ch.12) keeps its assumptions and its v1.0 forwards.
"""

from datetime import date

import numpy as np
import pytest
from scipy.optimize import root

from hwoas.curve.bootstrap import _residuals_and_jacobian, bootstrap
from hwoas.curve.instruments import OISSwap, SOFRFuture, equal_step, fixed_forward
from hwoas.curve.interpolation import TRInterpolator
from hwoas.curve.sofr_curve import formal_inputs, futures_inputs, held_out_swaps, last_fixing_forward, replication_inputs, year
from hwoas.marketdata import sofr as md


def segment_forwards(result, t_start=0.0):
    T = np.r_[t_start, result.knots]
    TR = np.r_[0.0, result.tr_knots]
    return np.diff(TR) / np.diff(T)


# ---- V2: FixedIncome lecture notes, chapter 12 ------------------------------------------

# year fractions, quotes and FOMC dates as printed in the lecture notes (today = 11/14/2025)
LECTURE_KNOTS = np.array([0.0712, 0.2055, 0.3397, 0.4548, 0.5890])   # FOMC 12/10, 1/28, 3/18, 4/29, 6/17


def lecture_futures(sep25=True):
    growth = np.exp(0.0422 * (-0.0438 + 0.1589) + 0.0397 * (0.0 + 0.0438))   # realized r_s
    out = [SOFRFuture("Dec25", 0.0904, 0.3397, 0.2493, 0.03818),
           SOFRFuture("Mar26", 0.3397, 0.5890, 0.2493, 0.03608)]
    if sep25:
        out.insert(0, SOFRFuture("Sep25", -0.1589, 0.0904, 0.2493, 0.041, growth))
    return out


def lecture_constraints():
    return [fixed_forward("overnight 3.97%", 0.0, 0.0712, 0.0397),
            equal_step("equal steps", 0.2055, 0.3397, 0.4548, 0.5890)]


def test_lecture_futures_forwards():
    """f1 = 3.889% (Sep25); f2, f3, f4 within 0.005 bp of the notes, which round f1 first."""
    res = bootstrap(lecture_futures(), LECTURE_KNOTS, lecture_constraints())
    f = segment_forwards(res)
    assert f[0] == pytest.approx(0.0397, abs=1e-15)
    assert f[1] == pytest.approx(0.03889, abs=5e-7)
    assert f[2:] == pytest.approx([0.03723563, 0.03637954, 0.03552345], abs=5e-7)


def test_lecture_futures_with_rounded_f1_exact():
    """With f1 fixed at the notes' rounded 3.889%, f2..f4 match the notes to all printed digits."""
    cons = lecture_constraints() + [fixed_forward("f1 = 3.889%", 0.0712, 0.2055, 0.03889)]
    res = bootstrap(lecture_futures(sep25=False), LECTURE_KNOTS, cons)
    f = segment_forwards(res)
    assert f[2] == pytest.approx(0.03723563, abs=5e-9)
    assert f[3] == pytest.approx(0.03637954, abs=5e-9)
    assert f[4] == pytest.approx(0.03552345, abs=5e-9)


def test_lecture_swaps():
    sw = [OISSwap("1y", [0.0], [1.0], [1.0], [1.0], 0.036151),
          OISSwap("2y", [0.0, 1.0], [1.0, 2.0], [1.0, 2.0], [1.0, 1.0], 0.03398)]
    res = bootstrap(sw, np.array([1.0, 2.0]))
    assert res.df(1.0) == pytest.approx(0.96511029763, abs=5e-12)
    assert res.zero(1.0) == pytest.approx(0.03551289, abs=5e-9)
    assert res.df(2.0) == pytest.approx(0.93542, abs=5e-6)
    # in the lecture's set-up each swap adds one knot: the Jacobian is lower triangular,
    # so the global solve is the notes' sequential bootstrap (forward substitution)
    assert np.allclose(np.triu(res.jacobian, 1), 0.0)


# ---- solver ------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def formal():
    ci = formal_inputs()
    return ci, bootstrap(ci.instruments, ci.knots, ci.constraints, cutoff=ci.cutoff)


@pytest.fixture(scope="module")
def futures_curve():
    ci = futures_inputs()
    return ci, bootstrap(ci.instruments, ci.knots, ci.constraints, cutoff=ci.cutoff)


@pytest.fixture(scope="module", params=["futures_ois", "ois"])
def replication(request):
    ci = replication_inputs(request.param)
    return request.param, ci, bootstrap(ci.instruments, ci.knots)


def test_count_mismatch_raises():
    with pytest.raises(ValueError, match="knots"):
        bootstrap(lecture_futures(), LECTURE_KNOTS)


@pytest.mark.bloomberg
@pytest.mark.parametrize("cutoff_spline", [False, True])
def test_analytic_jacobian_matches_finite_differences(formal, cutoff_spline):
    ci, res = formal
    cutoff = ci.cutoff if cutoff_spline else None
    x = res.tr_knots.copy()
    args = (ci.knots, ci.instruments, ci.constraints, TRInterpolator, cutoff)
    _, _, J = _residuals_and_jacobian(x, *args)
    h = 1e-7
    J_fd = np.empty_like(J)
    for j in range(len(x)):
        up, dn = x.copy(), x.copy()
        up[j] += h
        dn[j] -= h
        J_fd[:, j] = (_residuals_and_jacobian(up, *args, need_jacobian=False)[1]
                      - _residuals_and_jacobian(dn, *args, need_jacobian=False)[1]) / (2 * h)
    assert np.abs(J - J_fd).max() < 1e-7 * np.abs(J).max()


@pytest.mark.bloomberg
def test_newton_converges_quadratically(formal):
    _, res = formal
    h = np.array(res.history)
    assert res.iterations <= 6
    # quadratic: each error is at most ~C * previous^2 once close
    assert h[-2] < 1e-7 and h[-1] <= 1e-13
    assert h[-2] <= 10 * h[-3] ** 2 / h[0]


@pytest.mark.bloomberg
def test_newton_matches_scipy_root(formal):
    ci, res = formal
    args = (ci.knots, ci.instruments, ci.constraints, TRInterpolator, ci.cutoff)
    sol = root(lambda x: _residuals_and_jacobian(x, *args, need_jacobian=False)[1],
               0.04 * ci.knots, method="hybr", tol=1e-14)
    assert sol.success
    assert np.allclose(sol.x, res.tr_knots, atol=1e-11)


# ---- replication of Bloomberg ICVS curve 490 -----------------------------------------------

@pytest.mark.bloomberg
def test_replicates_bloomberg_discount_factors(replication):
    version, ci, res = replication
    bb = md.read_stripped(version)
    err = res.df(ci.knots) - bb["discount"].to_numpy()
    upto_20y = ci.knots <= 20.1
    assert np.abs(err[upto_20y]).max() < 1e-6        # Bloomberg shows 6 decimals
    assert np.abs(err[~upto_20y]).max() < 4e-6       # 25Y-50Y: small systematic gap, see validation.md


@pytest.mark.bloomberg
def test_replicates_swpm_1y_discount_factors():
    ci = replication_inputs("ois")
    res = bootstrap(ci.instruments, ci.knots)
    assert res.df(year(date(2026, 11, 25))) == pytest.approx(0.999782, abs=5e-7)
    assert res.df(year(date(2027, 11, 30))) == pytest.approx(0.955066, abs=5e-7)
    assert res.df(year(date(2028, 11, 29))) == pytest.approx(0.913033, abs=4e-6)


# ---- V3: formal curve -----------------------------------------------------------------------

@pytest.mark.bloomberg
def test_formal_reprices_every_input(formal):
    ci, res = formal
    assert len(ci.instruments) == len(ci.knots) == 25 and not ci.constraints
    assert np.abs(res.residuals).max() < 1e-12


@pytest.mark.bloomberg
def test_formal_forwards_positive_and_smooth_at_3y(formal):
    ci, res = formal
    grid = np.linspace(1e-4, 50.5, 20001)
    assert res.forward(grid).min() > 0
    eps = 1e-9
    assert abs(res.forward(ci.cutoff + eps) - res.forward(ci.cutoff - eps)) < 1e-10


@pytest.mark.bloomberg
def test_formal_forwards_step_only_on_fomc_days(formal):
    ci, res = formal
    fomc = [year(d) for d in ci.knot_dates if d <= date(2027, 11, 30)]
    edges = np.r_[0.0, fomc]
    for a, b in zip(edges[:-1], edges[1:]):
        inside = np.linspace(a, b, 7)[1:-1]
        f = res.forward(inside)
        assert np.ptp(f) < 1e-14


@pytest.mark.bloomberg
def test_formal_prices_held_out_ois(formal):
    """The 7 OIS quotes up to 1Y left out of the fit: within 0.5 bp, and 0.1 bp from 3M on."""
    _, res = formal
    err = {s.label: 1e4 * (s.rate(res.df(s.times)) - s.quote) for s in held_out_swaps()}
    assert set(err) == {"1W", "3W", "1M", "3M", "7M", "9M", "11M"}
    assert max(abs(v) for v in err.values()) < 0.5
    assert max(abs(err[k]) for k in ("3M", "7M", "9M", "11M")) < 0.1


@pytest.mark.bloomberg
def test_formal_first_segment_agrees_with_latest_sofr(formal):
    """The 2W swap alone sets the first segment; the latest fixing is not an input."""
    _, res = formal
    assert segment_forwards(res)[0] == pytest.approx(last_fixing_forward(), abs=1e-4)


@pytest.mark.bloomberg
def test_futures_curve_assumptions_and_v1_forwards(futures_curve):
    ci, res = futures_curve
    assert np.abs(res.residuals).max() < 1e-12
    f = segment_forwards(res)
    assert f[0] == pytest.approx(365 * np.log1p(0.0392 / 360), abs=1e-15)   # latest SOFR
    # segments: f[k] starts at the k-th FOMC day (f[2] from 1/28, f[3] from 3/18, ...)
    assert f[4] - f[3] == pytest.approx(f[3] - f[2], abs=1e-15)            # Mar27 equal steps
    assert f[6] - f[5] == pytest.approx(f[5] - f[4], abs=1e-15)            # Jun27 equal steps
    assert 100 * f[:9] == pytest.approx([3.974, 4.221, 4.401, 4.488, 4.575, 4.603, 4.631, 4.764, 4.565], abs=6e-4)


@pytest.mark.bloomberg
@pytest.mark.slow
def test_quote_sensitivity_matches_bump_and_rebuild(formal):
    """Analytic dTR/dquote = J^-1 vs rebuilding the curve with bumped quotes.

    Central difference with a tiny bump checks the analytic result (error O(h^2)).
    The notes' one-sided 1 bp bump (ch.6, ch.12) agrees to its O(h) truncation error,
    which is largest at the long end (~0.5% at 50Y).
    """
    ci, res = formal
    S = res.quote_sensitivity()

    def rebuild(i, bump):
        inst = ci.instruments[i]
        orig = inst.quote
        inst.quote = orig + bump
        try:
            return bootstrap(ci.instruments, ci.knots, ci.constraints, cutoff=ci.cutoff,
                             x0=res.tr_knots).tr_knots
        finally:
            inst.quote = orig

    h, bp = 1e-6, 1e-4
    for i in range(len(ci.instruments)):
        scale = np.abs(S[:, i]).max()
        central = (rebuild(i, h) - rebuild(i, -h)) / (2 * h)
        assert np.abs(central - S[:, i]).max() < 1e-7 * scale
        one_sided = (rebuild(i, bp) - res.tr_knots) / bp
        assert np.abs(one_sided - S[:, i]).max() < 1e-2 * scale


@pytest.mark.bloomberg
def test_spline_lu_without_pivoting_is_safe_on_sofr_knots(formal):
    """The tridiagonal spline solve (Section 1.3) does not pivot; check it on the 3Y-50Y SOFR knots."""
    from hwoas.numerics.bspline import basis
    _, res = formal
    curve = res.curve
    x = curve.T[curve._i_cut:]
    kn = np.r_[[x[0]] * 3, x, [x[-1]] * 3]
    A = np.vstack([basis(x[0], kn), basis(x[0], kn, nu=1), basis(x[1:-1], kn),
                   basis(x[-1], kn, nu=2), basis(x[-1], kn)])
    assert np.allclose(np.triu(A, 2), 0) and np.allclose(np.tril(A, -2), 0)
    a, d, c = np.diag(A, -1), np.diag(A), np.diag(A, 1)
    u = np.empty(len(d))
    u[0] = d[0]
    for k in range(1, len(d)):
        u[k] = d[k] - a[k - 1] / u[k - 1] * c[k - 1]
    assert (np.abs(u) / np.abs(A).max(axis=1)).min() > 0.5
    assert np.linalg.cond(A) < 100
