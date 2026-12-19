"""One-dimensional root finding."""

from __future__ import annotations


def newton_1d(f, df, x0: float, tol: float = 1e-14, max_iter: int = 50) -> float:
    """Newton's method x <- x - f(x)/f'(x); stops when |step| <= tol * (1 + |x|)."""
    x = float(x0)
    for _ in range(max_iter):
        d = df(x)
        if d == 0:
            raise ZeroDivisionError("zero derivative in Newton's method")
        step = f(x) / d
        x -= step
        if abs(step) <= tol * (1.0 + abs(x)):
            return x
    raise RuntimeError("Newton's method did not converge")


def illinois(f, lo: float, hi: float, tol: float = 1e-12, max_iter: int = 200) -> float:
    """Root of f on a bracket [lo, hi] by the Illinois method (regula falsi with halving).

    Keeps a sign-change bracket, so it always converges; the halving of the stale end
    point avoids the slow one-sided convergence of plain regula falsi.
    """
    flo, fhi = f(lo), f(hi)
    if flo == 0:
        return lo
    if fhi == 0:
        return hi
    if flo * fhi > 0:
        raise ValueError("f(lo) and f(hi) must have opposite signs")
    side = 0
    for _ in range(max_iter):
        x = (lo * fhi - hi * flo) / (fhi - flo)
        fx = f(x)
        if abs(fx) <= tol or abs(hi - lo) <= tol * (1.0 + abs(x)):
            return x
        if fx * fhi > 0:
            hi, fhi = x, fx
            if side == -1:
                flo *= 0.5
            side = -1
        else:
            lo, flo = x, fx
            if side == +1:
                fhi *= 0.5
            side = +1
    raise RuntimeError("Illinois method did not converge")


_RTOL = 4 * 2.220446049250313e-16


def brent(f, lo: float, hi: float, xtol: float = 1e-12, max_iter: int = 100) -> float:
    """Root of f on a bracket [lo, hi] by Brent's method (Brent 1973, the zeroin algorithm).

    Each step tries inverse quadratic interpolation (secant when only two points are
    distinct) and falls back to bisection when the trial step is not small enough, so the
    bracket [x, x_blk] always holds a sign change. Stops when the bracket half-width is
    below (xtol + 4 eps |x|) / 2, so |x - root| <= xtol + 4 eps |x|.
    """
    xpre, xcur = float(lo), float(hi)
    fpre, fcur = f(xpre), f(xcur)
    if fpre == 0:
        return xpre
    if fcur == 0:
        return xcur
    if fpre * fcur > 0:
        raise ValueError("f(lo) and f(hi) must have opposite signs")
    xblk = fblk = spre = scur = 0.0
    for _ in range(max_iter):
        if fpre != 0 and fcur != 0 and (fpre < 0) != (fcur < 0):
            xblk, fblk = xpre, fpre              # x_blk: the end of the bracket opposite x_cur
            spre = scur = xcur - xpre
        if abs(fblk) < abs(fcur):                # keep the best point in x_cur
            xpre, xcur, xblk = xcur, xblk, xcur
            fpre, fcur, fblk = fcur, fblk, fcur
        delta = (xtol + _RTOL * abs(xcur)) / 2
        sbis = (xblk - xcur) / 2
        if fcur == 0 or abs(sbis) < delta:
            return xcur
        if abs(spre) > delta and abs(fcur) < abs(fpre):
            if xpre == xblk:                     # secant
                stry = -fcur * (xcur - xpre) / (fcur - fpre)
            else:                                # inverse quadratic interpolation
                dpre = (fpre - fcur) / (xpre - xcur)
                dblk = (fblk - fcur) / (xblk - xcur)
                stry = -fcur * (fblk * dblk - fpre * dpre) / (dblk * dpre * (fblk - fpre))
            if 2 * abs(stry) < min(abs(spre), 3 * abs(sbis) - delta):
                spre, scur = scur, stry          # accept the interpolation step
            else:
                spre = scur = sbis               # bisection
        else:
            spre = scur = sbis                   # bisection
        xpre, fpre = xcur, fcur
        xcur += scur if abs(scur) > delta else (delta if sbis > 0 else -delta)
        fcur = f(xcur)
    raise RuntimeError("Brent's method did not converge")
