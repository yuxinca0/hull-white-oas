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
