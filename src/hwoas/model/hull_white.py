"""One-factor Hull-White model in the FixedIncome2025 notes' form (Appendix H).

State variable x_t = r_t - f(0,t), with x_0 = 0:
    dx = (y(t) - a x) dt + sigma dW,     y(t) = sigma^2 (1 - e^{-2at}) / (2a).
Bond reconstruction formula (fits the initial curve exactly, no theta(t) needed):
    P(t,T | x) = P(0,T) / P(0,t) * exp(-G(t,T) x - G(t,T)^2 y(t) / 2),
    G(t,T) = (1 - e^{-a(T-t)}) / a.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import ndtr

from hwoas.curve.base import DiscountCurve
from hwoas.numerics.roots import newton_1d


class HullWhite:
    """Hull-White model on a discount curve.

    Parameters
    ----------
    curve : discount factors; `f0` also needs forward(t), which the bootstrapped curve has
    a : float
        Mean reversion.
    sigma : float
        Short-rate volatility (normal, decimal per sqrt(year)).
    """

    def __init__(self, curve: DiscountCurve, a: float, sigma: float) -> None:
        if a <= 0 or sigma < 0:
            raise ValueError("need a > 0 and sigma >= 0")
        self.curve, self.a, self.sigma = curve, float(a), float(sigma)

    # -- deterministic functions -------------------------------------------------------
    def P0(self, t: ArrayLike) -> np.ndarray:
        return self.curve.df(np.asarray(t, dtype=float))

    def f0(self, t: ArrayLike) -> np.ndarray:
        return self.curve.forward(np.asarray(t, dtype=float))

    def G(self, t: ArrayLike, T: ArrayLike) -> np.ndarray:
        return (1.0 - np.exp(-self.a * (np.asarray(T) - np.asarray(t)))) / self.a

    def y(self, t: ArrayLike) -> np.ndarray:
        return self.sigma ** 2 * (1.0 - np.exp(-2.0 * self.a * np.asarray(t))) / (2.0 * self.a)

    # -- bonds -------------------------------------------------------------------------
    def zcb(self, t: ArrayLike, T: ArrayLike, x: ArrayLike) -> np.ndarray:
        """P(t, T) given x_t = x (bond reconstruction formula)."""
        g = self.G(t, T)
        return self.P0(T) / self.P0(t) * np.exp(-g * x - 0.5 * g * g * self.y(t))

    def zcb_vol(self, T: float, S: ArrayLike) -> np.ndarray:
        """Std. dev. of ln P(T,S) at T: sigma_p = sigma * sqrt((1-e^{-2aT})/(2a)) * G(T,S)."""
        return self.sigma * np.sqrt((1.0 - np.exp(-2.0 * self.a * T)) / (2.0 * self.a)) * self.G(T, S)

    def zcb_option(self, T: float, S: ArrayLike, K: ArrayLike, call: bool = True) -> np.ndarray:
        """Today's price of a European option, expiry T, on the zero-coupon bond maturing at S."""
        PT, PS = self.P0(T), self.P0(S)
        sp = self.zcb_vol(T, S)
        h = np.log(PS / (K * PT)) / sp + 0.5 * sp
        if call:
            return PS * ndtr(h) - K * PT * ndtr(h - sp)
        return K * PT * ndtr(-h + sp) - PS * ndtr(-h)

    # -- coupon-bond options and swaptions (Jamshidian) -------------------------------
    def coupon_bond_option(self, expiry: float, times: ArrayLike, cashflows: ArrayLike, strike: float, call: bool = True) -> float:
        """European option, expiry T, on a bond paying `cashflows` at `times` (all > T).

        Jamshidian: find x* with sum_i c_i P(T, t_i | x*) = K. Because every P(T, t_i | x)
        falls as x rises, the option is a portfolio of zero-coupon-bond options with
        strikes K_i = P(T, t_i | x*).
        """
        t = np.asarray(times, dtype=float)
        c = np.asarray(cashflows, dtype=float)
        g = self.G(expiry, t)

        def h(x: float) -> float:
            return c @ self.zcb(expiry, t, x) - strike

        def dh(x: float) -> float:
            return -(c * g) @ self.zcb(expiry, t, x)

        x_star = newton_1d(h, dh, 0.0)
        K = self.zcb(expiry, t, x_star)
        return float(c @ self.zcb_option(expiry, t, K, call=call))

    def swaption(self, expiry: float, pay_times: np.ndarray, taus: np.ndarray, strike: float, payer: bool = True) -> float:
        """European swaption on a swap starting at `expiry` (float leg = P(T0) - P(Tn)).

        A payer swaption is a put, struck at 1, on the bond paying K tau_i (+1 at the end).
        """
        c = strike * np.asarray(taus, dtype=float)
        c[-1] += 1.0
        return self.coupon_bond_option(expiry, pay_times, c, 1.0, call=not payer)
