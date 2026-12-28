"""The interface that the pricing code expects from a curve."""

from __future__ import annotations

from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike


class DiscountCurve(Protocol):
    """Anything with discount factors P(0, t): the bootstrapped curve or a moved copy of it."""

    def df(self, t: ArrayLike) -> np.ndarray: ...
