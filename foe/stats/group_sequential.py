r"""
Error-spending boundaries for group-sequential tests.

Derived in docs/dev/derivations/group-sequential-boundaries.md. Under the null, the z-statistics
\(Z_1, \dots, Z_K\) at information \(I_1 < \dots < I_K\) are multivariate normal with unit
variances and \(\operatorname{Cov}(Z_j, Z_k) = \sqrt{I_j / I_k}\) for \(j \le k\) (Kim & Tsiatis
2020, SORT 44(2), eq. 5.3; Lewis 2023, arXiv:2303.01040, eq. 8). With a spending function
\(\alpha^\star\), the boundary \(c_k\) solves (Lan & DeMets 1983; Kim & Tsiatis 2020, eq. 5.2)

\[
P(|Z_1| < c_1, \dots, |Z_{k-1}| < c_{k-1}, |Z_k| \ge c_k) = \alpha^\star(t_k) - \alpha^\star(t_{k-1}),
\]

two-sided, or with \(Z_j\) in place of \(|Z_j|\) one-sided. The probability is computed by the
recursion of Armitage, McPherson & Rowe (1969), as given in Kim & Tsiatis (2020), eqs. 2.1-2.2:
the score \(S_k = Z_k\sqrt{I_k}\) has independent increments with variance \(I_k - I_{k-1}\), so
its sub-density on the continuation region at look \(k\) is the convolution of the previous one
with a normal kernel. Integrals use Simpson's rule on a grid whose step is a fixed fraction of
the increment's standard deviation.
"""

import math
from typing import List, Optional

import numpy as np
from scipy import special
from scipy.optimize import brentq

# Grid step as a fraction of the increment's standard deviation. 0.1 matches a 20 times finer
# grid to 1e-5 in the boundary (derivation note, section 3.4).
GRID_RATIO = 0.1
# The score's continuation region is cut at 8 standard deviations; the mass beyond is < 1e-15.
TRUNCATION = 8.0
# Safety cap on grid points per look (a look with a tiny information increment).
MAX_POINTS = 6000
# A spending increment at or below this cannot be resolved: the boundary is +inf.
MIN_INCREMENT = 1e-15

_SQRT_2PI = math.sqrt(2.0 * math.pi)


def obrien_fleming_spent(t: float, alpha: float) -> float:
    r"""
    O'Brien-Fleming-type spending for a one-sided test at level ``alpha``:
    \(\alpha^\star(t) = 2 - 2\Phi(z_{\alpha/2} / \sqrt{t})\) (Lan & DeMets 1983; Kim & Tsiatis
    2020, p. 231). A two-sided symmetric test spends this at ``alpha / 2`` on each side.
    """
    t = min(max(t, 0.0), 1.0)
    if t == 0.0:
        return 0.0
    if t == 1.0:
        return alpha
    z = special.ndtri(1.0 - alpha / 2.0)
    return float(2.0 * special.ndtr(-z / math.sqrt(t)))


def pocock_spent(t: float, alpha: float) -> float:
    r"""
    Pocock-type spending at level ``alpha``: \(\alpha^\star(t) = \alpha \log(1 + (e - 1)t)\)
    (Lan & DeMets 1983; Kim & Tsiatis 2020, p. 231). Linear in ``alpha``, so the one-sided and
    the per-side two-sided forms agree.
    """
    t = min(max(t, 0.0), 1.0)
    return float(alpha * math.log(1.0 + (math.e - 1.0) * t))


def _simpson(lo: float, hi: float, step: float):
    n = int(math.ceil((hi - lo) / step)) if hi > lo else 2
    n = min(max(n, 2), MAX_POINTS)
    n += n % 2
    x = np.linspace(lo, hi, n + 1)
    w = np.full(n + 1, 2.0)
    w[1::2] = 4.0
    w[0] = w[-1] = 1.0
    return x, w * (x[1] - x[0]) / 3.0


class ErrorSpendingBoundary:
    """
    Boundaries computed look by look, for a test whose looks arrive one at a time.

    ``add_look(information, cumulative_alpha)`` returns the boundary \\(c_k\\) on the z-scale
    for the next look: two-sided, reject when \\(|Z_k| \\ge c_k\\); one-sided, when
    \\(Z_k \\ge c_k\\) (for a lower-tailed test, apply it to \\(-Z_k\\)). ``information`` must
    increase strictly and ``cumulative_alpha`` must not decrease; the scale of ``information``
    does not matter. A boundary of ``inf`` means no alpha is spent at that look.
    """

    def __init__(self, sides: int = 2):
        if sides not in (1, 2):
            raise ValueError("sides must be 1 or 2.")
        self.sides = sides
        self.bounds: List[float] = []
        self._info: Optional[float] = None
        self._spent = 0.0
        self._grid: Optional[np.ndarray] = None
        # Simpson weight * sub-density on the grid
        self._mass: Optional[np.ndarray] = None

    def _exit(self, c: float, root: float, sd: float) -> float:
        b = c * root
        p = special.ndtr((self._grid - b) / sd)
        if self.sides == 2:
            p = p + special.ndtr((-b - self._grid) / sd)
        return float(np.dot(self._mass, p))

    def add_look(self, information: float, cumulative_alpha: float) -> float:
        if not information > 0:
            raise ValueError("information must be positive.")
        if self._info is not None and not information > self._info:
            raise ValueError("information must increase from one look to the next.")
        if cumulative_alpha < self._spent - 1e-15:
            raise ValueError("cumulative alpha must not decrease.")
        increment = cumulative_alpha - self._spent
        root = math.sqrt(information)
        sd = math.sqrt(information - (self._info or 0.0))

        if increment <= MIN_INCREMENT:
            c = math.inf
        elif self._info is None:
            c = float(special.ndtri(1.0 - increment / self.sides))
        else:
            c = brentq(lambda v: self._exit(v, root, sd) - \
                       increment, 0.0, 40.0, xtol=1e-12)

        # Sub-density of the score on the continuation region, for the next look.
        hi = min(c, TRUNCATION) * root
        lo = -hi if self.sides == 2 else -TRUNCATION * root
        x, w = _simpson(lo, hi, GRID_RATIO * sd)
        if self._grid is None:
            f = np.exp(-0.5 * (x / sd) ** 2) / (sd * _SQRT_2PI)
        else:
            d = (x[:, None] - self._grid[None, :]) / sd
            f = (np.exp(-0.5 * d * d) @ self._mass) / (sd * _SQRT_2PI)
        self._grid, self._mass = x, w * f

        self._info = information
        self._spent = max(cumulative_alpha, self._spent)
        self.bounds.append(c)
        return c


def boundaries(
    information, cumulative_alpha, sides: int = 2
) -> np.ndarray:
    """
    Boundaries on the z-scale for looks at ``information`` (strictly increasing) with the
    cumulative alpha ``cumulative_alpha`` spent by each look. See ``ErrorSpendingBoundary``.
    """
    info = np.asarray(information, dtype=float)
    spent = np.asarray(cumulative_alpha, dtype=float)
    if info.shape != spent.shape or info.ndim != 1:
        raise ValueError(
            "information and cumulative_alpha must be 1-D and of equal length.")
    rec = ErrorSpendingBoundary(sides)
    return np.array([rec.add_look(i, a) for i, a in zip(info, spent)])
