"""
What the tests and models of means read of one arm: ``ArmStats``, from its values
(``stats_from_values``) or from nine sums (``stats_from_sums``, SUM_COLUMNS), so a data layer can
compute them in SQL. The two give the same route and, to rounding, the same statistics.

``check_p_value`` and ``looks_lognormal`` are C1.11's lognormality check on them
(docs/dev/derivations/continuous-means.md, section 6). Used by the Bayesian model for means
(``foe.bayesian.means``) and the fixed-horizon test from sums (``foe.continuous.mean_test``).
"""

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from foe.continuous.lognormal import CHECK_MIN_N, check_level
from foe.core.models import AnalysisUnit
from foe.stats.goodness_of_fit import dagostino_k2

# Per arm: units, units with a positive value, units with a negative value, the sum and the sum
# of squares of the values, and the first four power sums of the logs of the positive values.
SUM_COLUMNS = (
    "units", "positive_units", "negative_units", "sum", "sum_sq",
    "sum_log", "sum_log_sq", "sum_log_cube", "sum_log_fourth",
)
# A centred sum of squares at most this fraction of the raw one is 0 (all values equal).
_CONSTANT = 1e-12


@dataclass(frozen=True)
class ArmStats:
    """
    What the model reads of one arm: units n, positive and negative units, the values' mean and
    variance (divisor n - 1), and the logs of the positive values' mean, variance (divisor
    k - 1), skewness g1 and kurtosis b2 (central moments with divisor k). NaN where undefined.
    """

    units: int
    positive: int
    negative: int
    mean: float
    variance: float
    log_mean: float
    log_variance: float
    log_skewness: float
    log_kurtosis: float

    def key(self) -> bytes:
        """The arm's statistics as bytes, the key of its stream."""
        values = np.array([self.units, self.positive, self.negative, self.mean, self.variance,
                           self.log_mean, self.log_variance], dtype="<f8")
        return np.nan_to_num(values, nan=-1.0).tobytes()


def _log_moments(k: int, log_mean: float, c2: float, c3: float, c4: float,
                 raw2: float) -> Tuple[float, float, float, float]:
    """Log mean, variance (divisor k - 1), skewness and kurtosis from central moments."""
    if k == 0:
        log_mean = np.nan
    log_variance = log_skewness = log_kurtosis = np.nan
    if k >= 2:
        if c2 > _CONSTANT * max(raw2, np.finfo(float).tiny):
            log_variance = c2 * k / (k - 1)
            log_skewness = c3 / c2 ** 1.5
            log_kurtosis = c4 / (c2 * c2)
        else:  # all logs equal (or c2 is NaN)
            log_variance = 0.0
    return log_mean, log_variance, log_skewness, log_kurtosis


def stats_from_values(values, unit: AnalysisUnit) -> ArmStats:
    """
    ArmStats of one arm's values, missing values dropped; per transaction zero values are
    dropped too (rows are orders, as in ``ContinuousMetricEngine``).
    """
    x = np.asarray(values, dtype=float)
    x = x[~np.isnan(x)]
    if unit == AnalysisUnit.PER_TRANSACTION:
        x = x[x != 0]
    n = int(x.size)
    pos = x[x > 0]
    k = int(pos.size)
    mean = float(x.mean()) if n else np.nan
    variance = float(x.var(ddof=1)) if n >= 2 else np.nan
    if k:
        logs = np.log(pos)
        m = float(logs.mean())
        d = logs - m
        c2, c3, c4 = (float(np.mean(d ** j)) for j in (2, 3, 4))
        raw2 = float(np.mean(logs ** 2))
    else:
        m = c2 = c3 = c4 = raw2 = np.nan
    return ArmStats(n, k, int(np.count_nonzero(x < 0)), mean, variance,
                    *_log_moments(k, m, c2, c3, c4, raw2))


def stats_from_sums(sums, unit: AnalysisUnit) -> ArmStats:
    """
    ArmStats from one arm's sums (a mapping with the keys of SUM_COLUMNS). The values' variance
    comes from sum_sq - n mean^2, and the logs' central moments from their raw power sums, which
    loses digits only when the logs' spread is tiny next to their mean.

    Raises:
        ValueError: If the counts are not whole and non-negative, positive and negative units
            exceed the units, or per transaction there are zero-value units (they are not
            orders: leave them out of the sums).
    """
    counts = []
    for name in ("units", "positive_units", "negative_units"):
        value = float(sums[name])
        if not (value >= 0 and value == int(value)):
            raise ValueError(
                f"{name} must be a whole number at least 0, got {sums[name]!r}.")
        counts.append(int(value))
    n, k, neg = counts
    if k + neg > n:
        raise ValueError("positive_units and negative_units together exceed units.")
    if unit == AnalysisUnit.PER_TRANSACTION and k + neg != n:
        raise ValueError(
            "Per transaction every unit is an order with a non-zero value: units must equal "
            "positive_units + negative_units."
        )
    s, sq = float(sums["sum"]), float(sums["sum_sq"])
    mean = s / n if n else np.nan
    variance = max(sq - n * mean * mean, 0.0) / (n - 1) if n >= 2 else np.nan
    if k:
        r1, r2, r3, r4 = (float(sums[c]) / k for c in SUM_COLUMNS[5:])
        c2 = r2 - r1 * r1
        c3 = r3 - 3.0 * r1 * r2 + 2.0 * r1 ** 3
        c4 = r4 - 4.0 * r1 * r3 + 6.0 * r1 * r1 * r2 - 3.0 * r1 ** 4
        log = _log_moments(k, r1, c2, c3, c4, r2)
    else:
        log = (np.nan,) * 4
    return ArmStats(n, k, neg, mean, variance, *log)


def check_p_value(arms: Sequence[ArmStats]) -> Optional[float]:
    """
    The smallest p-value over the arms of D'Agostino's K^2 on the logs of the positive values;
    None when the check cannot be made: an arm has a negative value, fewer than CHECK_MIN_N
    positive values, or logs that are all equal.
    """
    if any(a.negative or a.positive < CHECK_MIN_N or not a.log_variance > 0 for a in arms):
        return None
    return float(min(dagostino_k2(a.positive, a.log_skewness, a.log_kurtosis)[1] for a in arms))


def looks_lognormal(arms: Sequence[ArmStats]) -> bool:
    """
    The rule of ``foe.continuous.paths.looks_lognormal`` on ArmStats: no negative value, at least
    CHECK_MIN_N positive values with logs that are not all equal, and D'Agostino's K^2 on the
    logs not rejecting at ``check_level(len(arms))``, in every arm.
    """
    p = check_p_value(arms)
    return p is not None and not p < check_level(len(arms))


__all__ = ["ArmStats", "SUM_COLUMNS", "check_p_value", "looks_lognormal", "stats_from_sums",
           "stats_from_values"]
