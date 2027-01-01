"""Result model of the tests on one sample and on paired samples (roadmap item C8.1)."""

import math
from enum import Enum
from typing import Any, Dict, Optional, Tuple

import numpy as np
from pydantic import Field

from foe.core.models.base import SCHEMA_VERSION, FoeModel, SchemaVersion
from foe.core.models.common import AlternativeHypothesis
from foe.core.models.flags import RiskFlags
from foe.core.models.settings import AnalysisSettings


class SampleEstimand(str, Enum):
    """What a sample test is about."""

    RATE = "rate"
    MEAN = "mean"
    PAIRED_RATE_DIFFERENCE = "paired_rate_difference"
    PAIRED_MEAN_DIFFERENCE = "paired_mean_difference"


class SampleTestMethod(str, Enum):
    """The test that produced the p-value."""

    SCORE = "score"  # one rate: Laud's corrected score
    EXACT = "exact"  # one rate: Clopper-Pearson; paired rates: exact conditional
    MID_P = "mid-p"
    T = "t"  # one-sample t, or t on the paired differences
    LOGNORMAL = "lognormal"  # Krishnamoorthy and Mathew's generalized test
    TANGO = "tango"  # paired rates: Tango's score test (McNemar's at 0)


class SampleTestResult(FoeModel):
    """
    One hypothesis test on a sample (``foe.hypothesis``): the estimate, an interval that
    inverts the test at level 1 - alpha (a one-sided test gives the matching one-sided bound),
    the p-value and the statistic. See docs/sample-tests.md.
    """

    estimand: SampleEstimand
    method: SampleTestMethod
    alternative: AlternativeHypothesis
    alpha: float = Field(..., gt=0.0, lt=1.0)
    null_value: float = Field(...,
                              description="The value under the null hypothesis, as given.")
    n: int = Field(..., description="Units (one-sample tests) or pairs (paired tests).")
    estimate: float
    ci: Optional[Tuple[float, float]] = Field(
        default=None,
        description=(
            "Interval for the estimand at 1 - alpha: two-sided, or (bound, Infinity) for "
            "'greater' and (-Infinity, bound) for 'less' (rates: 1 and 0, or 1 and -1 for a "
            "paired difference, as the ends). None without a test (insufficient_variance)."
        ),
    )
    p_value: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, description="None without a test (insufficient_variance)."
    )
    statistic: Optional[float] = Field(
        default=None,
        description=(
            "z (score, Tango), t, or the generalized variable's plug-in log mean minus "
            "log(null_value) (lognormal); None for the exact and mid-p tests and without a test."
        ),
    )
    is_significant: bool = Field(...,
                                 description="p_value < alpha; False without a test.")
    risk_flags: RiskFlags
    diagnostics: Dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "How the method was chosen and computed: for a mean the route's check "
            "(check_p_value, positive_values, unit), draws and seed; for paired rates the "
            "discordant counts b and c and the interval's method."
        ),
    )
    conclusion: str
    analysis_settings: AnalysisSettings
    schema_version: SchemaVersion = Field(
        default=SCHEMA_VERSION, description="Result contract version; see docs/stability.md."
    )

    def to_arrays(self) -> Dict[str, np.ndarray]:
        """The numeric fields as one-element float arrays; ``ci`` as ``ci_lower`` and
        ``ci_upper``; None as NaN; ``is_significant`` as 0.0 / 1.0."""

        def num(v):
            return np.array([math.nan if v is None else float(v)], dtype=float)

        lo, hi = self.ci if self.ci is not None else (None, None)
        return {
            "estimate": num(self.estimate),
            "ci_lower": num(lo),
            "ci_upper": num(hi),
            "p_value": num(self.p_value),
            "statistic": num(self.statistic),
            "null_value": num(self.null_value),
            "alpha": num(self.alpha),
            "n": num(self.n),
            "is_significant": num(self.is_significant),
        }


__all__ = ["SampleEstimand", "SampleTestMethod", "SampleTestResult"]
