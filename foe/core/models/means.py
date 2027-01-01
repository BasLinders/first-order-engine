"""
Input and result of the fixed-horizon test of a mean per visitor from sums (roadmap item A12;
design note docs/dev/design/continuous-primary.md).
"""

import math
from enum import Enum
from typing import Any, Optional, Tuple

import numpy as np
from pydantic import ConfigDict, Field, model_validator

from foe.core.models.base import SCHEMA_VERSION, FoeModel, SchemaVersion
from foe.core.models.bayesian_options import MeanRoute
from foe.core.models.flags import RiskFlags
from foe.core.models.settings import AnalysisSettings

LOG_SUMS = ("sum_log", "sum_log_sq", "sum_log_cube", "sum_log_fourth")
# Relative room for rounding when a sum is checked against another.
_ROUNDING = 1e-9


def check_sums(who: str, units: int, positive: int, negative: int, total: float,
               squares: float) -> None:
    """Refuses a sum and a sum of squares that no data can produce with these visitors."""
    k = positive + negative
    if k > units:
        raise ValueError(
            f"{who}: positive_units and negative_units together exceed units.")
    if total ** 2 > k * squares * (1.0 + _ROUNDING):
        raise ValueError(
            f"{who}: sum_sq ({squares}) is too small for a sum of {total} over "
            f"{k} visitors with a non-zero total. sum_sq adds the square of each "
            "visitor's total."
        )
    if k == 0 and squares > 0:
        raise ValueError(
            f"{who}: a non-zero sum_sq without a visitor with a non-zero total.")
    if k > 0 and not squares > 0:
        raise ValueError(f"{who}: visitors with a non-zero total but sum_sq 0.")
    if (negative == 0 and positive > 0 and not total > 0) or (
        positive == 0 and negative > 0 and not total < 0
    ):
        raise ValueError(f"{who}: the sign of sum contradicts the numbers of visitors.")


class ArmValues(FoeModel):
    """
    One arm's sums for ``analyze(values=...)``: MeanSums' fields without the counts, which are the
    call's ``visitors`` and ``conversions`` (the visitors with a positive total).
    """

    model_config = ConfigDict(frozen=True, allow_inf_nan=False, extra="forbid")

    sum: float = Field(..., description="Sum of the visitors' totals y.")
    sum_sq: float = Field(
        ..., ge=0.0, description="Sum of y^2: each visitor's total, squared."
    )
    negative_units: int = Field(
        default=0, ge=0, description="Visitors with a negative total (refunds)."
    )
    sum_log: Optional[float] = Field(
        default=None, description="Sum of the natural log of y over y > 0."
    )
    sum_log_sq: Optional[float] = Field(
        default=None, description="Sum of log(y)^2 over y > 0.")
    sum_log_cube: Optional[float] = Field(
        default=None, description="Sum of log(y)^3 over y > 0.")
    sum_log_fourth: Optional[float] = Field(
        default=None, description="Sum of log(y)^4 over y > 0."
    )


class MeanSums(FoeModel):
    """
    One arm's sums over its visitors' totals y, for a mean per visitor (revenue per visitor).

    ``sum_sq`` squares each visitor's total: a visitor who buys twice adds (y1 + y2)^2, not
    y1^2 + y2^2. The four sums of natural logs are over the positive totals; without them the
    lognormal test is not available and Welch's test is used.
    """

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    label: str = Field(..., min_length=1, description="The arm's label.")
    units: int = Field(..., ge=2,
                       description="Every visitor of the arm, also those at 0.")
    positive_units: int = Field(..., ge=0,
                                description="Visitors with a positive total.")
    negative_units: int = Field(
        default=0, ge=0, description="Visitors with a negative total (refunds)."
    )
    sum: float = Field(..., description="Sum of y.")
    sum_sq: float = Field(..., ge=0.0, description="Sum of y^2.")
    sum_log: Optional[float] = Field(
        default=None, description="Sum of log(y) over y > 0.")
    sum_log_sq: Optional[float] = Field(
        default=None, description="Sum of log(y)^2 over y > 0.")
    sum_log_cube: Optional[float] = Field(
        default=None, description="Sum of log(y)^3 over y > 0.")
    sum_log_fourth: Optional[float] = Field(
        default=None, description="Sum of log(y)^4 over y > 0."
    )

    @property
    def has_logs(self) -> bool:
        """Whether the sums of logs are given."""
        return self.sum_log is not None

    @model_validator(mode="after")
    def _possible(self) -> "MeanSums":
        """Refuses sums that no data can produce."""
        who = f"Variant '{self.label}'"
        check_sums(who, self.units, self.positive_units, self.negative_units, self.sum,
                   self.sum_sq)
        logs = [getattr(self, name) for name in LOG_SUMS]
        if all(v is None for v in logs):
            return self
        if any(v is None for v in logs):
            raise ValueError(f"{who}: give all of {', '.join(LOG_SUMS)}, or none.")
        self._possible_logs(who, *logs)
        return self

    def _possible_logs(self, who: str, s1: float, s2: float, s3: float, s4: float) -> None:
        k = self.positive_units
        if k == 0:
            if any((s1, s2, s3, s4)):
                raise ValueError(
                    f"{who}: sums of logs without a visitor with a positive total.")
            return
        # Cauchy-Schwarz: (sum l)^2 <= k sum l^2, (sum l^2)^2 <= k sum l^4,
        # (sum l^3)^2 <= sum l^2 sum l^4.
        room = 1.0 + _ROUNDING
        if s1 * s1 > k * s2 * room or s2 * s2 > k * s4 * room or s3 * s3 > s2 * s4 * room:
            raise ValueError(f"{who}: the sums of logs contradict each other.")
        if self.negative_units == 0:
            # Jensen: the mean log is at most the log of the mean
            most = math.log(self.sum / k)
            if s1 / k > most + _ROUNDING * max(1.0, abs(most)):
                raise ValueError(
                    f"{who}: sum_log is too large for sum: the mean of log(y) cannot exceed the "
                    "log of the mean of y. sum_log is over the natural logs of the positive totals."
                )

    @classmethod
    def from_values(cls, label: str, values: Any) -> "MeanSums":
        """The sums of one arm's visitors' totals, one value per visitor (0 without one)."""
        x = np.asarray(values, dtype=float)
        if not np.isfinite(x).all():
            raise ValueError(
                f"Variant '{label}': values must be finite; give 0 for no total.")
        logs = np.log(x[x > 0])
        return cls(
            label=label, units=x.size, positive_units=logs.size,
            negative_units=int(np.count_nonzero(x < 0)),
            sum=float(x.sum()), sum_sq=float((x * x).sum()),
            **{name: float((logs ** j).sum()) for j, name in enumerate(LOG_SUMS, 1)},
        )


def interval_side(ci: Tuple[float, float]) -> float:
    """
    The side of 0 an interval lies on, as a signed number: its midpoint, infinite for a one-sided
    interval, 0 when both ends are infinite. Unlike an end's own sign it does not flip when an end
    of a simulated interval is a rounding away from 0.
    """
    total = ci[0] + ci[1]
    return 0.0 if math.isnan(total) else total / 2.0


class RouteReason(str, Enum):
    """
    Why a test of means took its route.

    GIVEN
        The caller named the route.
    CHECK_PASSED
        Every arm's positive totals look lognormal: the lognormal test.
    CHECK_FAILED
        Some arm's positive totals do not: Welch's test.
    CHECK_NOT_POSSIBLE
        An arm has a negative total, too few positive ones (fewer than 8) or positive totals that
        are all equal: Welch's test.
    NO_LOG_SUMS
        The sums of logs were not given: Welch's test.
    """

    GIVEN = "given"
    CHECK_PASSED = "check_passed"
    CHECK_FAILED = "check_failed"
    CHECK_NOT_POSSIBLE = "check_not_possible"
    NO_LOG_SUMS = "no_log_sums"


class MeanTestResult(FoeModel):
    """
    One challenger's mean per visitor against the control's, tested at a fixed horizon.

    ``route`` names the test: "normal" is Welch's test of the sample means, "lognormal" the
    generalized test of the means under a share of buyers and a lognormal spend per buyer. On the
    route "lognormal" ``mean`` and ``control_mean`` are that model's estimates, not the sample
    means. ``p_value`` is not adjusted for the number of challengers: ``is_significant`` compares
    it with ``analysis_settings.alpha_per_comparison``, and the intervals are at that level.
    """

    variant_label: str
    control_label: str
    route: MeanRoute
    route_reason: RouteReason
    check_p_value: Optional[float] = Field(
        default=None,
        description=(
            "Smallest p-value over the arms of the normality check on the logs of the positive "
            "totals; None when it was not or could not be made."
        ),
    )
    mean: float = Field(..., description="The challenger's estimated mean per visitor.")
    control_mean: float = Field(...,
                                description="The control's estimated mean per visitor.")
    absolute_diff: float = Field(..., description="mean - control_mean")
    uplift: Optional[float] = Field(
        ...,
        description=(
            "Relative lift (absolute_diff / control_mean). None when the control mean is not "
            "positive, where a relative lift has no meaning."
        ),
    )
    p_value: float = Field(..., ge=0.0, le=1.0)
    is_significant: bool
    ci_diff: Tuple[float, float] = Field(
        ...,
        description=(
            "Interval for the difference at alpha_per_comparison. One-sided tests have an "
            "unbounded side, as in FrequentistResult; (-inf, inf) without a variance."
        ),
    )
    ci_relative: Optional[Tuple[float, float]] = Field(
        default=None,
        description=(
            "Interval for uplift, at the same level and direction. (-inf, inf) when the control "
            "mean is too imprecise to bound a ratio (relative_interval_unbounded). None when "
            "uplift is None."
        ),
    )
    ci_relative_method: Optional[str] = Field(
        default=None,
        description="'fieller' or 'generalized' (route lognormal); None without ci_relative.",
    )
    conclusion: str
    risk_flags: RiskFlags
    analysis_settings: AnalysisSettings
    schema_version: SchemaVersion = Field(
        default=SCHEMA_VERSION, description="Result contract version; see docs/stability.md."
    )


__all__ = ["LOG_SUMS", "ArmValues", "MeanSums", "MeanTestResult", "RouteReason", "check_sums",
           "interval_side"]
