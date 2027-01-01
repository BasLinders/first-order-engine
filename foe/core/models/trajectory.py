"""
Sequential and group-sequential trajectories (roadmap item A4a): the results that were
DataFrames before FOE 3.0, one model per challenger with one row per look.

``to_arrays()`` gives one NumPy array per look field; ``to_frame()`` gives a DataFrame with one
row per look, for callers that used the old DataFrame.
"""

import datetime
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd
from pydantic import Field

from foe.core.models.base import SCHEMA_VERSION, FoeModel, SchemaVersion
from foe.core.models.flags import RiskFlags
from foe.core.models.sequential_options import GroupSequentialStatus, SequentialStatus
from foe.core.models.settings import AnalysisSettings

# Variant labels come from the caller's data: strings, or integers.
Label = Union[str, int]
# The caller's measurement_date values: dates, timestamps, integers or strings.
LookDate = Union[datetime.datetime, datetime.date, int, str]

_SETTINGS = "How this result was computed (AnalysisSettings)."
_DATE = (
    "The caller's measurement_date, as given. An ISO date string reads back from JSON as a "
    "date, and an ISO timestamp as a datetime."
)


class SequentialLook(FoeModel):
    """One look (date) of a mixture sequential test (mSPRT)."""

    measurement_date: LookDate = Field(..., description=_DATE)
    visitors: int = Field(..., description="Cumulative visitors of the challenger.")
    conversions: int = Field(...,
                             description="Cumulative conversions of the challenger.")
    control_visitors: Optional[int] = Field(
        default=None, description="None in a one-sample test.")
    control_conversions: Optional[int] = Field(
        default=None, description="None in a one-sample test."
    )
    llr: float = Field(..., description="Log of the mixture likelihood ratio.")
    upper_bound: float = Field(...,
                               description="Success boundary on the LLR (Bonferroni).")
    lower_bound: float = Field(..., description="Futility boundary on the LLR.")
    observed_diff: float = Field(
        ..., description="Challenger rate minus control rate (or minus baseline_cr)."
    )
    power: float = Field(...,
                         description="Approximate power at this look (optimistic).")
    est_beta: float = Field(..., description="1 - power.")
    status: SequentialStatus
    always_valid_p_value: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            "Always-valid p-value: min(1, min over looks so far of exp(-llr)), unadjusted; "
            "compare it with analysis_settings.alpha_per_comparison. None in results saved "
            "before it existed."
        ),
    )
    ci_diff_low: Optional[float] = Field(
        default=None,
        description=(
            "Lower end of the always-valid confidence interval for the difference (challenger "
            "rate minus control rate, or minus baseline_cr), at level 1 - "
            "alpha_per_comparison; the intersection of the looks so far."
        ),
    )
    ci_diff_high: Optional[float] = Field(
        default=None, description="Upper end of the always-valid interval for the difference."
    )


class GroupSequentialLook(FoeModel):
    """One look (date) of a group-sequential test."""

    measurement_date: LookDate = Field(..., description=_DATE)
    visitors: int = Field(..., description="Cumulative visitors of the challenger.")
    conversions: int = Field(...,
                             description="Cumulative conversions of the challenger.")
    control_visitors: Optional[int] = Field(
        default=None, description="None in a one-sample test.")
    control_conversions: Optional[int] = Field(
        default=None, description="None in a one-sample test."
    )
    information_fraction: float = Field(
        ..., description="Spending time t = min(visitors / max_visitors, 1)."
    )
    z_score: float = Field(
        ...,
        description=(
            "Skewness-corrected score Z (challenger minus control, or minus baseline_cr), "
            "the statistic compared with z_bound."
        ),
    )
    alpha_spent: float = Field(...,
                               description="Cumulative alpha spent by the last look.")
    z_bound: float = Field(
        ...,
        description=(
            "Boundary c: reject when |z| >= c (two-sided), z >= c (greater) or z <= -c "
            "(less). Infinity before the first alpha is spent."
        ),
    )
    status: GroupSequentialStatus
    ci_diff_low: Optional[float] = Field(
        default=None,
        description=(
            "Lower end of the repeated confidence interval for the difference (challenger rate "
            "minus control rate, or minus baseline_cr) at this look's boundary; -1 for the open "
            "side of a one-sided test, and before any alpha is spent."
        ),
    )
    ci_diff_high: Optional[float] = Field(
        default=None,
        description="Upper end of the repeated interval for the difference; 1 when open.",
    )
    ci_relative_low: Optional[float] = Field(
        default=None,
        description=(
            "Lower end of the repeated interval for the relative lift (challenger rate / "
            "control rate - 1, or / baseline_cr - 1); -1 when open."
        ),
    )
    ci_relative_high: Optional[float] = Field(
        default=None,
        description="Upper end of the repeated interval for the relative lift; inf when open.",
    )


_RATIO_ONLY = "None but for a ratio."
_COVARIATE_ONLY = "None but for an adjusted mean."


class _MeanSums(FoeModel):
    """The cumulative sums of one look of a sequential test of a mean or ratio metric."""

    measurement_date: LookDate = Field(..., description=_DATE)
    units: int = Field(...,
                       description="Cumulative units (visitors, or buyers) of the challenger.")
    sum: float = Field(...,
                       description="Sum over the challenger's units of their value to date.")
    sum_sq: float = Field(
        ..., description="Sum of the squares of the units' values to date (not of daily values)."
    )
    sum_denominator: Optional[float] = Field(
        default=None, description="Ratio: sum of the units' denominators (orders). " + _RATIO_ONLY
    )
    sum_denominator_sq: Optional[float] = Field(
        default=None, description="Ratio: sum of the squared denominators. " + _RATIO_ONLY
    )
    sum_cross: Optional[float] = Field(
        default=None, description="Ratio: sum of value times denominator. " + _RATIO_ONLY
    )
    sum_covariate: Optional[float] = Field(
        default=None,
        description="Adjusted mean: sum of the units' pre-period covariate. " + _COVARIATE_ONLY,
    )
    sum_covariate_sq: Optional[float] = Field(
        default=None, description="Adjusted mean: sum of the squared covariate. " + _COVARIATE_ONLY
    )
    sum_covariate_cross: Optional[float] = Field(
        default=None,
        description="Adjusted mean: sum of covariate times value to date. " + _COVARIATE_ONLY,
    )
    control_units: int = Field(..., description="Cumulative units of the control.")
    control_sum: float
    control_sum_sq: float
    control_sum_denominator: Optional[float] = None
    control_sum_denominator_sq: Optional[float] = None
    control_sum_cross: Optional[float] = None
    control_sum_covariate: Optional[float] = None
    control_sum_covariate_sq: Optional[float] = None
    control_sum_covariate_cross: Optional[float] = None
    estimate: Optional[float] = Field(
        default=None,
        description=(
            "The challenger's mean per unit (sum / units), ratio (sum / sum_denominator) or "
            "adjusted mean (Lin's fitted mean at the covariate mean over both arms); None "
            "without units or with a zero denominator."
        ),
    )
    control_estimate: Optional[float] = Field(
        default=None, description="The control's mean or ratio; None when not defined."
    )
    observed_diff: float = Field(
        ..., description="estimate - control_estimate; 0 when either is not defined."
    )
    variance: Optional[float] = Field(
        default=None,
        description=(
            "Variance of observed_diff: Welch's s²/n per arm, the delta-method variance of "
            "each ratio, summed, or for an adjusted mean the residual variances per arm plus "
            "the covariate mean's term. None when an arm has fewer than 2 units or no "
            "denominator."
        ),
    )


class SequentialMeanLook(_MeanSums):
    """One look (date) of a mixture sequential test (mSPRT) of a mean or ratio metric."""

    llr: float = Field(...,
                       description="Log of the mixture likelihood ratio; 0 without variance.")
    upper_bound: float = Field(...,
                               description="Success boundary on the LLR (Bonferroni).")
    lower_bound: float = Field(..., description="Futility boundary on the LLR.")
    power: float = Field(...,
                         description="Approximate power at this look (optimistic).")
    est_beta: float = Field(..., description="1 - power.")
    status: SequentialStatus
    always_valid_p_value: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description=(
            "Always-valid p-value: min(1, min over looks so far of exp(-llr)), unadjusted; "
            "compare it with analysis_settings.alpha_per_comparison."
        ),
    )
    ci_diff_low: float = Field(
        ...,
        description=(
            "Lower end of the always-valid interval for the difference in means (or ratios) at "
            "level 1 - alpha_per_comparison, the intersection of the looks so far; -inf before "
            "any look with a variance."
        ),
    )
    ci_diff_high: float = Field(
        ..., description="Upper end of the always-valid interval for the difference; inf when open."
    )


class GroupSequentialMeanLook(_MeanSums):
    """One look (date) of a group-sequential test of a mean or ratio metric."""

    information_fraction: float = Field(
        ..., description="Spending time t = min((units + control_units) / max_units, 1)."
    )
    z_score: float = Field(
        ...,
        description="observed_diff / sqrt(variance), compared with z_bound; 0 without variance.",
    )
    alpha_spent: float = Field(...,
                               description="Cumulative alpha spent by the last look.")
    z_bound: float = Field(
        ...,
        description=(
            "Boundary c: reject when |z| >= c (two-sided), z >= c (greater) or z <= -c "
            "(less). Infinity before the first alpha is spent."
        ),
    )
    status: GroupSequentialStatus
    ci_diff_low: float = Field(
        ...,
        description=(
            "Lower end of the repeated interval for the difference at this look's boundary, "
            "observed_diff - z_bound * sqrt(variance); -inf on the open side of a one-sided "
            "test, before any alpha is spent and without variance."
        ),
    )
    ci_diff_high: float = Field(
        ..., description="Upper end of the repeated interval for the difference; inf when open."
    )
    ci_relative_low: float = Field(
        ...,
        description=(
            "Lower end of the repeated interval for the relative lift (estimate / "
            "control_estimate - 1), Fieller's at z_bound; -inf when open or unbounded."
        ),
    )
    ci_relative_high: float = Field(
        ..., description="Upper end of the repeated interval for the relative lift; inf when open."
    )


class _Trajectory(FoeModel):
    variant_name: Label
    control_name: Optional[Label] = Field(
        default=None, description="None in a one-sample test.")
    baseline_cr: Optional[float] = Field(
        default=None, description="Fixed baseline rate of a one-sample test."
    )
    risk_flags: RiskFlags
    analysis_settings: AnalysisSettings = Field(..., description=_SETTINGS)
    schema_version: SchemaVersion = Field(
        default=SCHEMA_VERSION, description="Result contract version; see docs/stability.md."
    )

    @property
    def final(self):
        """The last look."""
        return self.looks[-1]

    def to_arrays(self) -> Dict[str, np.ndarray]:
        """One array per look field, in look order (status and dates as object arrays)."""
        rows = [look.model_dump() for look in self.looks]
        out: Dict[str, np.ndarray] = {}
        for name in type(self.looks[0]).model_fields:
            values = [row[name] for row in rows]
            if name in ("measurement_date", "status"):
                out[name] = np.array(
                    [v.value if hasattr(v, "value") else v for v in values], dtype=object
                )
            else:
                out[name] = np.array(
                    [np.nan if v is None else v for v in values], dtype=float
                )
        return out

    def to_frame(self) -> pd.DataFrame:
        """One row per look, with ``variant_name`` as the first column."""
        frame = pd.DataFrame([look.model_dump(mode="python") for look in self.looks])
        frame["status"] = frame["status"].map(lambda s: s.value)
        frame.insert(0, "variant_name", self.variant_name)
        return frame


class SequentialTrajectory(_Trajectory):
    """One challenger of ``SequentialEngine.process_test_trajectory``."""

    looks: List[SequentialLook] = Field(..., min_length=1)


class GroupSequentialTrajectory(_Trajectory):
    """One challenger of ``GSDEngine.process_test_trajectory``."""

    looks: List[GroupSequentialLook] = Field(..., min_length=1)
    repeated_p_value: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            "Repeated p-value at the look the result rests on: the stopping look, or else the "
            "last look evaluated; the smallest level at which that look rejects. Unadjusted: "
            "compare it with analysis_settings.alpha_per_comparison. None in results saved "
            "before it existed."
        ),
    )


class _MeanTrajectory(_Trajectory):
    control_name: Label = Field(...,
                                description="The control the challenger is compared with.")


class SequentialMeanTrajectory(_MeanTrajectory):
    """One challenger of ``SequentialEngine.process_mean_trajectory``."""

    looks: List[SequentialMeanLook] = Field(..., min_length=1)


class GroupSequentialMeanTrajectory(_MeanTrajectory):
    """One challenger of ``GSDEngine.process_mean_trajectory``."""

    looks: List[GroupSequentialMeanLook] = Field(..., min_length=1)
    repeated_p_value: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description=(
            "Repeated p-value at the look the result rests on: the stopping look, or else the "
            "last look evaluated; the smallest level at which that look rejects. Unadjusted: "
            "compare it with analysis_settings.alpha_per_comparison."
        ),
    )


__all__ = [
    "GroupSequentialLook",
    "GroupSequentialMeanLook",
    "GroupSequentialMeanTrajectory",
    "GroupSequentialTrajectory",
    "SequentialLook",
    "SequentialMeanLook",
    "SequentialMeanTrajectory",
    "SequentialTrajectory",
]
