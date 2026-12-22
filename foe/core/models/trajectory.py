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
    conversions: int = Field(..., description="Cumulative conversions of the challenger.")
    control_visitors: Optional[int] = Field(default=None, description="None in a one-sample test.")
    control_conversions: Optional[int] = Field(
        default=None, description="None in a one-sample test."
    )
    llr: float = Field(..., description="Log of the mixture likelihood ratio.")
    upper_bound: float = Field(..., description="Success boundary on the LLR (Bonferroni).")
    lower_bound: float = Field(..., description="Futility boundary on the LLR.")
    observed_diff: float = Field(
        ..., description="Challenger rate minus control rate (or minus baseline_cr)."
    )
    power: float = Field(..., description="Approximate power at this look (optimistic).")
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
    conversions: int = Field(..., description="Cumulative conversions of the challenger.")
    control_visitors: Optional[int] = Field(default=None, description="None in a one-sample test.")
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
    alpha_spent: float = Field(..., description="Cumulative alpha spent by the last look.")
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


class _Trajectory(FoeModel):
    variant_name: Label
    control_name: Optional[Label] = Field(default=None, description="None in a one-sample test.")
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


__all__ = [
    "GroupSequentialLook",
    "GroupSequentialTrajectory",
    "SequentialLook",
    "SequentialTrajectory",
]
