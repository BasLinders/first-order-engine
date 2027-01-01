"""The result of ``aa_check`` (roadmap item A7; design note docs/dev/design/aa-checks.md)."""

from enum import Enum
from typing import List, Optional, Tuple

from pydantic import Field

from foe.core.models.base import SCHEMA_VERSION, FoeModel, SchemaVersion
from foe.core.models.flags import RiskFlags
from foe.core.models.rows import SrmCheck
from foe.core.models.settings import AnalysisSettings
from foe.core.models.units import UnitCheck


class AAPeriod(str, Enum):
    """
    What the rows of an A/A check are.

    EXPERIMENT
        A live A/A test: identical variants, assigned and measured by the testing tool.
    PRE_PERIOD
        The users of an experiment, with what they did before it started.
    """

    EXPERIMENT = "experiment"
    PRE_PERIOD = "pre_period"


class AAStatus(str, Enum):
    """
    What an A/A check found.

    PROBLEM_FOUND
        The assignment or the measurement is at fault: a sample ratio mismatch, an outcome missing
        more often in one variant, or, in a live A/A test, users in several variants.
    DIFFERENCE_FOUND
        None of these, but a metric differs between the variants. Chance does this in a share
        ``alpha`` of the correct setups.
    NO_PROBLEM_FOUND
        Neither. ``smallest_detectable_loss`` says what could have gone unnoticed.
    """

    PROBLEM_FOUND = "problem_found"
    DIFFERENCE_FOUND = "difference_found"
    NO_PROBLEM_FOUND = "no_problem_found"


class AATest(str, Enum):
    """
    A test of an A/A check.

    SCORE
        The score test of two rates, as ``FrequentistEngine.run_synthesis``.
    WELCH
        Welch's test of two means.
    LOGNORMAL
        The lognormal test of two means, as ``ContinuousMetricEngine.mean_test_from_sums``.
    """

    SCORE = "score"
    WELCH = "welch"
    LOGNORMAL = "lognormal"


class ResampleUnit(str, Enum):
    """What the resampled test takes as one independent observation: a unit, or each of its rows."""

    UNIT = "unit"
    ROW = "row"


class AAMetricRow(FoeModel):
    """One metric of one variant against the control's, per unit."""

    metric: str
    variant_label: str
    control_label: str
    test: AATest
    units: int = Field(..., ge=0, description="The variant's units in the test.")
    control_units: int = Field(..., ge=0)
    estimate: float = Field(
        ..., description="Mean total per unit; the share of units for a metric of 0 and 1."
    )
    control_estimate: float
    absolute_diff: float = Field(..., description="estimate - control_estimate")
    ci_diff: Tuple[float, float] = Field(
        ..., description="Interval for the difference at analysis_settings.alpha_per_comparison."
    )
    p_value: float = Field(..., ge=0.0, le=1.0, description="Of this test alone.")
    adjusted_p_value: float = Field(
        ..., ge=0.0, le=1.0, description="Holm's, over every metric and variant."
    )
    is_different: bool = Field(...,
                               description="adjusted_p_value below analysis_settings.alpha.")


class ResampledRate(FoeModel):
    """
    How often a test finds a difference on this metric when the units are assigned at random: an
    estimate of the test's false-positive rate, at ``analysis_settings.alpha`` without a correction.
    """

    metric: str
    variant_label: str
    control_label: str
    test: AATest
    resample_per: ResampleUnit
    resamples: int = Field(..., ge=1)
    rejections: int = Field(..., ge=0)
    rate: float = Field(..., ge=0.0, le=1.0, description="rejections / resamples")
    ci_rate: Tuple[float,
        float] = Field(..., description="Wilson's 95% interval for the rate.")
    p_value: float = Field(
        ..., ge=0.0, le=1.0, description="Exact binomial test against a rate of at most alpha."
    )
    is_above_alpha: bool = Field(..., description="p_value below 0.01.")


class AACheck(FoeModel):
    """
    An A/A check: the assignment of the units, the sizes of the variants, every metric compared
    between them, and on request the false-positive rate of the tests on these data.
    """

    period: AAPeriod
    status: AAStatus
    variants: List[str] = Field(..., min_length=2,
                                description="The first is the control.")
    units: UnitCheck
    srm: SrmCheck = Field(..., description="On the units seen in one variant only.")
    smallest_detectable_loss: Optional[float] = Field(
        ..., gt=0.0, lt=1.0,
        description=(
            "Smallest share of one variant's units whose loss the sample ratio check finds with "
            "80% power. None when it would not find the loss of a whole variant that often."
        ),
    )
    metrics: List[AAMetricRow] = Field(...,
                                       description="One per metric and challenger.")
    resampling: List[ResampledRate] = Field(
        default_factory=list, description="One per metric and challenger, when asked for."
    )
    conclusion: str
    risk_flags: RiskFlags
    analysis_settings: AnalysisSettings
    schema_version: SchemaVersion = Field(
        default=SCHEMA_VERSION, description="Result contract version; see docs/stability.md."
    )


__all__ = ["AACheck", "AAMetricRow", "AAPeriod", "AAStatus", "AATest", "ResampleUnit",
           "ResampledRate"]
