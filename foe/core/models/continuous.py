"""Continuous metric analysis models."""

from enum import Enum
from typing import List, Optional, Dict, Any
from pydantic import Field, ConfigDict

from foe.core.models.base import SCHEMA_VERSION, FoeModel, SchemaVersion

from foe.core.models.continuous_options import AnalysisUnit, ContinuousApproach
from foe.core.models.flags import RiskFlags
from foe.core.models.settings import AnalysisSettingsField


class VarianceScaling(str, Enum):
    r"""
    How the treatment group's variance is assumed to relate to the control's
    when planning a continuous-metric test (sample size / power).

    EQUAL
        Homoscedastic: treatment variance == control variance (the standard
        two-sample default).
    CV_CONSTANT
        The lift scales the mean and holds the coefficient of variation fixed,
        so the treatment variance grows as \(\sigma^2 (1 + r)^2\). For a positive
        lift this is the more conservative choice (more sample / less power).
    """

    EQUAL = "equal"
    CV_CONSTANT = "cv_constant"


class ContinuousMetricConfig(FoeModel):
    """
    Settings envelope for a continuous-metric comparison.

    The row-level data itself is passed to the engine as a ``pandas.DataFrame``
    (a SQL/CSV export), not through this model: encoding hundreds of thousands
    of rows as JSON would be wasteful and is the wrong shape for distributional
    analysis. This frozen model is the JSON-serializable contract carrying only
    the settings that select and parameterize the test.
    """

    model_config = ConfigDict(frozen=True)

    kpi: str = Field(..., description="Name of the numeric metric column to test.")
    group_col: str = Field(
        default="experience_variant_label",
        description="Name of the categorical variant column.",
    )
    approach: ContinuousApproach = ContinuousApproach.HEURISTIC
    unit: AnalysisUnit = AnalysisUnit.PER_TRANSACTION
    control_label: Optional[str] = Field(
        default=None,
        description=(
            "Control variant for the comparisons against the control (post-hoc "
            "rows with 3+ groups, mean_comparisons); required by the ratio test "
            "(unit_col, per transaction) with 3+ groups."
        ),
    )
    alpha: float = Field(
        default=0.05,
        gt=0.0,
        lt=1.0,
        description="Significance threshold.",
    )
    count_max_unique: int = Field(
        default=50,
        gt=0,
        description=(
            "Heuristic path only: a KPI with at most this many distinct "
            "non-negative-integer values is treated as a discrete count metric "
            "(e.g. items/tickets per buyer) and routed to Negative Binomial "
            "regression instead of the normality/variance decision tree."
        ),
    )
    count_max_unique_ratio: float = Field(
        default=0.05,
        gt=0.0,
        lt=1.0,
        description=(
            "Heuristic path only: a KPI is still treated as a count metric if "
            "its distinct-value-to-row-count ratio falls below this threshold, "
            "even when it exceeds count_max_unique (relevant for large datasets "
            "where a genuine count metric can have many distinct values in "
            "absolute terms while remaining a tiny fraction of total rows)."
        ),
    )
    zero_inflation_threshold: float = Field(
        default=0.5,
        gt=0.0,
        le=1.0,
        description=(
            "Per-visitor analysis only: when at least this share of rows is "
            "zero (e.g. visitors who did not buy), the result also carries a "
            "two-part breakdown (two_part): a test of conversion and a test "
            "of mean spend per buyer, next to the test of means per visitor. "
            "On the heuristic route the rank test is then not reported as the "
            "distribution test, because on mostly-zero data it mainly "
            "compares conversion. Not applied to count KPIs routed to "
            "Negative Binomial regression, which model the zeros themselves."
        ),
    )
    unit_col: Optional[str] = Field(
        default=None,
        description=(
            "Column with the randomisation unit's id (e.g. the user id). Per "
            "transaction, the metric is then the ratio of totals per arm "
            "(e.g. revenue over orders) and is tested with the delta method, "
            "which allows for several correlated orders per unit. Per visitor, "
            "rows are first summed per unit. Without it, every row is taken "
            "as an independent unit."
        ),
    )


class RatioSums(FoeModel):
    """
    One arm's sufficient sums for a ratio metric over randomisation units.

    Per unit i, S_i is the numerator (e.g. its revenue) and N_i the denominator
    (e.g. its number of orders). Units without orders may be left out: they
    change none of the sums except ``units``, and the test does not depend on
    them (the ratio and its variance are invariant to them; see
    docs/dev/derivations/ratio-metrics.md).
    """

    model_config = ConfigDict(frozen=True)

    label: str = Field(..., description="The arm's label.")
    units: int = Field(..., ge=2, description="K: the number of units with N_i > 0.")
    sum_numerator: float = Field(..., description="Sum of S_i.")
    sum_denominator: float = Field(..., gt=0.0, description="Sum of N_i.")
    sum_numerator_sq: float = Field(..., ge=0.0, description="Sum of S_i squared.")
    sum_denominator_sq: float = Field(..., gt=0.0, description="Sum of N_i squared.")
    sum_cross: float = Field(..., description="Sum of S_i times N_i.")


class PairwiseComparisonResult(FoeModel):
    """
    One pairwise post-hoc comparison, "group_a vs group_b".

    Shared by every post-hoc the continuous engine runs:

    * vs control, Bonferroni-adjusted (group_a the treatment, group_b the
      control): Welch t-test of means (Gamma and two-part hurdle on the
      log scale, Negative Binomial counts on the count scale; ``mean_diff``
      is populated, positive t means a higher treatment mean) or LRT
      (``run_gamma_posthoc``'s distribution LRT; the Negative Binomial
      post-hoc before 3.2.0).
    * All-pairs after the heuristic global test: Tukey HSD (after standard
      ANOVA), Games-Howell (after Welch's ANOVA, including on non-normal
      data), Dunn (after Kruskal-Wallis, the fallback when normality could
      not be tested or Welch failed; Bonferroni-adjusted). group_a is the
      later label in sort order, group_b the earlier one (the "B-A"
      convention).

    ``mean_diff`` is always mean(group_a) - mean(group_b), populated for
    Tukey, Games-Howell and the Gamma Welch test of means. ``ci_low`` /
    ``ci_high`` are the family-wise interval on it, for Tukey and
    Games-Howell only.

    ``p_value`` is the unadjusted pairwise p-value where the method has one
    (LRT, Wald z, Dunn). Tukey and Games-Howell adjust through the studentized range
    distribution itself and have no separate unadjusted p-value, so for those
    ``p_value == p_adj``.
    """

    model_config = ConfigDict(frozen=True)

    comparison: str
    group_a: str
    group_b: str
    statistic: float
    statistic_name: str  # "LR", "q", "t" or "z"
    p_value: float = Field(..., ge=0.0, le=1.0)
    p_adj: float = Field(..., ge=0.0, le=1.0)
    adjustment: str  # "bonferroni", "tukey" or "games-howell"
    is_significant: bool
    mean_diff: Optional[float] = None
    ci_low: Optional[float] = None
    ci_high: Optional[float] = None

    # --- Deprecated aliases (pre-PairwiseComparisonResult field names) ---

    @property
    def lrt_stat(self) -> float:
        """Deprecated: use ``statistic``."""
        return self.statistic

    @property
    def p_adj_bonferroni(self) -> float:
        """Deprecated: use ``p_adj`` (and check ``adjustment``)."""
        if self.adjustment != "bonferroni":
            raise AttributeError(
                f"p_adj_bonferroni is undefined for a {self.adjustment!r}-adjusted "
                "comparison; use p_adj."
            )
        return self.p_adj


class MeanComparison(FoeModel):
    """
    One challenger's mean against the control's, with intervals for the
    difference and the ratio of the means.

    Reported by the lognormal test of means (``method`` "lognormal"): the
    estimates are the lognormal model's means (per visitor: conversion share
    times mean spend per buyer), and the intervals are equal-tailed
    percentiles of the generalized variables the test draws, at
    ``confidence_level`` = 1 - alpha for each comparison (not adjusted for
    the number of challengers; the post-hoc rows carry the Bonferroni
    intervals). The difference interval excludes 0 exactly when the ratio
    interval excludes 1.

    Also reported by the delta-method test of ratios of totals (``method``
    "delta", per transaction with ``unit_col``): the means are the ratios of
    totals, the difference interval is the Wald interval and the ratio
    interval Fieller's, which is (-inf, inf) when the control's ratio is not
    distinguishable from 0. Both are at 1 - alpha, unadjusted.

    The other routes report the sample means with ``method`` "welch" (Welch's t-test, also for
    count KPIs), "pooled" (the t-test with the ANOVA's variance) or "gamma" (Welch's test on the
    log-means of the Gamma route). For "welch" and "pooled" the ratio interval is Fieller's, as
    above. For "gamma" the ratio interval comes from the test and the difference interval from
    the delta method.

    ``p_value`` is the pair's two-sided p-value, not adjusted for the number of challengers; with
    two variants it is the result's own. None in results from FOE versions before it was added.
    """

    model_config = ConfigDict(frozen=True)

    variant: str
    control: str
    method: str
    confidence_level: float = Field(..., gt=0.0, lt=1.0)
    mean_variant: float
    mean_control: float
    mean_diff: float
    ci_low: float
    ci_high: float
    ratio: float
    ratio_ci_low: float
    ratio_ci_high: float
    p_value: Optional[float] = Field(
        default=None, ge=0.0, le=1.0,
        description="Two-sided p-value of this pair, not adjusted for the number of challengers.",
    )


# Deprecated alias: the LRT post-hocs used to return GammaPosthocResult.
GammaPosthocResult = PairwiseComparisonResult


class OutlierDetectionResult(FoeModel):
    """
    Output of ``ContinuousMetricEngine.detect_outliers``.

    ``mask`` is positionally aligned with the input frame's rows. Rows that
    were not considered (missing KPI, or zero with ``exclude_zeros``) are
    always False.
    """

    model_config = ConfigDict(frozen=True)

    mask: List[bool]
    method: str  # "studentized_residual", "per_variant_sd" or "none"
    n_considered: int
    n_outliers: int


class TwoPartResult(FoeModel):
    """
    Two-part breakdown of a zero-inflated per-visitor KPI: mean per visitor
    = conversion rate x mean spend per buyer, with a test on each part.

    The conversion test is Pearson's chi-squared test of equal conversion
    rates (variants - 1 df). The spend test is a test of means on the
    positive values only: Welch's ANOVA ("F") on the heuristic route, the
    Gamma GLM Welch test of log-means ("F", a dispersion per variant) on the
    Gamma route. Its fields are
    None when it could not be computed (e.g. a variant with fewer than two
    buyers). Neither part names a winner on its own.
    """

    model_config = ConfigDict(frozen=True)

    zero_share: float = Field(..., ge=0.0, le=1.0)
    conversion_test_name: str
    conversion_statistic: float
    conversion_p_value: float = Field(..., ge=0.0, le=1.0)
    conversion_is_significant: bool
    # Share of rows with a positive value, per variant.
    conversion_rates: Dict[str, float]
    spend_test_name: str
    spend_test_statistic_name: str  # "F" ("Wald" before 3.2.0)
    spend_statistic: Optional[float] = None
    spend_p_value: Optional[float] = Field(None, ge=0.0, le=1.0)
    spend_is_significant: Optional[bool] = None
    # Mean of the positive values, per variant (variants with buyers only).
    spend_means: Dict[str, float] = Field(default_factory=dict)


class ContinuousMetricResult(FoeModel):
    """
    Standardized, JSON-serializable output for a continuous-metric comparison.
    Replaces the previous loose result dict.
    """

    model_config = ConfigDict(frozen=True)

    kpi: str
    approach_used: ContinuousApproach
    unit: AnalysisUnit
    test_name: str
    p_value: float = Field(..., ge=0.0, le=1.0)
    is_significant: bool
    # Global test statistic: "F" (ANOVA, Welch), "H" (Kruskal-Wallis),
    # "U" (Mann-Whitney, for the first group in sort order). The Gamma route
    # (Welch's F on the log-means) and the Negative Binomial route (Welch's
    # ANOVA on the counts) also report "F"; before 3.2.0 they reported "Wald"
    # and "LR". None when the model could not be fit.
    test_statistic: Optional[float] = None
    test_statistic_name: Optional[str] = None
    # Heuristic path only: "eta_squared" (standard ANOVA), "partial_eta_squared"
    # (Welch, including the non-normal branch; equals eta squared in a one-way
    # design); the rank-test sizes below only when a rank test is the main test
    # (fewer than 20 rows, or Welch not computable), "eta_squared_h"
    # (Kruskal-Wallis, (H - k + 1) / (n - k) clamped to [0, 1]) or "rank_biserial" (Mann-Whitney: 1 - 2U / (n1 * n2),
    # positive when the second group in sort order tends to be larger).
    effect_size: Optional[float] = None
    effect_size_name: Optional[str] = None
    # Diagnostics are only populated for the normality/variance heuristic
    # branch; None under Gamma and under the Negative Binomial count-data path.
    is_normal: Optional[bool] = None
    is_homogeneous: Optional[bool] = None
    # D'Agostino K^2 on the OLS residuals (None below 20 residuals) and
    # Levene (median-centred).
    normality_stat: Optional[float] = None
    normality_p: Optional[float] = None
    levene_stat: Optional[float] = None
    levene_p: Optional[float] = None
    summary_stats: List[Dict[str, Any]] = Field(default_factory=list)
    posthoc_results: Optional[List[PairwiseComparisonResult]] = None
    # Human-readable name of the post-hoc that produced posthoc_results.
    posthoc_test_name: Optional[str] = None
    conclusion: str = ""
    # Negative-Binomial dispersion parameter (alpha); populated only when the
    # heuristic path's count-data gate routes to Negative Binomial regression.
    # 0.0 when the counts are equi-/underdispersed and the fit sits at the
    # Poisson boundary (alpha -> 0).
    dispersion_alpha: Optional[float] = None
    # Variance / mean of the KPI; Negative Binomial path only (> 1 indicates
    # overdispersion relative to Poisson).
    variance_mean_ratio: Optional[float] = None
    # Secondary "distribution test", reported next to the test of means and
    # never used to name a winner (None when not computed):
    # * Gamma route: p_value / is_significant / test_statistic ("F", Welch's
    #   test on the log-means) are the test of equal means in a Gamma GLM with
    #   log link and a Pearson dispersion per variant; per visitor the mean is
    #   conversion x spend (two-part hurdle). The distribution test is the
    #   likelihood-ratio test in which every group gets its own Gamma shape and
    #   scale (and conversion rate per visitor): it is also significant when
    #   only the shape or spread differs.
    # * Heuristic route, non-normal data: p_value is Welch's ANOVA (a test of
    #   means); the distribution test is the rank test (Mann-Whitney U for 2
    #   groups, Kruskal-Wallis for 3+), which asks whether values in one group
    #   tend to be larger -- not whether its mean is higher. Its effect size
    #   (rank_biserial / eta_squared_h) is in distribution_effect_size. Not
    #   reported when the rank test is the main test (fewer than 20 rows, or
    #   Welch not computable) or the data are zero-inflated (see two_part).
    distribution_test_name: Optional[str] = None
    distribution_test_statistic: Optional[float] = None  # LR, or H / U
    distribution_p_value: Optional[float] = Field(None, ge=0.0, le=1.0)
    distribution_is_significant: Optional[bool] = None
    distribution_effect_size: Optional[float] = None
    distribution_effect_size_name: Optional[str] = None
    # Kolmogorov-Smirnov p-value of each variant's positive values against
    # its own fitted Gamma (variants with 20+ positive values only).
    gof_p_values: Optional[Dict[str, float]] = None
    # Per visitor, when the zero share is at or above the config's
    # zero_inflation_threshold (and the KPI is not routed to Negative
    # Binomial): tests of conversion and of mean spend per buyer.
    two_part: Optional[TwoPartResult] = None
    # With a control_label, on every route that tests means: each challenger vs
    # the control with an unadjusted p-value and intervals for the difference
    # and the ratio of the means; ``method`` says which test. None when a rank
    # test replaced the test of means or the test could not be computed. Pass
    # the rows (per visitor) to run_business_case to project from them.
    mean_comparisons: Optional[List[MeanComparison]] = None
    # Non-fatal interpretive notices (e.g. dropped zero rows, no zeros found).
    warnings: List[str] = Field(default_factory=list)
    risk_flags: RiskFlags
    analysis_settings: AnalysisSettingsField
    schema_version: SchemaVersion = Field(
        default=SCHEMA_VERSION,
        description="Version of the result contract; see docs/stability.md.",
    )
