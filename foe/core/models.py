from enum import Enum
from datetime import date
from typing import Annotated, List, Optional, Tuple, Dict, Any, Union
from pydantic import AfterValidator, BaseModel, Field, ConfigDict, model_validator

from foe.core.validators import validate_experiment_data


# --- Frequentist ---

class AlternativeHypothesis(str, Enum):
    """Matches the 'tail' logic; string-based for clean JSON serialization."""

    TWO_SIDED = "two-sided"
    GREATER = "greater"
    LESS = "less"


# --- Bayesian ---
# BusinessCaseInput is defined before BayesianResult so that BayesianResult
# can reference it directly without requiring a forward reference or model_rebuild().


class BusinessCaseInput(BaseModel):
    """Inputs for Bayesian risk and business case assessment."""

    model_config = ConfigDict(frozen=True)

    # Dict safely maps variant labels to their AOVs over an API boundary.
    aovs: Dict[str, float] = Field(
        ..., description="Mapping of variant labels to Average Order Value"
    )
    runtime_days: int = Field(..., gt=0)
    projection_period: int = Field(
        default=183, gt=0, description="Projection period in days (default: 6 months)"
    )
    alpha_prior: float = Field(
        default=1.0, gt=0.0,
        description=(
            "Beta prior alpha for every arm's conversion rate in "
            "run_monetary_projection, used when no beta_prior argument is passed."
        ),
    )
    beta_prior: float = Field(
        default=1.0, gt=0.0,
        description=(
            "Beta prior beta for every arm's conversion rate in "
            "run_monetary_projection, used when no beta_prior argument is passed."
        ),
    )


class ExperimentInput(BaseModel):
    """The raw data and settings for the Axiom Synthesis Engine."""

    model_config = ConfigDict(frozen=True)

    visitors: List[int] = Field(
        ..., description="List of visitor counts per variant", min_length=2
    )
    conversions: List[int] = Field(
        ..., description="List of conversion counts per variant", min_length=2
    )
    alternative: AlternativeHypothesis = AlternativeHypothesis.TWO_SIDED
    confidence_level: float = Field(default=0.95, gt=0.0, lt=1.0)
    reduction_factor: float = Field(
        default=1.0,
        description=(
            "Variance scaling factor φ. Values below 1.0 shrink standard errors "
            "(stable process); above 1.0 inflate them (overdispersion). Produced by "
            "apply_cuped, run_lin_adjustment, or calculate_aggregate_variance_factor."
        ),
    )
    labels: Optional[List[str]] = Field(
        default=None,
        description="Names of the variants (e.g., ['Control', 'Treatment'])"
    )
    biz_case: Optional[BusinessCaseInput] = Field(
        default=None,
        description="Optional business case for monetary risk projections (Bayesian only)"
    )

    @model_validator(mode="after")
    def check_statistical_soundness(self) -> "ExperimentInput":
        # ValueError is converted to a clean 422 API error.
        validate_experiment_data(self.visitors, self.conversions)
        return self


class FrequentistResult(BaseModel):
    """
    Standardized output for a single variant comparison.
    The Engine returns a List[FrequentistResult] for multi-variant tests.
    """

    model_config = ConfigDict(frozen=True)

    variant_label: str
    control_label: str
    conversion_rate: float
    standard_error: float
    p_value: float = Field(..., ge=0.0, le=1.0)
    uplift: Optional[float] = Field(
        ...,
        description=(
            "Relative lift vs control. None when the control conversion rate is "
            "0, where relative lift is undefined."
        ),
    )
    is_significant: bool
    ci_diff: Tuple[float, float] = Field(
        ...,
        description=(
            "Confidence interval bounds for the difference (lower, upper). "
            "One-sided tests produce an unbounded interval: GREATER yields "
            "(lower, inf) and LESS yields (-inf, upper)."
        ),
    )
    conclusion: str = Field(
        ..., description="Definitive, UI-agnostic summary of the result"
    )
    lower_bound_diff: Optional[float] = None
    is_non_inferior: Optional[bool] = None
    warning: Optional[str] = Field(
        default=None,
        description=(
            "Set when the result relied on a fallback method, e.g. both arms at "
            "0% or 100% conversion, where the unpooled standard error is zero."
        ),
    )


class BoschlooResult(BaseModel):
    """
    Output of BoschlooEngine for a single challenger-vs-control comparison.
    Separate from FrequentistResult so the exact test can evolve independently
    of the z-test contract.
    """

    model_config = ConfigDict(frozen=True)

    variant_label: str
    control_label: str
    control_rate: float
    conversion_rate: float
    absolute_diff: float = Field(..., description="conversion_rate - control_rate")
    uplift: Optional[float] = Field(
        ...,
        description=(
            "Relative lift (absolute_diff / control_rate). None when the control "
            "rate is 0, where relative lift is undefined."
        ),
    )
    p_value: float = Field(..., ge=0.0, le=1.0)
    alpha: float = Field(
        ..., description="Significance level used, Šidák-adjusted for A/B/n tests."
    )
    is_significant: bool
    ci_diff: Tuple[float, float] = Field(
        ...,
        description=(
            "Newcombe hybrid-score interval for absolute_diff at the same alpha. "
            "Not an inversion of Boschloo's test, so in rare borderline cases it "
            "can disagree with is_significant. One-sided tests produce an "
            "unbounded side, as in FrequentistResult."
        ),
    )
    test_method: str = "boschloo_exact"
    ci_method: str = "newcombe_hybrid_score"
    conclusion: str


class DecisionRiskResult(BaseModel):
    """
    Output of foe.frequentist.risk.assess_risk: the false-positive and
    false-negative risk of one comparison, with the assumptions used, so a UI
    or export can state them ("prior 10%, power 80%").
    """

    model_config = ConfigDict(frozen=True)

    p_value: float = Field(..., ge=0.0, le=1.0)
    alternative: AlternativeHypothesis
    alpha: float = Field(..., gt=0.0, lt=1.0, description="Per-comparison alpha used.")
    power: float = Field(
        ..., gt=0.0, lt=1.0, description="Planned power at the pre-specified MDE."
    )
    prior: float = Field(
        ..., ge=0.0, le=1.0, description="P(H1): prior probability of a real effect."
    )
    is_significant: bool = Field(..., description="p_value < alpha.")
    fpr: float = Field(
        ...,
        description=(
            "Standard false-positive risk ('p <= alpha' approach): P(H0 | significant). "
            "Identical for every significant result at a given alpha, power and "
            "prior, so it is context, not evidence about this result."
        ),
    )
    fndr: float = Field(
        ..., description="False-negative discovery rate: P(H1 | not significant)."
    )
    fpr_at_p: Optional[float] = Field(
        default=None,
        description=(
            "False-positive risk at the observed p-value (Colquhoun 2017, "
            "'p-equals' approach). Weighs the strength of the evidence. None "
            "when the result is not significant."
        ),
    )


class BayesianResult(BaseModel):
    """Standardized output for a single Bayesian variant comparison."""

    model_config = ConfigDict(frozen=True)

    variant_label: str
    control_label: str
    prob_being_best: float
    prob_beat_control: float
    expected_uplift: float
    expected_loss: float
    conclusion: str
    effective_sample_size: Optional[float] = Field(
        default=None,
        description=(
            "Kish effective sample size of the lift-prior importance weights. "
            "Equals n_samples without a lift prior; a small fraction of "
            "n_samples means the estimates carry more Monte Carlo error."
        ),
    )
    n_samples: Optional[int] = None
    prior_alphas: Optional[List[float]] = None
    prior_betas: Optional[List[float]] = None
    biz_case: Optional[BusinessCaseInput] = None


# --- Continuous metric analysis ---


class AnalysisUnit(str, Enum):
    """
    The unit one row of the metric represents. Determines zero handling and,
    for the Gamma family, which likelihood model is used.

    PER_VISITOR
        Rows are visitors; non-buyers count as 0 and are kept. Captures both
        conversion-rate and spend effects. The Gamma path uses a two-part
        (hurdle) model: Bernoulli(convert) x Gamma(spend | convert).
    PER_TRANSACTION
        Rows are orders; zero-value rows are excluded. Measures order value
        among buyers only. The Gamma path uses a single Gamma per variant.
    """

    PER_VISITOR = "per_visitor"
    PER_TRANSACTION = "per_transaction"


class ContinuousApproach(str, Enum):
    """Which analysis path the engine should take."""

    HEURISTIC = "heuristic"          # normality/variance decision tree
    GAMMA_GLM = "gamma"              # Gamma / two-part likelihood-ratio test


class VarianceScaling(str, Enum):
    """
    How the treatment group's variance is assumed to relate to the control's
    when planning a continuous-metric test (sample size / power).

    EQUAL
        Homoscedastic: treatment variance == control variance (the standard
        two-sample default).
    CV_CONSTANT
        The lift scales the mean and holds the coefficient of variation fixed,
        so the treatment variance grows as sigma**2 * (1 + r)**2. For a positive
        lift this is the more conservative choice (more sample / less power).
    """

    EQUAL = "equal"
    CV_CONSTANT = "cv_constant"


class ContinuousMetricConfig(BaseModel):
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
        description="Control variant for Gamma/Negative-Binomial post-hoc pairwise comparisons (3+ groups).",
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


class PairwiseComparisonResult(BaseModel):
    """
    One pairwise post-hoc comparison, "group_a vs group_b".

    Shared by every post-hoc the continuous engine runs:

    * LRT vs control (Gamma, two-part hurdle, Negative Binomial): group_a is
      the treatment, group_b the control, Bonferroni-adjusted.
    * All-pairs after the heuristic global test: Tukey HSD (after standard
      ANOVA), Games-Howell (after Welch's ANOVA), Dunn (after Kruskal-Wallis,
      Bonferroni-adjusted). group_a is the later label in sort order, group_b
      the earlier one (R's ``TukeyHSD`` "B-A" convention).

    ``mean_diff`` is always mean(group_a) - mean(group_b), and ``ci_low`` /
    ``ci_high`` are the family-wise interval on it. Both are populated for
    Tukey and Games-Howell only.

    ``p_value`` is the unadjusted pairwise p-value where the method has one
    (LRT, Dunn). Tukey and Games-Howell adjust through the studentized range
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


# Deprecated alias: the LRT post-hocs used to return GammaPosthocResult.
GammaPosthocResult = PairwiseComparisonResult


class OutlierDetectionResult(BaseModel):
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


class ContinuousMetricResult(BaseModel):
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
    # "U" (Mann-Whitney, for the first group in sort order) or "LR" (Gamma,
    # hurdle, Negative Binomial). None when the model could not be fit.
    test_statistic: Optional[float] = None
    test_statistic_name: Optional[str] = None
    # Heuristic path only: "eta_squared" (standard ANOVA), "partial_eta_squared"
    # (Welch; equals eta squared in a one-way design), "eta_squared_h"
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
    # Non-fatal interpretive notices (e.g. dropped zero rows, no zeros found).
    warnings: List[str] = Field(default_factory=list)


# --- Sequential ---


class SequentialDataPoint(BaseModel):
    """A single time-series data point for sequential testing algorithms."""

    model_config = ConfigDict(frozen=True)

    date: date
    variant_name: str
    visitors: int = Field(..., ge=0)
    conversions: int = Field(..., ge=0)

    @model_validator(mode="after")
    def check_conversions_within_visitors(self) -> "SequentialDataPoint":
        if self.conversions > self.visitors:
            raise ValueError(
                f"conversions ({self.conversions}) cannot exceed "
                f"visitors ({self.visitors}) for variant '{self.variant_name}' "
                f"on {self.date}."
            )
        return self


class SequentialConfig(BaseModel):
    """Configuration for sequential boundary calculations."""

    model_config = ConfigDict(frozen=True)

    alpha: float = Field(default=0.05, gt=0.0, lt=1.0, description="Type I error rate.")
    # Renamed from 'beta' to avoid ambiguity with the Beta distribution
    # parameter (beta_prior) used elsewhere in the codebase.
    type_ii_error: float = Field(
        default=0.20, gt=0.0, lt=1.0, description="Type II error rate (1 - power)."
    )
    tau: float = Field(
        default=0.01,
        gt=0.0,
        description="Expected difference or threshold",
    )
    num_variants: int = Field(default=1, ge=1)
    max_visitors: int = Field(default=10000, gt=0)
    p0: Optional[float] = Field(
        default=None,
        description="Base rate for one-sample tests",
    )


# --- Forecasting ---


class ForecastGranularity(str, Enum):
    """Resampling frequency applied to the data before Prophet ever sees it."""

    DAILY = "daily"
    WEEKLY = "weekly"
    MONTHLY = "monthly"


class GrowthMode(str, Enum):
    """
    Prophet's trend curve. LOGISTIC is an available option, not a default:
    it requires a concrete capacity ceiling (`cap`) and should only be used
    when one genuinely exists (e.g. a venue's physical capacity).
    """

    LINEAR = "linear"
    LOGISTIC = "logistic"


class SeasonalityMode(str, Enum):
    """
    ADDITIVE: seasonal swings stay a constant absolute size regardless of
    trend. MULTIPLICATIVE: seasonal swings scale with the trend (e.g. a
    growing business's summer peak grows too).
    """

    ADDITIVE = "additive"
    MULTIPLICATIVE = "multiplicative"


class CustomHoliday(BaseModel):
    """
    A single user-defined holiday or event row, merged with any other
    custom rows into the one dataframe Prophet expects via its `holidays`
    parameter. Lets Prophet treat this date as an exception to normal
    seasonality (e.g. a park's own event day, a closure, a promotion).
    """

    model_config = ConfigDict(frozen=True)

    holiday: str = Field(..., min_length=1, description="Name of the holiday/event.")
    ds: date
    lower_window: int = Field(
        default=0, le=0,
        description="Days before `ds` also treated as part of the event (<= 0)."
    )
    upper_window: int = Field(
        default=0, ge=0,
        description="Days after `ds` also treated as part of the event (>= 0)."
    )


class ForecastingEngineConfig(BaseModel):
    """
    Settings envelope for ForecastingEngine.fit(). Fully validated at
    construction time so a caller building this from a UI form gets
    immediate, specific feedback instead of a failure deep inside Prophet.

    The row-level history itself is passed to the engine as a
    ``pandas.DataFrame``, not through this model, for the same reason as
    ContinuousMetricConfig: it is the wrong shape for a JSON settings
    contract.
    """

    model_config = ConfigDict(frozen=True)

    date_col: str = Field(..., description="Name of the date column in the input data.")
    conversions_col: Optional[str] = Field(
        default=None, description="Column to forecast as 'conversions'."
    )
    revenue_col: Optional[str] = Field(
        default=None, description="Column to forecast as 'revenue'."
    )

    granularity: ForecastGranularity = ForecastGranularity.DAILY
    periods: int = Field(
        ...,
        gt=0,
        description="Future steps to forecast, in the chosen granularity's units.",
    )

    growth: GrowthMode = GrowthMode.LINEAR
    cap: Optional[float] = Field(
        default=None, description="Required saturating maximum when growth='logistic'."
    )
    floor: Optional[float] = Field(
        default=None, description="Optional saturating minimum when growth='logistic'."
    )

    seasonality_mode: SeasonalityMode = SeasonalityMode.MULTIPLICATIVE

    holidays: List[CustomHoliday] = Field(
        default_factory=list,
        description="Custom holidays/events merged into Prophet's holidays dataframe.",
    )

    regressors: List[str] = Field(
        default_factory=list,
        description=(
            "Column names in the input data to add as Prophet regressors. "
            "Fully opt-in -- nothing is added automatically, including weather."
        ),
    )

    interval_width: float = Field(default=0.95, gt=0.0, lt=1.0)

    cv_horizon_periods: Optional[int] = Field(
        default=None,
        gt=0,
        description=(
            "Cross-validation horizon, in the chosen granularity's units. "
            "Defaults to `periods` when omitted; cross-validation is skipped "
            "entirely (not run and not faked) when history is too short for "
            "it to mean anything."
        ),
    )

    @model_validator(mode="after")
    def check_targets_and_growth(self) -> "ForecastingEngineConfig":
        if not self.conversions_col and not self.revenue_col:
            raise ValueError(
                "At least one of conversions_col or revenue_col must be set."
            )
        if self.conversions_col and self.conversions_col == self.revenue_col:
            raise ValueError("conversions_col and revenue_col must be different columns.")
        if self.growth == GrowthMode.LOGISTIC:
            if self.cap is None:
                raise ValueError("cap is required when growth='logistic'.")
            if self.floor is not None and self.floor >= self.cap:
                raise ValueError(f"floor ({self.floor}) must be less than cap ({self.cap}).")
        return self


class ForecastPoint(BaseModel):
    """One row of a Prophet forecast, JSON-serializable."""

    model_config = ConfigDict(frozen=True)

    ds: date
    yhat: float
    yhat_lower: float
    yhat_upper: float


class ForecastCVMetrics(BaseModel):
    """Aggregate cross-validation metrics (Prophet's performance_metrics, averaged across cutoffs)."""

    model_config = ConfigDict(frozen=True)

    mape: float = Field(..., ge=0.0)
    rmse: float = Field(..., ge=0.0)
    horizon_periods: int = Field(..., gt=0)


class SingleTargetForecast(BaseModel):
    """Forecast output for one target series (conversions or revenue)."""

    model_config = ConfigDict(frozen=True)

    target: str
    forecast: List[ForecastPoint]
    components: Dict[str, List[Dict[str, Any]]] = Field(
        default_factory=dict,
        description=(
            "Component breakdown records (trend/seasonalities/holidays/"
            "regressors), keyed by component name, for the 'why' behind "
            "the forecast shape."
        ),
    )
    cv_metrics: Optional[ForecastCVMetrics] = None
    warnings: List[str] = Field(default_factory=list)
    conclusion: str = ""


class ForecastingResult(BaseModel):
    """
    Standardized output of ForecastingEngine.fit(). Holds one
    SingleTargetForecast per requested target: conversions and revenue are
    fit as two independent Prophet models rather than one derived from the
    other (see foe.forecasting.operations module docstring for why).
    """

    model_config = ConfigDict(frozen=True)

    granularity: ForecastGranularity
    targets: Dict[str, SingleTargetForecast]
    conclusion: str


# --- Data extraction (BigQuery / GA4) ---
#
# foe.data is a deliberate, opt-in exception to this package's "no I/O"
# design (see README): it is gated behind the `foe[bigquery]` extra and
# isolated from every stats engine above. The models below describe *what*
# to extract and *how to shape it*; like ContinuousMetricConfig and
# ForecastingEngineConfig, they never carry row-level data themselves --
# that stays a pandas.DataFrame, produced by DataEngine and handed to the
# relevant engine (PretestEngine, ForecastingEngine, or an external
# process-mining tool) exactly like a hand-built CSV would be.


class BQConnectionConfig(BaseModel):
    """Identifies which BigQuery project/dataset a DataEngine reads from."""

    model_config = ConfigDict(frozen=True)

    project: str = Field(..., min_length=1)
    dataset: str = Field(
        ..., min_length=1, description="GA4 export dataset, e.g. 'analytics_123456789'."
    )
    location: Optional[str] = Field(
        default=None,
        description="BigQuery job location (e.g. 'EU', 'US'). Auto-detected from the dataset when omitted.",
    )


class DateRange(BaseModel):
    """An inclusive start/end date pair for a GA4 events_* extraction."""

    model_config = ConfigDict(frozen=True)

    start_date: date
    end_date: date

    @model_validator(mode="after")
    def check_order(self) -> "DateRange":
        if self.start_date > self.end_date:
            raise ValueError(
                f"start_date ({self.start_date}) must be on or before end_date ({self.end_date})."
            )
        return self


class QueryCostEstimate(BaseModel):
    """Result of a BigQuery dry run: a bytes/cost estimate, no rows returned."""

    model_config = ConfigDict(frozen=True)

    bytes_processed: int = Field(..., ge=0)
    gb_processed: float = Field(..., ge=0.0)
    display: str = Field(..., description="Human-readable size, e.g. '482.3 MB'.")
    free_tier_pct: float = Field(
        ..., ge=0.0, description="Percent of the 1 TB monthly free tier this query would consume."
    )
    is_dml: bool = Field(
        default=False,
        description=(
            "True if the dry run failed because the SQL is a DDL/DML script "
            "(dry run only estimates pure SELECT queries) -- see SequentialExtractionParams."
        ),
    )
    error: Optional[str] = None


class UsageReport(BaseModel):
    """Monthly BigQuery free-tier usage, from INFORMATION_SCHEMA.JOBS_BY_PROJECT."""

    model_config = ConfigDict(frozen=True)

    used_bytes: int = Field(..., ge=0)
    used_gb: float = Field(..., ge=0.0)
    used_display: str
    remaining_bytes: int = Field(..., ge=0)
    remaining_gb: float = Field(..., ge=0.0)
    remaining_display: str
    used_pct: float = Field(..., ge=0.0, le=100.0)
    free_tier_bytes: int = Field(..., gt=0)
    permission_denied: bool = Field(
        default=False,
        description="True if the caller lacks bigquery.jobs.list on the project (usage could not be read).",
    )
    error: Optional[str] = None


class MatchStrategy(str, Enum):
    """How a raw GA4 event-param string is matched against a known variant string."""

    EXACT = "exact"
    LIKE = "like"


class UserFilterType(str, Enum):
    """
    Scopes an extraction to a subset of users. CONTAINS/REGEX match a
    page_view's page_location; EVENT matches users who fired a named event
    at least once during the date range -- more robust than a URL match
    whenever the URL itself can't differentiate page types.
    """

    CONTAINS = "contains"
    REGEX = "regex"
    EVENT = "event"


class DeviceFilter(str, Enum):
    """
    Restricts an extraction to one GA4 device.category. ALL (the default)
    applies no filter. Event-level builders (baseline, time series, event
    log) keep only events from that device; experiment builders keep only
    users whose first experiment exposure happened on it (continuous keeps
    its long-standing primary-device rule -- see ContinuousExtractionParams).
    """

    ALL = "all"
    DESKTOP = "desktop"
    MOBILE = "mobile"


_DEVICE_FILTER_DESCRIPTION = (
    "Restrict to one device category ('desktop' or 'mobile'). 'all' (default) applies no filter."
)
_COUNTRY_FILTER_DESCRIPTION = (
    "Restrict to one country, matched case-insensitively against GA4's geo.country -- an "
    "English country name such as 'Netherlands' or 'United States', not an ISO code. "
    "'all' (default) applies no filter."
)
_EVENT_SEGMENT_NOTE = " Applied per event: only events matching the filter are counted."
_EXPOSURE_SEGMENT_NOTE = (
    " Applied per user, on the user's first experiment exposure -- a pre-treatment attribute, "
    "so a user exposed on one device/country who converts on another keeps that conversion."
)


class KpiEvent(BaseModel):
    """
    Maps a GA4 event -- optionally narrowed by one event_params condition --
    to a named KPI: the number of users who fired it. The mapping step that
    lets any site (ecommerce, SaaS, lead-gen) define its own KPIs instead of
    the builders' built-in ecommerce ones. Examples:

      KpiEvent(name="signups", event_name="sign_up")
      KpiEvent(name="trial_starts", event_name="begin_trial")
      KpiEvent(name="pricing_views", event_name="page_view",
               param_key="page_location", param_value="/pricing")

    Each KPI comes out as a column named kpi_<name> (the prefix keeps it
    clear of every built-in column); the baseline's aggregate shape adds
    total_/mobile_/desktop_ in front, like its other columns. In experiment
    exports it respects post_exposure_filter like the built-in KPIs do.
    """

    model_config = ConfigDict(frozen=True)

    name: str = Field(
        ...,
        pattern=r"^[A-Za-z][A-Za-z0-9_]{0,59}$",
        description="KPI name (letters, digits, underscore); the output column is kpi_<name>.",
    )
    event_name: str = Field(..., min_length=1, description="GA4 event_name that counts toward this KPI.")
    param_key: Optional[str] = Field(
        default=None,
        pattern=r"^[A-Za-z0-9_]+$",
        description="Optional event_params key to narrow the event by (e.g. 'page_location').",
    )
    param_value: Optional[str] = Field(
        default=None,
        min_length=1,
        description="Value param_key's string_value must match -- required together with param_key.",
    )
    param_match: MatchStrategy = Field(
        default=MatchStrategy.LIKE,
        description="'like' (default): param_value is a substring. 'exact': whole-value match.",
    )

    @model_validator(mode="after")
    def check_param_key_and_value_together(self) -> "KpiEvent":
        if (self.param_key is None) != (self.param_value is None):
            raise ValueError("param_key and param_value must be given together (or neither).")
        return self

    @property
    def column(self) -> str:
        return f"kpi_{self.name}"


def _check_unique_kpi_names(kpis: List[KpiEvent]) -> List[KpiEvent]:
    # BigQuery column names are case-insensitive, so 'Signups' and 'signups' collide.
    seen = set()
    for k in kpis:
        key = k.name.lower()
        if key in seen:
            raise ValueError(f"custom_kpis has two KPIs named '{k.name}' (names are case-insensitive).")
        seen.add(key)
    return kpis


CustomKpis = Annotated[List[KpiEvent], AfterValidator(_check_unique_kpi_names)]


class RevenueSource(str, Enum):
    """
    Where revenue/transactions are read from on the revenue event.
    ECOMMERCE (default): GA4's ecommerce block -- ecommerce.purchase_revenue,
    ecommerce.transaction_id, ecommerce.total_item_quantity -- populated by a
    standard GA4 ecommerce implementation. EVENT_PARAM: a numeric
    event_params value (revenue_param, GA4's convention is 'value'), for
    sites that send revenue without the ecommerce block (common for SaaS
    and lead-gen); each revenue event then counts as one transaction and
    item quantity is unavailable (NULL).
    """

    ECOMMERCE = "ecommerce"
    EVENT_PARAM = "event_param"


_CUSTOM_KPIS_DESCRIPTION = (
    "Extra KPIs mapped from events -- see KpiEvent. Each adds a kpi_<name> column."
)
_REVENUE_EVENT_DESCRIPTION = (
    "Event that carries transactions and revenue (default 'purchase'). E.g. 'subscribe' for a SaaS "
    "site that only sends revenue on subscription start."
)
_REVENUE_SOURCE_DESCRIPTION = "Where revenue is read from on revenue_event -- see RevenueSource."
_REVENUE_PARAM_DESCRIPTION = (
    "event_params key holding revenue when revenue_source='event_param' (GA4 convention: 'value')."
)


class VariantPair(BaseModel):
    """Maps a human-readable variant label ('A', 'B', ...) to its raw GA4 variant string."""

    model_config = ConfigDict(frozen=True)

    label: str = Field(..., min_length=1)
    string: str = Field(..., min_length=1)


class ExperimentDefinition(BaseModel):
    """One experiment's identity and variant map, used by the *ExtractionParams models below."""

    model_config = ConfigDict(frozen=True)

    experiment_id: str = Field(..., min_length=1)
    prefix: str = Field(
        ...,
        min_length=1,
        description="Substring shared by all this experiment's variant strings, used for LIKE matching.",
    )
    variants: List[VariantPair] = Field(..., min_length=1)


class BaselineOutputType(str, Enum):
    BINOMIAL = "binomial"
    REVENUE = "revenue"


class BaselineOutputShape(str, Enum):
    AGGREGATE = "aggregate"
    DAILY = "daily"
    PER_USER = "per_user"  # revenue only -- one row per order, for pre-test distribution fitting


class BaselineExtractionParams(BaseModel):
    """
    Settings for a site-wide baseline export -- feeds PretestEngine's
    sample-size planning, not a running experiment.
    """

    model_config = ConfigDict(frozen=True)

    connection: BQConnectionConfig
    date_range: DateRange
    output_type: BaselineOutputType = BaselineOutputType.BINOMIAL
    output_shape: BaselineOutputShape = BaselineOutputShape.AGGREGATE
    # Adds add-to-cart conversion counts alongside purchase-based ones.
    # Binomial only -- revenue mode has no "conversion" concept to extend.
    kpi_add_to_cart: bool = False
    conversion_event: str = Field(
        default="purchase",
        min_length=1,
        description="Event counted as a conversion in binomial output (e.g. 'sign_up' for a SaaS site).",
    )
    revenue_event: str = Field(default="purchase", min_length=1, description=_REVENUE_EVENT_DESCRIPTION)
    revenue_source: RevenueSource = Field(default=RevenueSource.ECOMMERCE, description=_REVENUE_SOURCE_DESCRIPTION)
    revenue_param: str = Field(default="value", pattern=r"^[A-Za-z0-9_]+$", description=_REVENUE_PARAM_DESCRIPTION)
    # Binomial only, like kpi_add_to_cart.
    custom_kpis: CustomKpis = Field(default_factory=list, description=_CUSTOM_KPIS_DESCRIPTION)
    filter_type: Optional[UserFilterType] = None
    filter_value: str = ""
    device_filter: DeviceFilter = Field(
        default=DeviceFilter.ALL, description=_DEVICE_FILTER_DESCRIPTION + _EVENT_SEGMENT_NOTE
    )
    country_filter: str = Field(default="all", description=_COUNTRY_FILTER_DESCRIPTION + _EVENT_SEGMENT_NOTE)

    @model_validator(mode="after")
    def check_per_user_is_revenue_only(self) -> "BaselineExtractionParams":
        if (
            self.output_shape == BaselineOutputShape.PER_USER
            and self.output_type != BaselineOutputType.REVENUE
        ):
            raise ValueError("output_shape='per_user' is only meaningful for output_type='revenue'.")
        return self


class BinomialExtractionParams(BaseModel):
    """Settings for a binomial (conversion-rate) experiment export."""

    model_config = ConfigDict(frozen=True)

    connection: BQConnectionConfig
    date_range: DateRange
    param_key: str = Field(
        ...,
        min_length=1,
        description="GA4 event-param key carrying the variant string, e.g. 'exp_variant_string'.",
    )
    match_strategy: MatchStrategy
    # Exactly one -- unlike InteractionExtractionParams, this builder
    # processes a single experiment per call (build_binomial only ever
    # reads experiments[0]). A list of length > 1 would silently have its
    # extra entries ignored, so it's capped at 1 here rather than left to
    # surprise a caller who reasonably assumed a list meant "one or more".
    experiments: List[ExperimentDefinition] = Field(..., min_length=1, max_length=1)
    post_exposure_filter: bool = True
    # KPI toggles -- zero-cost group (no extra table scan)
    kpi_transactions: bool = True
    kpi_add_to_cart: bool = True
    kpi_aov: bool = True
    kpi_ideal: bool = False  # legacy one-off; prefer custom_kpis
    kpi_device_split: bool = True
    # KPI toggles -- cost-warning group (adds a page_view scan). Built-in
    # KpiEvent mappings for a Magento-style shop: login = a page_view of
    # '/customer/account/login', create account = '/customer/account/register',
    # iDEAL = add_payment_info with payment_type 'iDEAL'. They keep their
    # historical output columns; for anything else, use custom_kpis.
    kpi_login: bool = False
    kpi_create_account: bool = False
    revenue_event: str = Field(default="purchase", min_length=1, description=_REVENUE_EVENT_DESCRIPTION)
    revenue_source: RevenueSource = Field(default=RevenueSource.ECOMMERCE, description=_REVENUE_SOURCE_DESCRIPTION)
    revenue_param: str = Field(default="value", pattern=r"^[A-Za-z0-9_]+$", description=_REVENUE_PARAM_DESCRIPTION)
    custom_kpis: CustomKpis = Field(default_factory=list, description=_CUSTOM_KPIS_DESCRIPTION)
    filter_type: Optional[UserFilterType] = None
    filter_value: str = ""
    device_filter: DeviceFilter = Field(
        default=DeviceFilter.ALL, description=_DEVICE_FILTER_DESCRIPTION + _EXPOSURE_SEGMENT_NOTE
    )
    country_filter: str = Field(default="all", description=_COUNTRY_FILTER_DESCRIPTION + _EXPOSURE_SEGMENT_NOTE)


class ContinuousQueryMode(str, Enum):
    ALL_USERS = "all_users"
    REVENUE_ONLY = "revenue_only"


class ContinuousExtractionParams(BaseModel):
    """Settings for a continuous-metric (revenue/AOV) experiment export."""

    model_config = ConfigDict(frozen=True)

    connection: BQConnectionConfig
    date_range: DateRange
    param_key: str = Field(..., min_length=1)
    match_strategy: MatchStrategy
    # Exactly one -- see BinomialExtractionParams.experiments for why.
    experiments: List[ExperimentDefinition] = Field(..., min_length=1, max_length=1)
    device_filter: DeviceFilter = Field(
        default=DeviceFilter.ALL,
        description=(
            _DEVICE_FILTER_DESCRIPTION
            + " Applied per user on their primary device (whichever of desktop/mobile they fired "
            "more events on across the date range) -- unlike the other experiment exports, "
            "which use the device of the first exposure."
        ),
    )
    query_mode: ContinuousQueryMode = ContinuousQueryMode.ALL_USERS
    post_exposure_filter: bool = True
    revenue_event: str = Field(default="purchase", min_length=1, description=_REVENUE_EVENT_DESCRIPTION)
    revenue_source: RevenueSource = Field(default=RevenueSource.ECOMMERCE, description=_REVENUE_SOURCE_DESCRIPTION)
    revenue_param: str = Field(default="value", pattern=r"^[A-Za-z0-9_]+$", description=_REVENUE_PARAM_DESCRIPTION)
    filter_type: Optional[UserFilterType] = None
    filter_value: str = ""
    country_filter: str = Field(default="all", description=_COUNTRY_FILTER_DESCRIPTION + _EXPOSURE_SEGMENT_NOTE)


class SequentialExtractionParams(BaseModel):
    """
    Settings for a sequential-test export. Unlike the other extraction
    modes, this compiles to a full DDL/DML script (it creates/reads a
    persistent cumulative table), not a pure SELECT -- BigQuery dry run
    cannot cost it (see QueryCostEstimate.is_dml).
    """

    model_config = ConfigDict(frozen=True)

    connection: BQConnectionConfig
    date_range: DateRange
    param_key: str = Field(..., min_length=1)
    # Exactly one -- see BinomialExtractionParams.experiments for why.
    experiments: List[ExperimentDefinition] = Field(..., min_length=1, max_length=1)
    use_persistence: bool = True
    reset_cumulative_data: bool = False
    cumulative_table: str = Field(
        default="",
        description=(
            "Fully-qualified 'project.dataset.table' to persist cumulative results to. "
            "Defaults to a placeholder table name when omitted."
        ),
    )
    kpi_transactions: bool = True
    kpi_add_to_cart: bool = True
    kpi_aov: bool = True
    kpi_ideal: bool = False  # legacy one-off; prefer custom_kpis
    kpi_device_split: bool = True
    kpi_login: bool = False
    kpi_create_account: bool = False
    revenue_event: str = Field(default="purchase", min_length=1, description=_REVENUE_EVENT_DESCRIPTION)
    revenue_source: RevenueSource = Field(default=RevenueSource.ECOMMERCE, description=_REVENUE_SOURCE_DESCRIPTION)
    revenue_param: str = Field(default="value", pattern=r"^[A-Za-z0-9_]+$", description=_REVENUE_PARAM_DESCRIPTION)
    # With use_persistence, each KPI is a column in the cumulative table:
    # changing the KPI set needs reset_cumulative_data or a new cumulative_table.
    custom_kpis: CustomKpis = Field(default_factory=list, description=_CUSTOM_KPIS_DESCRIPTION)
    device_filter: DeviceFilter = Field(
        default=DeviceFilter.ALL,
        description=(
            _DEVICE_FILTER_DESCRIPTION
            + _EXPOSURE_SEGMENT_NOTE
            + " With use_persistence, changing a filter between runs mixes segments in the "
            "cumulative table -- set reset_cumulative_data when you change it."
        ),
    )
    country_filter: str = Field(
        default="all",
        description=(
            _COUNTRY_FILTER_DESCRIPTION
            + _EXPOSURE_SEGMENT_NOTE
            + " With use_persistence, changing a filter between runs mixes segments in the "
            "cumulative table -- set reset_cumulative_data when you change it."
        ),
    )


class InteractionExtractionParams(BaseModel):
    """
    Settings for an interaction export -- classifies users by which
    combination of two-or-more experiments' variants they were exposed to.
    """

    model_config = ConfigDict(frozen=True)

    connection: BQConnectionConfig
    date_range: DateRange
    param_key: str = Field(..., min_length=1)
    experiments: List[ExperimentDefinition] = Field(
        ...,
        min_length=2,
        description="Two or more experiments; each experiment's variants must be labeled 'A' and 'B'.",
    )
    match_strategy: MatchStrategy = Field(
        default=MatchStrategy.EXACT,
        description=(
            "'exact' (default): a variant string must equal the GA4 value. 'like': it only has to "
            "appear in it, and exposures are scoped by each experiment's prefix -- the same "
            "semantics as BinomialExtractionParams.match_strategy."
        ),
    )
    post_exposure_filter: bool = Field(
        default=False,
        description=(
            "Count KPI events (transactions, add-to-cart, custom_kpis) only at or after the user's "
            "first exposure to any of the experiments. Off by default here -- unlike the other "
            "experiment exports -- so existing interaction outputs don't change; turning it on is "
            "the more accurate choice."
        ),
    )
    kpi_transactions: bool = True
    kpi_add_to_cart: bool = True
    revenue_event: str = Field(default="purchase", min_length=1, description=_REVENUE_EVENT_DESCRIPTION)
    revenue_source: RevenueSource = Field(default=RevenueSource.ECOMMERCE, description=_REVENUE_SOURCE_DESCRIPTION)
    revenue_param: str = Field(default="value", pattern=r"^[A-Za-z0-9_]+$", description=_REVENUE_PARAM_DESCRIPTION)
    custom_kpis: CustomKpis = Field(default_factory=list, description=_CUSTOM_KPIS_DESCRIPTION)
    device_filter: DeviceFilter = Field(
        default=DeviceFilter.ALL, description=_DEVICE_FILTER_DESCRIPTION + _EXPOSURE_SEGMENT_NOTE
    )
    country_filter: str = Field(default="all", description=_COUNTRY_FILTER_DESCRIPTION + _EXPOSURE_SEGMENT_NOTE)

    @model_validator(mode="after")
    def check_each_experiment_has_a_and_b_variants(self) -> "InteractionExtractionParams":
        # build_interaction's classification CASE WHEN looks up each
        # experiment's 'A'/'B'-labeled variant strings specifically (falling
        # back to '' when a label is missing) and its final WHERE clause
        # excludes any user whose classification came out ''. A typo'd or
        # differently-labeled variant (e.g. 'Control'/'Treatment' instead
        # of 'A'/'B') wouldn't error -- every user in that experiment would
        # silently classify as '' and be dropped from the result entirely.
        for exp in self.experiments:
            labels = {v.label for v in exp.variants}
            if not {"A", "B"}.issubset(labels):
                raise ValueError(
                    f"Experiment '{exp.experiment_id}' must have variants labeled 'A' and 'B' "
                    f"for interaction classification -- got labels {sorted(labels)}."
                )
        return self


ExperimentExtractionParams = Union[
    BinomialExtractionParams,
    ContinuousExtractionParams,
    SequentialExtractionParams,
    InteractionExtractionParams,
]


# --- Event log extraction (process mining) ---


class EventLogExtractionParams(BaseModel):
    """
    Settings for a raw GA4 event-log export shaped for process mining: one
    row per (case, activity, timestamp) -- the standard XES-style triple --
    plus any caller-requested attribute columns. No aggregation: downstream
    process-mining tools (e.g. pm4py) expect row-level events, not summaries.
    """

    model_config = ConfigDict(frozen=True)

    connection: BQConnectionConfig
    date_range: DateRange
    case_id_col: str = Field(
        default="user_pseudo_id",
        description=(
            "GA4 column identifying a case (default: one case per user, across the whole date "
            "range). Ignored when session_id_param is set."
        ),
    )
    session_id_param: Optional[str] = Field(
        default=None,
        min_length=1,
        description=(
            "A nested event_params key, INT-valued (e.g. 'ga_session_id'), to use as the case "
            "identifier instead of case_id_col -- gives one case per session rather than one "
            "case per user across the whole date range. GA4's session id isn't a flat column, "
            "so it can't be passed via case_id_col; this builds the correlated event_params "
            "lookup instead. Session numbers reset per user and aren't globally unique alone -- "
            "pair with user_id (see include_user_id) to build a composite case key downstream, "
            "the way PRoX does. Mutually exclusive with a non-default case_id_col."
        ),
    )
    include_user_id: bool = Field(
        default=True,
        description=(
            "Emit user_pseudo_id as its own 'user_id' column, separate from whatever is used as "
            "case_id. Needed to build a composite case key (user_id + session id) downstream -- "
            "e.g. a process-mining tool whose case-key logic expects both. Only reason to "
            "disable: case_id_col is already user_pseudo_id and a duplicate column adds nothing."
        ),
    )
    activity_col: str = Field(
        default="event_name",
        description="GA4 column identifying an activity. Almost always 'event_name'."
    )
    event_names: List[str] = Field(
        default_factory=list, description="Restrict to these event names. Empty = every event in range."
    )
    attribute_params: List[str] = Field(
        default_factory=list,
        description=(
            "event_params keys to unnest as extra STRING event-attribute columns (e.g. "
            "['page_location', 'page_title']). Pulls each key's string_value only -- for "
            "int/float/double-valued params (e.g. 'value', 'engagement_time_msec'), use "
            "numeric_attribute_params instead; string_value comes back NULL for those."
        ),
    )
    numeric_attribute_params: List[str] = Field(
        default_factory=list,
        description=(
            "event_params keys to unnest as extra NUMERIC (FLOAT64) event-attribute columns, "
            "e.g. ['value', 'engagement_time_msec']. Reads whichever of "
            "int_value/float_value/double_value is populated, instead of attribute_params' "
            "string_value-only read (which returns NULL for every numeric param)."
        ),
    )
    include_purchase_revenue: bool = Field(
        default=False,
        description=(
            "Add a 'revenue' column from ecommerce.purchase_revenue -- GA4's flat, typed "
            "FLOAT64 purchase-revenue field, populated directly on 'purchase' events (NULL "
            "elsewhere). Preferred over numeric_attribute_params=['value'] for purchase revenue "
            "specifically: it's a top-level column, not an event_params lookup, so there's no "
            "key-matching or typing ambiguity for the field most process-mining revenue "
            "analysis needs (AOV, revenue trend, value-based segmentation)."
        ),
    )
    include_device: bool = Field(
        default=False,
        description="Add a 'device_category' column from device.category (e.g. 'desktop', 'mobile')."
    )
    include_traffic_source: bool = Field(
        default=False,
        description=(
            "Add 'traffic_source' and 'traffic_medium' columns for session-level attribution. "
            "Reads session_traffic_source_last_click.manual_campaign.{source,medium} (session-"
            "scoped last-click, the more correct source for a session_id_param extraction) with "
            "a COALESCE fallback to the event-level traffic_source.{source,medium} struct, which "
            "is present in every GA4 export schema version -- session_traffic_source_last_click "
            "was added later and would otherwise come back NULL against an older export."
        ),
    )
    include_item_category: bool = Field(
        default=False,
        description=(
            "Add a 'category' column: the first item's item_category from the repeated `items` "
            "field. Matches the expression PRoX's own static SQL template uses for CSV-export "
            "users, so both of PRoX's GA4 data paths agree on this column."
        ),
    )
    include_geo: bool = Field(
        default=False,
        description=(
            "Add a 'geo_country' column from geo.country. Unlike include_item_category, this is "
            "populated automatically by GA4's own IP geolocation -- no ecommerce/GTM "
            "implementation work required on the site's part -- so it's a reliably-populated, "
            "low-cardinality segment dimension even on properties where item_category is empty."
        ),
    )
    filter_type: Optional[UserFilterType] = None
    filter_value: str = ""
    device_filter: DeviceFilter = Field(
        default=DeviceFilter.ALL, description=_DEVICE_FILTER_DESCRIPTION + _EVENT_SEGMENT_NOTE
    )
    country_filter: str = Field(default="all", description=_COUNTRY_FILTER_DESCRIPTION + _EVENT_SEGMENT_NOTE)

    @model_validator(mode="after")
    def check_case_id_source(self) -> "EventLogExtractionParams":
        if self.session_id_param and self.case_id_col != "user_pseudo_id":
            raise ValueError(
                "session_id_param and a custom case_id_col are mutually exclusive -- "
                "session_id_param already determines case_id (as a session-level identifier); "
                "leave case_id_col at its default ('user_pseudo_id') when using session_id_param."
            )
        return self

    @model_validator(mode="after")
    def check_purchase_revenue_needs_purchase_event(self) -> "EventLogExtractionParams":
        # GA4 only ever populates ecommerce.purchase_revenue on 'purchase' events -- if
        # event_names is restricted and doesn't include it, every returned row would carry
        # revenue=NULL, which reads as "the column is broken" rather than "the event that
        # carries it was filtered out".
        if self.include_purchase_revenue and self.event_names and "purchase" not in self.event_names:
            raise ValueError(
                "include_purchase_revenue=True but event_names is restricted and doesn't "
                "include 'purchase' -- GA4 only populates ecommerce.purchase_revenue on "
                "'purchase' events, so every extracted row would come back with revenue=NULL. "
                "Add 'purchase' to event_names, or drop include_purchase_revenue."
            )
        return self


# --- Time-series extraction (forecasting) ---


class TimeSeriesMetric(str, Enum):
    """A metric extract_timeseries can compute per day."""

    VISITORS = "visitors"
    CONVERSIONS = "conversions"
    REVENUE = "revenue"
    TRANSACTIONS = "transactions"
    EVENT_COUNT = "event_count"  # count of a caller-named custom event


class TimeSeriesExtractionParams(BaseModel):
    """
    Settings for a daily time-series export -- feeds ForecastingEngine's
    date_col/conversions_col/revenue_col contract directly. Always pulled
    at daily grain: ForecastingEngine resamples to weekly/monthly itself
    (see foe.forecasting.operations), so pulling anything coarser here
    would throw away information for no benefit.
    """

    model_config = ConfigDict(frozen=True)

    connection: BQConnectionConfig
    date_range: DateRange
    metrics: List[TimeSeriesMetric] = Field(..., min_length=1)
    conversion_event: str = Field(
        default="purchase",
        description="Event name counted for the 'conversions' metric."
    )
    custom_event_name: Optional[str] = Field(
        default=None,
        description="Required when metrics includes EVENT_COUNT -- the event to count."
    )
    revenue_event: str = Field(
        default="purchase",
        min_length=1,
        description="Event the 'revenue' and 'transactions' metrics read from (default 'purchase').",
    )
    revenue_source: RevenueSource = Field(default=RevenueSource.ECOMMERCE, description=_REVENUE_SOURCE_DESCRIPTION)
    revenue_param: str = Field(default="value", pattern=r"^[A-Za-z0-9_]+$", description=_REVENUE_PARAM_DESCRIPTION)
    custom_kpis: CustomKpis = Field(default_factory=list, description=_CUSTOM_KPIS_DESCRIPTION)
    segment_col: Optional[str] = Field(
        default=None,
        description=(
            "Optional column to split rows by (e.g. 'device.category'), producing one row "
            "per date+segment instead of one row per date."
        ),
    )
    filter_type: Optional[UserFilterType] = None
    filter_value: str = ""
    device_filter: DeviceFilter = Field(
        default=DeviceFilter.ALL, description=_DEVICE_FILTER_DESCRIPTION + _EVENT_SEGMENT_NOTE
    )
    country_filter: str = Field(default="all", description=_COUNTRY_FILTER_DESCRIPTION + _EVENT_SEGMENT_NOTE)

    @model_validator(mode="after")
    def check_event_count_has_event_name(self) -> "TimeSeriesExtractionParams":
        if TimeSeriesMetric.EVENT_COUNT in self.metrics and not self.custom_event_name:
            raise ValueError("custom_event_name is required when metrics includes EVENT_COUNT.")
        return self
