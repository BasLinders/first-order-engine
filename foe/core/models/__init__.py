"""
foe.core.models: Pydantic models for the engines' inputs and outputs.

Import from this package (``from foe.core.models import ExperimentInput``);
the submodules are an implementation detail.
"""

from foe.core.models.common import (
    AlternativeHypothesis,
    BusinessCaseInput,
    ExperimentInput,
)
from foe.core.models.base import (
    SCHEMA_VERSION,
)
from foe.core.models.settings import (
    AnalysisSettings,
    BetaPriorSettings,
    Correction,
    LiftPriorSettings,
    HistorySettings,
)
from foe.core.models.rows import (
    InteractionScreenTerm,
    InteractionTerm,
    LinAdjustmentRow,
    SrmCheck,
    SrmSegmentRow,
)
from foe.core.models.flags import (
    GATING_FLAGS,
    RiskFlag,
)
from foe.core.models.frequentist import (
    FrequentistResult,
    BoschlooResult,
    DecisionRiskResult,
)
from foe.core.models.bayesian import (
    BayesianResult,
)
from foe.core.models.continuous import (
    AnalysisUnit,
    ContinuousApproach,
    VarianceScaling,
    ContinuousMetricConfig,
    PairwiseComparisonResult,
    RatioSums,
    MeanComparison,
    GammaPosthocResult,
    OutlierDetectionResult,
    TwoPartResult,
    ContinuousMetricResult,
)
from foe.core.models.sequential import (
    SequentialDataPoint,
    SequentialConfig,
)
from foe.core.models.sequential_options import (
    GSDSpendingMethod,
    GroupSequentialStatus,
    SequentialStatus,
)
from foe.core.models.trajectory import (
    GroupSequentialLook,
    GroupSequentialTrajectory,
    SequentialLook,
    SequentialTrajectory,
)
from foe.core.models.analysis import (
    AnalysisMethod,
    AnalysisResult,
    ArmSummary,
    BayesianOptions,
    ExactOptions,
    FixedOptions,
    GroupSequentialOptions,
    SensitivityCheck,
    SequentialOptions,
)
from foe.core.models.sensitivity import Verdict, VerdictKind
from foe.core.models.plan import AnalysisPlan, PlanCheck, PlanDeviation, PlannedCheck
from foe.core.models.recommendation import (
    Evidence,
    EvidenceKind,
    Recommendation,
    RecommendedAction,
    VariantRecommendation,
)
from foe.core.models.hypothesis import SampleEstimand, SampleTestMethod, SampleTestResult
from foe.core.models.forecasting import (
    ForecastGranularity,
    GrowthMode,
    SeasonalityMode,
    IntervalMethod,
    YearlySeasonalityReason,
    CustomHoliday,
    ForecastingEngineConfig,
    ForecastPoint,
    ForecastCVMetrics,
    SingleTargetForecast,
    ForecastingResult,
)
from foe.core.models.extraction import (
    BQConnectionConfig,
    DateRange,
    QueryCostEstimate,
    UsageReport,
    MatchStrategy,
    UserFilterType,
    DeviceFilter,
    KpiEvent,
    CustomKpis,
    RevenueSource,
    VariantPair,
    ExperimentDefinition,
    BaselineOutputType,
    BaselineOutputShape,
    BaselineExtractionParams,
    BinomialExtractionParams,
    ContinuousQueryMode,
    ContinuousExtractionParams,
    SequentialExtractionParams,
    InteractionExtractionParams,
    ExperimentExtractionParams,
)
from foe.core.models.event_log import (
    EventLogExtractionParams,
)
from foe.core.models.timeseries import (
    TimeSeriesMetric,
    TimeSeriesExtractionParams,
)

__all__ = [
    "AlternativeHypothesis",
    "BusinessCaseInput",
    "ExperimentInput",
    "RiskFlag",
    "GATING_FLAGS",
    "SCHEMA_VERSION",
    "AnalysisSettings",
    "BetaPriorSettings",
    "Correction",
    "LiftPriorSettings",
    "HistorySettings",
    "LinAdjustmentRow",
    "SrmCheck",
    "SrmSegmentRow",
    "InteractionTerm",
    "InteractionScreenTerm",
    "FrequentistResult",
    "BoschlooResult",
    "DecisionRiskResult",
    "BayesianResult",
    "AnalysisUnit",
    "ContinuousApproach",
    "VarianceScaling",
    "ContinuousMetricConfig",
    "PairwiseComparisonResult",
    "RatioSums",
    "MeanComparison",
    "GammaPosthocResult",
    "OutlierDetectionResult",
    "TwoPartResult",
    "ContinuousMetricResult",
    "SequentialDataPoint",
    "SequentialConfig",
    "GSDSpendingMethod",
    "GroupSequentialStatus",
    "SequentialStatus",
    "GroupSequentialLook",
    "GroupSequentialTrajectory",
    "SequentialLook",
    "SequentialTrajectory",
    "AnalysisMethod",
    "AnalysisResult",
    "ArmSummary",
    "BayesianOptions",
    "ExactOptions",
    "FixedOptions",
    "GroupSequentialOptions",
    "SequentialOptions",
    "Evidence",
    "EvidenceKind",
    "Recommendation",
    "RecommendedAction",
    "VariantRecommendation",
    "SensitivityCheck",
    "Verdict",
    "VerdictKind",
    "AnalysisPlan",
    "PlanCheck",
    "PlanDeviation",
    "PlannedCheck",
    "SampleEstimand",
    "SampleTestMethod",
    "SampleTestResult",
    "ForecastGranularity",
    "GrowthMode",
    "SeasonalityMode",
    "IntervalMethod",
    "YearlySeasonalityReason",
    "CustomHoliday",
    "ForecastingEngineConfig",
    "ForecastPoint",
    "ForecastCVMetrics",
    "SingleTargetForecast",
    "ForecastingResult",
    "BQConnectionConfig",
    "DateRange",
    "QueryCostEstimate",
    "UsageReport",
    "MatchStrategy",
    "UserFilterType",
    "DeviceFilter",
    "KpiEvent",
    "CustomKpis",
    "RevenueSource",
    "VariantPair",
    "ExperimentDefinition",
    "BaselineOutputType",
    "BaselineOutputShape",
    "BaselineExtractionParams",
    "BinomialExtractionParams",
    "ContinuousQueryMode",
    "ContinuousExtractionParams",
    "SequentialExtractionParams",
    "InteractionExtractionParams",
    "ExperimentExtractionParams",
    "EventLogExtractionParams",
    "TimeSeriesMetric",
    "TimeSeriesExtractionParams",
]
