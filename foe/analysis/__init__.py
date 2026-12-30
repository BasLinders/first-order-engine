"""
foe.analysis: ``analyze()``, one entry point for a conversion experiment: the sample ratio
mismatch check, then one method (fixed, exact, Bayesian, sequential or group-sequential), in
one ``AnalysisResult``; ``recommend()``, the action such a result supports (roadmap A2); and
the analysis plan that ``analyze(plan=...)`` checks itself against (``AnalysisPlan``,
``plan_hash``; roadmap C1.2). ``check_units()`` checks an experiment's rows for units in
several variants, repeated units and missing ids or outcomes (roadmap A8), and ``aa_check()``
reads an A/A test (roadmap A7).

Import from this package (``from foe.analysis import analyze``) or from ``foe``; the
submodules are an implementation detail.
"""

from foe.analysis.aa import aa_check
from foe.analysis.facade import DEFAULT_ALPHA, SRM_ALPHA, analyze
from foe.analysis.plan import plan_hash
from foe.analysis.recommend import recommend
from foe.analysis.units import check_unit_counts, check_units
from foe.core.models.aa import (
    AACheck,
    AAMetricRow,
    AAPeriod,
    AAStatus,
    AATest,
    ResampledRate,
    ResampleUnit,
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
from foe.core.models.plan import AnalysisPlan, PlanCheck, PlanDeviation, PlannedCheck
from foe.core.models.units import (
    ArmUnits,
    BlankOutcomes,
    BlankOutcomeTest,
    UnitCheck,
    VariantsSeen,
)
from foe.core.models.validation import AnalysisValidation
from foe.core.models.sensitivity import Verdict, VerdictKind
from foe.core.models.recommendation import (
    Evidence,
    EvidenceKind,
    Recommendation,
    RecommendedAction,
    VariantRecommendation,
)

__all__ = [
    "AACheck",
    "AAMetricRow",
    "AAPeriod",
    "AAStatus",
    "AATest",
    "AnalysisMethod",
    "AnalysisPlan",
    "AnalysisResult",
    "AnalysisValidation",
    "ArmSummary",
    "ArmUnits",
    "BlankOutcomeTest",
    "BlankOutcomes",
    "BayesianOptions",
    "DEFAULT_ALPHA",
    "Evidence",
    "EvidenceKind",
    "ExactOptions",
    "FixedOptions",
    "GroupSequentialOptions",
    "PlanCheck",
    "PlanDeviation",
    "PlannedCheck",
    "Recommendation",
    "RecommendedAction",
    "ResampleUnit",
    "ResampledRate",
    "SRM_ALPHA",
    "SensitivityCheck",
    "SequentialOptions",
    "UnitCheck",
    "VariantRecommendation",
    "VariantsSeen",
    "Verdict",
    "VerdictKind",
    "aa_check",
    "analyze",
    "check_unit_counts",
    "check_units",
    "plan_hash",
    "recommend",
]
