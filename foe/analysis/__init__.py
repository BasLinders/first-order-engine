"""
foe.analysis: ``analyze()``, one entry point for a conversion experiment: the sample ratio
mismatch check, then one method (fixed, exact, Bayesian, sequential or group-sequential), in
one ``AnalysisResult``; ``recommend()``, the action such a result supports (roadmap A2); and
the analysis plan that ``analyze(plan=...)`` checks itself against (``AnalysisPlan``,
``plan_hash``; roadmap C1.2).

Import from this package (``from foe.analysis import analyze``) or from ``foe``; the
submodules are an implementation detail.
"""

from foe.analysis.facade import DEFAULT_ALPHA, SRM_ALPHA, analyze
from foe.analysis.plan import plan_hash
from foe.analysis.recommend import recommend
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
from foe.core.models.sensitivity import Verdict, VerdictKind
from foe.core.models.recommendation import (
    Evidence,
    EvidenceKind,
    Recommendation,
    RecommendedAction,
    VariantRecommendation,
)

__all__ = [
    "AnalysisMethod",
    "AnalysisPlan",
    "AnalysisResult",
    "ArmSummary",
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
    "SRM_ALPHA",
    "SensitivityCheck",
    "SequentialOptions",
    "VariantRecommendation",
    "Verdict",
    "VerdictKind",
    "analyze",
    "plan_hash",
    "recommend",
]
