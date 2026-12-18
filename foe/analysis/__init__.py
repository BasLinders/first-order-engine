"""
foe.analysis: ``analyze()``, one entry point for a conversion experiment: the sample ratio
mismatch check, then one method (fixed, exact, Bayesian, sequential or group-sequential), in
one ``AnalysisResult``; and ``recommend()``, the action such a result supports (roadmap A2).

Import from this package (``from foe.analysis import analyze``) or from ``foe``; the
submodules are an implementation detail.
"""

from foe.analysis.facade import DEFAULT_ALPHA, SRM_ALPHA, analyze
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
    "AnalysisResult",
    "ArmSummary",
    "BayesianOptions",
    "DEFAULT_ALPHA",
    "Evidence",
    "EvidenceKind",
    "ExactOptions",
    "FixedOptions",
    "GroupSequentialOptions",
    "Recommendation",
    "RecommendedAction",
    "SRM_ALPHA",
    "SensitivityCheck",
    "SequentialOptions",
    "VariantRecommendation",
    "Verdict",
    "VerdictKind",
    "analyze",
    "recommend",
]
