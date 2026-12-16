"""
foe.analysis: ``analyze()``, one entry point for a conversion experiment: the sample ratio
mismatch check, then one method (fixed, exact, Bayesian, sequential or group-sequential), in
one ``AnalysisResult``.

Import from this package (``from foe.analysis import analyze``) or from ``foe``; the
submodules are an implementation detail.
"""

from foe.analysis.facade import DEFAULT_ALPHA, SRM_ALPHA, analyze
from foe.core.models.analysis import (
    AnalysisMethod,
    AnalysisResult,
    ArmSummary,
    BayesianOptions,
    ExactOptions,
    FixedOptions,
    GroupSequentialOptions,
    SequentialOptions,
)

__all__ = [
    "AnalysisMethod",
    "AnalysisResult",
    "ArmSummary",
    "BayesianOptions",
    "DEFAULT_ALPHA",
    "ExactOptions",
    "FixedOptions",
    "GroupSequentialOptions",
    "SRM_ALPHA",
    "SequentialOptions",
    "analyze",
]
