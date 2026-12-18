"""The methods ``analyze()`` runs, in their own module so that ``AnalysisSettings`` can name
them without an import cycle."""

from enum import Enum


class AnalysisMethod(str, Enum):
    """The method ``analyze()`` runs after the SRM check."""

    FIXED = "fixed"
    EXACT = "exact"
    BAYESIAN = "bayesian"
    SEQUENTIAL = "sequential"
    GROUP_SEQUENTIAL = "group_sequential"


# Methods with a fixed horizon: they analyse once, at a planned sample, and are the ones that
# can be sensitivity checks (C1.1) and that have planned visitors in an analysis plan (C1.2).
FIXED_HORIZON = (AnalysisMethod.FIXED, AnalysisMethod.EXACT, AnalysisMethod.BAYESIAN)

# Significance level before the correction across challengers when none is given.
DEFAULT_ALPHA = 0.05


__all__ = ["AnalysisMethod", "DEFAULT_ALPHA", "FIXED_HORIZON"]
