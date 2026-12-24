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

# The Bayesian method's level across challengers (A2 note, section 6): a challenger ships at
# P(beat control) >= BAYES_FAMILY_LEVEL ** (1 / k), and its equal-tailed posterior interval
# holds 1 - BAYES_FAMILY_LEVEL ** (1 / k) in each tail (B4).
BAYES_FAMILY_LEVEL = 0.95


def bayes_level(num_challengers: int) -> float:
    """P(beat control) a challenger needs to ship: 0.95 ** (1 / k) for k challengers."""
    return BAYES_FAMILY_LEVEL ** (1.0 / num_challengers)


__all__ = ["AnalysisMethod", "BAYES_FAMILY_LEVEL", "DEFAULT_ALPHA", "FIXED_HORIZON",
           "bayes_level"]
