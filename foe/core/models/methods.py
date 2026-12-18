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


__all__ = ["AnalysisMethod"]
