"""
foe.continuous: continuous metric analysis (revenue, profit, quantity).

Import from this package (``from foe.continuous import ContinuousMetricEngine``);
the submodules are an implementation detail.
"""

from foe.continuous._types import NB_ALPHA_LOWER_BOUND, NegBinFitResult
from foe.continuous.engine import ContinuousMetricEngine

__all__ = [
    "ContinuousMetricEngine",
    "NB_ALPHA_LOWER_BOUND",
    "NegBinFitResult",
]
