"""Risk-flag checks shared by the frequentist engines (roadmap item A1)."""

import math
from typing import List, Optional, Sequence

from foe.core.models.flags import RiskFlag

# An arm with fewer conversions or non-conversions than this sets
# sparse_conversions: the usual large-sample rule of thumb for the normal
# approximation, to be reviewed against the calibration grid (roadmap C1.3).
SPARSE_MIN_COUNT = 5

# fpr_at_p above this sets high_false_positive_risk; the same threshold at
# which generate_conclusion_statement words a win as provisional.
HIGH_FPR_THRESHOLD = 0.20


def is_sparse(conversions: float, visitors: float) -> bool:
    """True when an arm has fewer than SPARSE_MIN_COUNT conversions or non-conversions."""
    return conversions < SPARSE_MIN_COUNT or visitors - conversions < SPARSE_MIN_COUNT


def relative_interval_flags(
    uplift: Optional[float], ci_relative: Optional[Sequence[float]]
) -> List[RiskFlag]:
    """
    relative_interval_undefined when the relative lift exists but has no
    interval; relative_interval_unbounded when the interval is (-inf, inf).
    No flag when the relative lift itself is undefined (control rate 0).
    """
    if uplift is None:
        return []
    if ci_relative is None:
        return [RiskFlag.RELATIVE_INTERVAL_UNDEFINED]
    low, high = ci_relative
    if math.isinf(low) and math.isinf(high):
        return [RiskFlag.RELATIVE_INTERVAL_UNBOUNDED]
    return []
