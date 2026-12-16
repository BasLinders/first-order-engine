"""
Number formats shared by the conclusion texts (roadmap item C1.7).

A conclusion text quotes its result's fields and never rounds them to a value
the method cannot produce: a Monte Carlo probability is never "100.0%" or
"0.0%", and a p-value is never "p=0.0000". See
docs/dev/design/calibrated-statements.md, section 5.
"""

import math


def fmt_probability(p: float) -> str:
    """A probability as a percentage with one decimal; "> 99.9%" and "< 0.1%" at the ends."""
    if p > 0.999:
        return "> 99.9%"
    if p < 0.001:
        return "< 0.1%"
    return f"{p:.1%}"


def fmt_p_value(p: float) -> str:
    """A p-value as "p = 0.0123", or "p < 0.0001" below that."""
    if math.isnan(p):
        return "p undefined"
    if p < 0.0001:
        return "p < 0.0001"
    return f"p = {p:.4f}"
