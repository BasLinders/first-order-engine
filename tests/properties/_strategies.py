"""
Shared strategies and checks of the property tests (roadmap C1.4,
docs/dev/design/property-tests.md).
"""

import math
from typing import Any, Iterable

from hypothesis import strategies as st

# Tolerances of the note's section 3 (decision 7).
MIRROR = 1e-9  # the same computation on mirrored or reordered input
SCALE = 1e-6  # rescaled or shifted input, bounded by rounding of the inputs


@st.composite
def counts(draw, min_arms=2, max_arms=4, max_visitors=200_000, min_visitors=1):
    """(visitors, conversions) of an A/B/n test; conversions <= visitors. Arms may repeat."""
    k = draw(st.integers(min_arms, max_arms))
    visitors = [draw(st.integers(min_visitors, max_visitors)) for _ in range(k)]
    rate = draw(st.sampled_from([0.002, 0.02, 0.1, 0.5, 0.9]))
    conversions = []
    for n in visitors:
        lo, hi = 0, n
        centre = int(round(n * rate))
        width = max(1, int(3 * math.sqrt(n * rate * (1 - rate))) + 2)
        conversions.append(
            draw(st.integers(max(lo, centre - width), min(hi, centre + width))))
    return visitors, conversions


def labels(k: int, prefix: str = "v") -> list:
    """Control "ctl", then challengers in sorted order."""
    return ["ctl"] + [f"{prefix}{i}" for i in range(1, k)]


def close(a: Any, b: Any, rel: float = MIRROR, abs_tol: float = 1e-12) -> bool:
    """Numbers, None, NaN and nested sequences compared within ``rel``; infinities exactly."""
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(close(x, y, rel, abs_tol) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, (int, float)):
        return a == b
    a, b = float(a), float(b)
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    if math.isinf(a) or math.isinf(b):
        return a == b
    return math.isclose(a, b, rel_tol=rel, abs_tol=abs_tol)


def assert_fields(a: Any, b: Any, fields: Iterable[str], rel: float = MIRROR,
                  abs_tol: float = 1e-12) -> None:
    for name in fields:
        x, y = getattr(a, name), getattr(b, name)
        assert close(x, y, rel, abs_tol), f"{name}: {x!r} != {y!r}"


def mirrored(interval):
    """(-hi, -lo) of an interval."""
    return (-interval[1], -interval[0])


def assert_sane(model: Any) -> None:
    """No NaN in a number field (unless documented as possible), p and probabilities in [0, 1],
    intervals ordered."""
    data = model.model_dump()
    for name, value in data.items():
        if name in {"p_value", "prob_beat_control", "prob_being_best"} and value is not None:
            assert 0.0 <= value <= 1.0, f"{name} = {value}"
        if isinstance(value, float):
            assert not math.isnan(value), f"{name} is NaN"
        if name.startswith("ci") and isinstance(value, (list, tuple)) and len(value) == 2:
            lo, hi = value
            if lo is not None and hi is not None:
                assert lo <= hi, f"{name} = {value} is reversed"
