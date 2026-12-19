"""
Worked case: Zou & Donner (2008), "Construction of confidence limits about effect measures: a
general approach", Statistics in Medicine 27(10), section 3.1: MOVER interval with Wilson limits
for a ratio of two proportions, printed to 2 decimals.

Roadmap C1.6 (moved from tests/test_relative_intervals.py), docs/dev/design/worked-cases.md
section 2.
"""

import pytest

from _cases import half_unit
from foe.stats.ratio import mover_log_ratio_interval


def test_ratio_of_proportions():
    """Prevalence 6/22 against 112/841: 95% interval for the risk ratio (0.97, 3.71)."""
    r = mover_log_ratio_interval(6, 22, 112, 841, alpha=0.05)
    assert r.low == pytest.approx(0.97, abs=half_unit(2))
    assert r.high == pytest.approx(3.71, abs=half_unit(2))
