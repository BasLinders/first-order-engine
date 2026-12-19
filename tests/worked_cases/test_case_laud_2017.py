"""
Worked case: Laud (2017), "Equal-tailed confidence intervals for comparison of rates",
Pharmaceutical Statistics 16(5), Table 2: skewness-corrected score (SCAS) 95% intervals for the
difference and the ratio of two binomial rates, group 1 first, printed to 3 decimals.

Roadmap C1.6 (moved from tests/test_score_intervals.py), docs/dev/design/worked-cases.md section 2.
"""

import math

import pytest

from _cases import half_unit
from foe.stats.distributions import norm
from foe.stats.score import score_interval_difference, score_interval_ratio

Z95 = norm.ppf(0.975)

TABLE_2 = [
    ((12, 16, 1, 16), (0.386, 0.878), (2.648, 204.300)),
    ((19, 29, 22, 30), (-0.312, 0.160), (0.613, 1.271)),
    ((5, 56, 0, 29), (-0.019, 0.187), (0.770, math.inf)),
]


@pytest.mark.parametrize("counts, rd, rr", TABLE_2)
def test_table_2(counts, rd, rr):
    low, high = score_interval_difference(*counts, Z95)
    assert low == pytest.approx(rd[0], abs=half_unit(3))
    assert high == pytest.approx(rd[1], abs=half_unit(3))
    low, high = score_interval_ratio(*counts, Z95)
    assert low == pytest.approx(rr[0], abs=half_unit(3))
    if rr[1] == math.inf:
        assert high == math.inf
    else:
        assert high == pytest.approx(rr[1], abs=half_unit(3))
