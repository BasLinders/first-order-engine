"""
Worked case: Delacre, Leys, Mora & Lakens (2019), "Taking parametric assumptions seriously:
arguments for the use of Welch's F-test instead of the classical F-test in one-way ANOVA",
International Review of Social Psychology 32(1), doi:10.5334/irsp.198, supplementary
Appendix 1 (CC BY 4.0).

Roadmap C1.6, docs/dev/design/worked-cases.md section 4.2.
"""

import numpy as np
import pytest

from _cases import half_unit
from foe.stats.oneway import welch_from_summaries


def test_welch_anova_from_summaries():
    """
    Appendix 1: three groups with n 41, 21, 31, means 24, 23, 27 and variances 81.75, 10.07,
    38.40 give W = 4.61 with 2 and 59.32 df (printed to 2 decimals, "approximately").
    """
    n = np.array([41.0, 21.0, 31.0])
    means = np.array([24.0, 23.0, 27.0])
    variances = np.array([81.75, 10.07, 38.40])
    w = welch_from_summaries(means, variances / n, n - 1)
    assert w.f_stat == pytest.approx(4.61, abs=half_unit(2))
    assert w.df1 == 2
    assert w.df2 == pytest.approx(59.32, abs=half_unit(2))
