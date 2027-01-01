"""
Worked case: Agresti & Min (2001), "On small-sample confidence intervals for parameters in
discrete distributions", Biometrics 57(3), Table 3: the Chan-Zhang exact unconditional score
interval for p1 - p2, 95%, n1 = n2 = 10, printed to 3 decimals.

Roadmap C1.6 (moved from tests/test_exact_unconditional.py), docs/dev/design/worked-cases.md
section 2.
"""

import pytest

from _cases import half_unit
from foe.stats import exact_unconditional as eu

TABLE_3 = {
    (5, 0): (0.118, 0.813),
    (5, 1): (-0.020, 0.741),
    (5, 2): (-0.146, 0.671),
    (5, 3): (-0.256, 0.601),
    (5, 4): (-0.369, 0.539),
    (5, 5): (-0.456, 0.456),
    (2, 0): (-0.129, 0.556),
    (2, 1): (-0.280, 0.464),
    (2, 2): (-0.386, 0.386),
    (2, 3): (-0.490, 0.309),
    (2, 4): (-0.585, 0.229),
}


@pytest.mark.parametrize("table, limits", TABLE_3.items())
def test_table_3(table, limits):
    low, high = eu.interval(table[0], 10, table[1], 10,
                            eu.DIFFERENCE, 0.05, "two-sided")
    assert low == pytest.approx(limits[0], abs=half_unit(3))
    assert high == pytest.approx(limits[1], abs=half_unit(3))
