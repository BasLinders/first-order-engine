"""
Worked case: Reboussin, DeMets, Kim & Lan (1996), "Programs for computing group sequential
boundaries using the Lan-DeMets method", version 2, Department of Biostatistics, University of
Wisconsin-Madison: published boundary tables.

Roadmap C1.6 (moved from tests/test_gsd_boundaries.py), docs/dev/design/worked-cases.md section 2.
The published values come from a trapezoidal-rule program and differ from the converged values
by up to 1.2e-4, so they are held to 2e-4 rather than half a unit in the fourth decimal
(docs/dev/derivations/group-sequential-boundaries.md).
"""

import numpy as np
import pytest

from foe.stats.group_sequential import boundaries, obrien_fleming_spent, pocock_spent


def _of2(t, alpha=0.05):
    return [2 * obrien_fleming_spent(x, alpha / 2) for x in t]


PUBLISHED = [
    # (times, cumulative alpha, sides, published boundaries)
    ([0.2, 0.4, 0.6, 0.8, 1.0], _of2([0.2, 0.4, 0.6, 0.8, 1.0]), 2,
     [4.8769, 3.3569, 2.6803, 2.2898, 2.0310]),
    ([0.1, 0.4, 0.75, 1.0], _of2([0.1, 0.4, 0.75, 1.0]), 2,
     [6.9914, 3.3569, 2.3449, 2.0125]),
    ([1 / 3, 2 / 3, 1.0], _of2([1 / 3, 2 / 3, 1.0]), 2,
     [3.7103, 2.5114, 1.9930]),
    ([0.2, 0.4, 0.6, 0.8, 1.0], [pocock_spent(x, 0.05) for x in [0.2, 0.4, 0.6, 0.8, 1.0]], 1,
     [2.1762, 2.1437, 2.1132, 2.0895, 2.0709]),
    ([0.2292, 0.3333], [0.05 * 0.2292, 0.05 * 0.3333], 2,
     [2.5284, 2.6098]),
]


@pytest.mark.parametrize("times, spent, sides, published", PUBLISHED)
def test_published_boundary_tables(times, spent, sides, published):
    got = boundaries(times, spent, sides)
    assert np.max(np.abs(got - np.array(published))) < 2e-4
