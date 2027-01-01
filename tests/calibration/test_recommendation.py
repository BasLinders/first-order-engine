"""
Calibration cells of the recommendation (`foe.analysis.recommend`), roadmap A2: the fixed and
Bayesian methods. Claims, scenarios and designs are described in `_recommendation.py`; the
mixture sequential cells are in `test_recommendation_sequential.py`, the group-sequential cells in
`test_recommendation_group_sequential.py`.
"""

import pytest

from _recommendation import (
    cells,
    check_harm_rate_null,
    check_power_reference,
    check_ship_rate_null,
    check_ship_rate_worse,
    precompute,
)

pytestmark = pytest.mark.calibration

METHODS = ("fixed", "bayesian")
ALL = cells(METHODS)


@pytest.fixture(scope="module", autouse=True)
def _precomputed(request):
    precompute(METHODS, sum(
        1 for item in request.session.items if item.module is request.module))
    yield


@pytest.mark.parametrize("method,design,reps", ALL)
def test_ship_rate_without_a_difference(calibration_report, method, design, reps):
    check_ship_rate_null(calibration_report, method, design, reps)


@pytest.mark.parametrize("method,design,reps", ALL)
def test_harm_rate_without_a_difference(calibration_report, method, design, reps):
    check_harm_rate_null(calibration_report, method, design, reps)


@pytest.mark.parametrize("method,design,reps", ALL)
def test_ship_rate_when_worse(calibration_report, method, design, reps):
    check_ship_rate_worse(calibration_report, method, design, reps)


@pytest.mark.parametrize("method,design,reps", ALL)
def test_power_reference(calibration_report, method, design, reps):
    check_power_reference(calibration_report, method, design, reps)
