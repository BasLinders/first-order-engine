"""
Gate cells for a lift prior fitted to past experiments (`estimate_lift_prior`), roadmap C1.16.

In the normal worlds N(0, 0.02), N(0, 0.05), N(0, 0.15) and the Student t worlds t1.3 (scale
0.005) and t2.3 (scale 0.02), from K = 30 past experiments, the share of the engine's reports of
0.95 or more that are wrong is at most 0.05 within 4 standard errors (claim "at most"). Per-bin
reliability and the reports per 1,000 experiments are reference rows. Shared code and the
screen: `_lift_prior_history.py`; K = 10, the shifted and the spike worlds are in
`test_lift_prior_history_reference.py`.
"""

import pytest

from _lift_prior_history import GATE_CELLS, check_bins, check_reports, check_screen, precompute

pytestmark = pytest.mark.calibration

IDS = [f"{w}-K{k}" for w, k in GATE_CELLS]


@pytest.fixture(scope="module", autouse=True)
def _precomputed(request):
    precompute(request, GATE_CELLS)
    yield


@pytest.mark.parametrize("world, k", GATE_CELLS, ids=IDS)
def test_reports_of_095_are_right(calibration_report, world, k):
    check_reports(calibration_report, world, k)


@pytest.mark.parametrize("world, k", GATE_CELLS, ids=IDS)
def test_per_bin_reliability_reference_rows(calibration_report, world, k):
    check_bins(calibration_report, world, k)


@pytest.mark.parametrize("world, k", GATE_CELLS, ids=IDS)
def test_screen_leaves_out_no_report(calibration_report, world, k):
    check_screen(calibration_report, world, k)
