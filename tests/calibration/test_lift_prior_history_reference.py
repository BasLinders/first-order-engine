"""
Reference rows for a lift prior fitted to past experiments (`estimate_lift_prior`), roadmap
C1.16: K = 10 in the gated worlds, and the shifted world N(-0.01, 0.02) and the spike world (70%
exactly 0, 30% N(0, 0.05)) at K = 10, 30 and 100, where the zero-centred prior is right in
about 0.75-0.90 of its reports. The share wrong among reports of 0.95 or more, the reports per
1,000 experiments and the per-bin reliability, none gated. Shared code and the screen:
`_lift_prior_history.py`; the gate cells are in `test_lift_prior_history.py`.
"""

import pytest

from _lift_prior_history import REFERENCE_CELLS, check_bins, check_reports, check_screen, precompute

pytestmark = pytest.mark.calibration

IDS = [f"{w}-K{k}" for w, k in REFERENCE_CELLS]


@pytest.fixture(scope="module", autouse=True)
def _precomputed(request):
    precompute(request, REFERENCE_CELLS)
    yield


@pytest.mark.parametrize("world, k", REFERENCE_CELLS, ids=IDS)
def test_reports_of_095_are_right(calibration_report, world, k):
    check_reports(calibration_report, world, k)


@pytest.mark.parametrize("world, k", REFERENCE_CELLS, ids=IDS)
def test_per_bin_reliability_reference_rows(calibration_report, world, k):
    check_bins(calibration_report, world, k)


@pytest.mark.parametrize("world, k", REFERENCE_CELLS, ids=IDS)
def test_screen_leaves_out_no_report(calibration_report, world, k):
    check_screen(calibration_report, world, k)
