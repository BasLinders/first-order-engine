"""
Calibration of the triggered analysis and its site-wide translation (roadmap C2.5; docs/dev/
derivations/exposure.md, sections 4 and 7.2).

Every replicate runs `analyze(dilution=...)` end to end on simulated counts: per arm the four
cells (triggered or not) x (converted or not) drawn from a multinomial, N users an arm, one
challenger. Triggered users convert at TRIGGERED_RATE in the control and LIFT higher in the
challenger; untriggered users at UNTRIGGERED_RATE in both. Designs: trigger rate 2%, 20% or 60%;
20,000 or 200,000 users an arm; LIFT 0 or 10%.

Gated (two-sided 95%, each end at 2.5%):
- the share of replicates whose site-wide interval misses the true site-wide effect
  (trigger rate x the triggered effect), absolute and relative, at most alpha;
- the trigger-imbalance check's rejections at most its level (1%);
- the untriggered users' test (`trigger_complement_effect`) at most alpha.

Reference rows: the site-wide standard error over the all-up (intention-to-treat) one, and, for a
challenger that makes SHIFT more users trigger with nobody's outcome changed, the imbalance
check's power and the triggered test's false positives.

Designs run in FOE_CALIBRATION_WORKERS processes.
"""

import math
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest

from _cells import AT_MOST, REFERENCE, cell_id, evaluate, seed_for
from foe import analyze
from foe.core.models import RiskFlag

pytestmark = pytest.mark.calibration

ENGINE = "trigger"
WORKERS = int(os.environ.get("FOE_CALIBRATION_WORKERS", min(8, os.cpu_count() or 1)))
ALPHA = 0.05
IMBALANCE_ALPHA = 0.01
REPS = 4_000
CHUNK = 500
TRIGGERED_RATE = 0.08
UNTRIGGERED_RATE = 0.04
LIFT = 0.10
SHIFT = 0.01
DESIGNS = [(r, n, lift, 0.0) for r in (0.02, 0.20, 0.60) for n in (20_000, 200_000)
           for lift in (0.0, LIFT)]
SHIFTED = [(0.20, n, 0.0, SHIFT) for n in (20_000, 200_000)]


def _cells(rate, lift, shift):
    pt, pu = TRIGGERED_RATE, UNTRIGGERED_RATE
    control = [(1 - rate) * (1 - pu), (1 - rate) * pu, rate * (1 - pt), rate * pt]
    treated = pt * (1 + lift)
    # The extra triggered users of a shifted challenger convert at the untriggered rate.
    variant = [(1 - rate - shift) * (1 - pu), (1 - rate - shift) * pu,
               rate * (1 - treated) + shift * (1 - pu), rate * treated + shift * pu]
    return np.array(control), np.array(variant)


def _simulate(design, start, reps):
    rate, n, lift, shift = design
    rng = np.random.default_rng(
        [seed_for(cell_id(ENGINE, "design", design=design)), start])
    p0, p1 = _cells(rate, lift, shift)
    c0, c1 = rng.multinomial(n, p0, size=reps), rng.multinomial(n, p1, size=reps)
    truth = rate * TRIGGERED_RATE * lift
    base = rate * TRIGGERED_RATE + (1 - rate) * UNTRIGGERED_RATE
    out = {"miss": 0, "miss_rel": 0, "imbalance": 0, "complement": 0, "triggered_rejects": 0,
           "se_ratio": 0.0}
    for a, b in zip(c0, c1):
        triggered = [int(a[2] + a[3]), int(b[2] + b[3])]
        r = analyze(["A", "B"], triggered, [int(a[3]), int(b[3])],
                    dilution={"visitors": [n, n],
                              "conversions": [int(a[1] + a[3]), int(b[1] + b[3])]})
        e = r.dilution.effects[0]
        out["miss"] += not (e.ci[0] <= truth <= e.ci[1])
        out["miss_rel"] += not (e.ci_relative[0] <= truth / base <= e.ci_relative[1])
        out["imbalance"] += RiskFlag.TRIGGER_IMBALANCE in r.risk_flags
        out["complement"] += RiskFlag.TRIGGER_COMPLEMENT_EFFECT in r.risk_flags
        out["triggered_rejects"] += bool(r.comparisons[0].is_significant)
        y0, y1 = (a[1] + a[3]) / n, (b[1] + b[3]) / n
        out["se_ratio"] += e.se / math.sqrt(y0 * (1 - y0) / n + y1 * (1 - y1) / n)
    return out


def _add(total, part):
    if total is None:
        return dict(part)
    return {key: total[key] + part[key] for key in total}


def _chunks():
    return [(s, min(CHUNK, REPS - s)) for s in range(0, REPS, CHUNK)]


_RESULTS = {}


def _get(design):
    if design not in _RESULTS:
        total = None
        for s, r in _chunks():
            total = _add(total, _simulate(design, s, r))
        _RESULTS[design] = total
    return _RESULTS[design]


@pytest.fixture(scope="module", autouse=True)
def _precomputed(request):
    """When most of the module runs, compute every design in WORKERS processes first."""
    selected = sum(1 for item in request.session.items if item.module is request.module)
    if WORKERS > 1 and selected > 4:
        tasks = [(d, s, r) for d in DESIGNS + SHIFTED if d not in _RESULTS
                 for s, r in _chunks()]
        with ProcessPoolExecutor(WORKERS) as pool:
            parts = list(pool.map(_simulate, *zip(*tasks)))
        for (d, _, _), part in zip(tasks, parts):
            _RESULTS[d] = _add(_RESULTS.get(d), part)
    yield


def _cell(report, claim, kind, value, nominal=ALPHA, **grid):
    cid = cell_id(ENGINE, claim, **grid)
    row = evaluate(ENGINE, claim, kind, nominal, value, REPS, seed_for(cid), cid)
    report.append(row)
    return row


@pytest.mark.parametrize("design", DESIGNS, ids=str)
def test_site_wide_effect_and_checks(calibration_report, design):
    out = _get(design)
    rate, n, lift, _ = design
    grid = {"trigger_rate": rate, "n": n, "lift": lift}
    rows = [
        _cell(calibration_report, "noncoverage", AT_MOST, out["miss"] / REPS, **grid),
        _cell(calibration_report, "noncoverage_relative", AT_MOST, out["miss_rel"] / REPS,
              **grid),
        _cell(calibration_report, "imbalance_size", AT_MOST, out["imbalance"] / REPS,
              nominal=IMBALANCE_ALPHA, **grid),
        _cell(calibration_report, "complement_size",
              AT_MOST, out["complement"] / REPS, **grid),
    ]
    _cell(calibration_report, "se_over_all_up",
          REFERENCE, out["se_ratio"] / REPS, **grid)
    failed = [r.message() for r in rows if r.passed is False]
    assert not failed, "\n".join(failed)


@pytest.mark.parametrize("design", SHIFTED, ids=str)
def test_trigger_moved_by_the_change(calibration_report, design):
    out = _get(design)
    rate, n, _, shift = design
    grid = {"trigger_rate": rate, "n": n, "shift": shift}
    _cell(calibration_report, "imbalance_power", REFERENCE, out["imbalance"] / REPS,
          nominal=IMBALANCE_ALPHA, **grid)
    _cell(calibration_report, "triggered_false_positives", REFERENCE,
          out["triggered_rejects"] / REPS, **grid)
