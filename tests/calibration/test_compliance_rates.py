"""
Calibration of the complier average causal effect (roadmap C2.4; docs/dev/derivations/
exposure.md, sections 3 and 7.1).

Every replicate runs `analyze(exposure=...)` end to end on simulated counts: per arm the four
cells (exposed or not) x (converted or not) drawn from a multinomial, N users an arm, one
challenger. Compliers convert at COMPLIER_RATE without the change and LIFT higher with it;
never-takers at NEVER_RATE; always-takers (exposed in both arms) at ALWAYS_RATE. Designs:

- one-sided (no always-takers): complier share 0.5%, 2%, 10%, 50%; 5,000 or 50,000 users an
  arm; LIFT 0 or 20%;
- two-sided: 5% always-takers converting like treated compliers, complier share 0.5% or 2%;
- strong selection: 5% or 20% always-takers converting at 30%, never-takers at 1%, complier
  share 1% or 2%.

Gated: the share of replicates whose interval misses the true complier effect, absolute and
relative, at most alpha (two-sided 95%, one challenger, so each end at 2.5%). An unbounded set
always covers. Reference rows: the share of unbounded sets, and the delta-method (Wald)
interval's non-coverage.

Designs run in FOE_CALIBRATION_WORKERS processes.
"""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest

from _cells import AT_MOST, REFERENCE, cell_id, evaluate, seed_for
from foe import analyze
from foe.stats.distributions import norm

pytestmark = pytest.mark.calibration

ENGINE = "compliance"
WORKERS = int(os.environ.get("FOE_CALIBRATION_WORKERS", min(8, os.cpu_count() or 1)))
ALPHA = 0.05
REPS = 4_000
CHUNK = 500
COMPLIER_RATE = 0.05
NEVER_RATE = 0.03
LIFT = 0.20
DESIGNS = (  # (always share, complier share, users an arm, lift, always rate, never rate)
    [(0.0, pc, n, lift, None, NEVER_RATE)
     for pc in (0.005, 0.02, 0.10, 0.50) for n in (5_000, 50_000) for lift in (0.0, LIFT)]
    + [(0.05, pc, n, LIFT, None, NEVER_RATE)
        for pc in (0.005, 0.02) for n in (5_000, 50_000)]
    + [(pa, pc, 50_000, LIFT, 0.30, 0.01) for pa in (0.05, 0.20) for pc in (0.01, 0.02)]
)
Z = float(norm.ppf(1 - ALPHA / 2))


def _cells(design):
    pa, pc, _, lift, pay, pn = design
    treated = COMPLIER_RATE * (1 + lift)
    always = treated if pay is None else pay
    never = 1 - pc - pa
    control = [pc * (1 - COMPLIER_RATE) + never * (1 - pn), pc * COMPLIER_RATE + never * pn,
               pa * (1 - always), pa * always]
    variant = [never * (1 - pn), never * pn,
               pc * (1 - treated) + pa * (1 - always), pc * treated + pa * always]
    return np.array(control), np.array(variant)


def _simulate(design, start, reps):
    n, lift = design[2], design[3]
    rng = np.random.default_rng(
        [seed_for(cell_id(ENGINE, "design", design=design)), start])
    p0, p1 = _cells(design)
    c0 = rng.multinomial(n, p0, size=reps)
    # cells: unexposed no, unexposed yes, exposed no, yes
    c1 = rng.multinomial(n, p1, size=reps)
    truth_abs, truth_rel = COMPLIER_RATE * lift, lift
    out = {"miss": 0, "miss_rel": 0, "unbounded": 0, "unbounded_rel": 0, "wald_miss": 0}
    for a, b in zip(c0, c1):
        r = analyze(["A", "B"], [n, n], [int(a[1] + a[3]), int(b[1] + b[3])],
                    exposure={"exposed": [int(a[2] + a[3]), int(b[2] + b[3])],
                              "exposed_conversions": [int(a[3]), int(b[3])]})
        e = r.complier_effect.effects[0]
        out["miss"] += not (e.ci[0] <= truth_abs <= e.ci[1])
        out["miss_rel"] += not (e.ci_relative[0] <= truth_rel <= e.ci_relative[1])
        out["unbounded"] += not e.ci_bounded
        out["unbounded_rel"] += not e.ci_relative_bounded
        if e.estimate is None:
            out["wald_miss"] += 1
        else:
            out["wald_miss"] += abs(e.estimate - truth_abs) > Z * e.wald_se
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
        tasks = [(d, s, r) for d in DESIGNS if d not in _RESULTS for s, r in _chunks()]
        with ProcessPoolExecutor(WORKERS) as pool:
            parts = list(pool.map(_simulate, *zip(*tasks)))
        for (d, _, _), part in zip(tasks, parts):
            _RESULTS[d] = _add(_RESULTS.get(d), part)
    yield


def _cell(report, claim, kind, value, **grid):
    cid = cell_id(ENGINE, claim, **grid)
    row = evaluate(ENGINE, claim, kind, ALPHA, value, REPS, seed_for(cid), cid)
    report.append(row)
    return row


@pytest.mark.parametrize("design", DESIGNS, ids=str)
def test_complier_effect_coverage(calibration_report, design):
    out = _get(design)
    pa, pc, n, lift, pay, pn = design
    grid = {"always": pa, "compliers": pc, "n": n, "lift": lift,
            "always_rate": pay, "never_rate": pn}
    rows = [
        _cell(calibration_report, "noncoverage", AT_MOST, out["miss"] / REPS, **grid),
        _cell(calibration_report, "noncoverage_relative", AT_MOST, out["miss_rel"] / REPS,
              **grid),
    ]
    _cell(calibration_report, "unbounded", REFERENCE, out["unbounded"] / REPS, **grid)
    _cell(calibration_report, "unbounded_relative", REFERENCE, out["unbounded_rel"] / REPS,
          **grid)
    _cell(calibration_report, "noncoverage_wald",
          REFERENCE, out["wald_miss"] / REPS, **grid)
    failed = [r.message() for r in rows if r.passed is False]
    assert not failed, "\n".join(failed)
