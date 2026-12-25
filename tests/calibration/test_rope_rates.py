"""
Calibration of the region of practical equivalence (roadmap B4; docs/dev/derivations/
metric-roles-rope.md, section 6).

Every replicate draws one experiment and runs `analyze(rope=...)` on it with four methods: the
fixed test and the Bayesian method on the final counts, the mixture sequential test and the
group-sequential test on four equal looks. The ROPE is ±r relative (±p0·r on the difference
scale for the mixture sequential test, which has no relative interval).

At the ROPE's edge (true effect +r or -r) the status that claims more than the truth is gated at
the interval's one-sided level: `above_rope` (or `below_rope`) and `inside` each at most
`alpha_side` (0.025 for the two-sided frequentist intervals, the full 0.05 for the mixture
sequential test's always-valid interval, the posterior tail 0.05 for the Bayesian method with the
default lift prior). With no true change `inside`, and at 2r `above_rope`, are reference rows
(power). At r/2, P(ship) of the fixed test with and without the ROPE is a reference row (the
ships the ROPE turns into do_not_ship).

Designs: base rate 10% with r = 10% and 20,000 visitors an arm; 3% with r = 5% and 200,000.
Designs run in FOE_CALIBRATION_WORKERS processes.
"""

import datetime as dt
import itertools
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest

from _cells import AT_MOST, REFERENCE, cell_id, evaluate, seed_for
from foe import analyze
from foe.core.models import (
    GroupSequentialOptions,
    RecommendedAction,
    RopeStatus,
    SequentialDataPoint,
    SequentialOptions,
)

pytestmark = pytest.mark.calibration

ENGINE = "rope"
WORKERS = int(os.environ.get("FOE_CALIBRATION_WORKERS", min(8, os.cpu_count() or 1)))
REPS = 2_000
CHUNK = 250
LOOKS = 4
DRAWS = 20_000
ARMS = ["A", "B"]
METHODS = ("fixed", "bayesian", "sequential", "group_sequential")
DESIGNS = [(0.10, 0.10, 20_000), (0.03, 0.05, 200_000)]  # p0, r, visitors an arm
SHIFTS = (-1.0, 0.0, 0.5, 1.0, 2.0)  # true relative effect, in units of r
GRID = list(itertools.product(DESIGNS, SHIFTS))


def _looks(steps, step):
    cum = steps.cumsum(axis=1)  # arms x looks
    n = [step * (t + 1) for t in range(LOOKS)]
    return [SequentialDataPoint(date=dt.date(2026, 1, 1 + t), variant_name=a, visitors=n[t],
                                conversions=int(cum[i, t]))
            for t in range(LOOKS) for i, a in enumerate(ARMS)], cum[:, -1].tolist()


def _simulate(design, shift, start, reps):
    p0, r, n = design
    step = n // LOOKS
    rng = np.random.default_rng([seed_for(cell_id(ENGINE, "design", design=design,
                                                  shift=shift)), start])
    p1 = p0 * (1 + shift * r)
    rel = {"low": -r, "high": r}
    diff = {"low": -p0 * r, "high": p0 * r, "scale": "difference"}
    seq = SequentialOptions(tau=(p0 * r) ** 2)
    gsd = GroupSequentialOptions(max_visitors=2 * n)
    out = {m: dict.fromkeys(RopeStatus, 0) for m in METHODS}
    out["alpha"] = {}
    out["ship"] = {"rope": 0, "plain": 0}
    for _ in range(reps):
        steps = rng.binomial(step, np.array([[p0], [p1]]), size=(2, LOOKS))
        looks, conv = _looks(steps, step)
        total = [n, n]
        runs = {
            "fixed": analyze(ARMS, total, conv, rope=rel, recommend=True),
            "bayesian": analyze(ARMS, total, conv, method="bayesian", rope=rel,
                                options={"n_samples": DRAWS, "seed": int(rng.integers(2**31))}),
            "sequential": analyze(ARMS, total, conv, method="sequential", looks=looks,
                                  options=seq, rope=diff),
            "group_sequential": analyze(ARMS, total, conv, method="group_sequential",
                                        looks=looks, options=gsd, rope=rel),
        }
        for m, res in runs.items():
            out[m][res.rope.statuses[0]] += 1
            out["alpha"][m] = res.rope.alpha
        ship = RecommendedAction.SHIP
        out["ship"]["rope"] += runs["fixed"].recommendation.action == ship
        plain = analyze(ARMS, total, conv, recommend=True).recommendation.action
        out["ship"]["plain"] += plain == ship
    return out


def _add(total, part):
    if total is None:
        return part
    for key, value in part.items():
        if key == "alpha":
            total[key].update(value)
        else:
            for k, v in value.items():
                total[key][k] += v
    return total


def _chunks():
    return [(s, min(CHUNK, REPS - s)) for s in range(0, REPS, CHUNK)]


_RESULTS = {}


def _get(design, shift):
    if (design, shift) not in _RESULTS:
        total = None
        for s, r in _chunks():
            total = _add(total, _simulate(design, shift, s, r))
        _RESULTS[(design, shift)] = total
    return _RESULTS[(design, shift)]


@pytest.fixture(scope="module", autouse=True)
def _precomputed(request):
    """When most of the module runs, compute every design in WORKERS processes first."""
    selected = sum(1 for item in request.session.items if item.module is request.module)
    if WORKERS > 1 and selected > 4:
        tasks = [(d, sh, s, r) for d, sh in GRID if (d, sh) not in _RESULTS
                 for s, r in _chunks()]
        with ProcessPoolExecutor(WORKERS) as pool:
            parts = list(pool.map(_simulate, *zip(*tasks)))
        for (d, sh, _, _), part in zip(tasks, parts):
            _RESULTS[(d, sh)] = _add(_RESULTS.get((d, sh)), part)
    yield


def _cell(report, claim, kind, nominal, count, **grid):
    cid = cell_id(ENGINE, claim, **grid)
    row = evaluate(ENGINE, claim, kind, nominal, count / REPS, REPS, seed_for(cid), cid)
    report.append(row)
    return row


@pytest.mark.parametrize("design, shift", GRID, ids=str)
def test_rope_statuses(calibration_report, design, shift):
    out = _get(design, shift)
    rows = []
    for m in METHODS:
        level, counts = out["alpha"][m], out[m]
        grid = {"design": design, "shift": shift, "method": m}
        if shift == 1.0:
            rows.append(_cell(calibration_report, "above_rope_at_edge", AT_MOST, level,
                              counts[RopeStatus.ABOVE_ROPE], **grid))
            rows.append(_cell(calibration_report, "inside_at_edge", AT_MOST, level,
                              counts[RopeStatus.INSIDE], **grid))
        elif shift == -1.0:
            rows.append(_cell(calibration_report, "below_rope_at_edge", AT_MOST, level,
                              counts[RopeStatus.BELOW_ROPE], **grid))
            rows.append(_cell(calibration_report, "inside_at_edge", AT_MOST, level,
                              counts[RopeStatus.INSIDE], **grid))
        elif shift == 2.0:
            _cell(calibration_report, "above_rope_power", REFERENCE, level,
                  counts[RopeStatus.ABOVE_ROPE], **grid)
        else:
            _cell(calibration_report, "inside_power", REFERENCE, level,
                  counts[RopeStatus.INSIDE], **grid)
    if shift == 0.5:
        for key in ("rope", "plain"):
            _cell(calibration_report, f"ship_{key}", REFERENCE, 0.025, out["ship"][key],
                  design=design, shift=shift, method="fixed")
    failed = [r.message() for r in rows if r.passed is False]
    assert not failed, "\n".join(failed)
