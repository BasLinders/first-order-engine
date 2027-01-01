"""
Reference rows of the methods_disagree flag (`analyze(sensitivity=[...])`), roadmap C1.1.

Every replicate runs `analyze` end to end twice on the same simulated counts: the fixed primary
with a Bayesian check, and the Bayesian primary with a fixed check. A row is the share of
experiments with `methods_disagree` for one pair, design and true lift. There is no nominal rate
for disagreement, so every row is a reference row (recorded for the validation page, never
gated); the nominal column holds 0.05 for the report's format only.

Designs: base rates 1% and 5%, 5,000 control visitors, equal arms and 4:1, one and three
challengers; the first challenger's rate moved by -20%, -10%, 0, +10% and +20% (relative), the
others equal to the control. Bayesian: default priors, 20,000 draws.

The exact method is left out: one analysis takes about 2 seconds at 100 visitors an arm, too slow
for a Monte Carlo row (docs/dev/design/primary-analysis.md, section 7).

Designs run in FOE_CALIBRATION_WORKERS processes.
"""

import itertools
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest

from _cells import REFERENCE, cell_id, evaluate, seed_for
from foe import analyze
from foe.analysis import BayesianOptions
from foe.core.models import RiskFlag

pytestmark = pytest.mark.calibration

ENGINE = "methods_disagree"
WORKERS = int(os.environ.get("FOE_CALIBRATION_WORKERS", min(8, os.cpu_count() or 1)))
REPS = 1_000
CHUNK = 250
DRAWS = 20_000
DESIGNS = list(itertools.product((0.01, 0.05), (5_000,), (1.0, 0.25), (1, 3)))
LIFTS = (-0.20, -0.10, 0.0, 0.10, 0.20)
PAIRS = (("fixed", "bayesian"), ("bayesian", "fixed"))


def _simulate(design, lift, start, reps):
    """Experiments with methods_disagree, per pair, over replicates start .. start + reps."""
    p0, n, ratio, k = design
    cid = cell_id(ENGINE, "design", design=design, lift=lift)
    rng = np.random.default_rng([seed_for(cid), start])
    labels = ["control"] + [f"v{i}" for i in range(k)]
    visitors = [n] + [round(n * ratio)] * k
    split = [1.0] + [ratio] * k
    rates = np.array([p0] * (k + 1))
    rates[1] = p0 * (1 + lift)
    counts = dict.fromkeys(PAIRS, 0)
    for _ in range(reps):
        conversions = rng.binomial(visitors, rates).tolist()
        seed = int(rng.integers(2**31))
        bayes = {"n_samples": DRAWS, "seed": seed}
        for primary, check in PAIRS:
            if primary == "bayesian":
                options, sensitivity = bayes, [check]
            else:
                options, sensitivity = None, [BayesianOptions(**bayes)]
            result = analyze(labels, visitors, conversions, method=primary,
                             expected_split=split, options=options, sensitivity=sensitivity)
            counts[(primary, check)] += RiskFlag.METHODS_DISAGREE in result.risk_flags
    return counts


_RESULTS = {}


def _chunks():
    return [(s, min(CHUNK, REPS - s)) for s in range(0, REPS, CHUNK)]


def _sum(parts):
    total = dict.fromkeys(PAIRS, 0)
    for part in parts:
        for key, value in part.items():
            total[key] += value
    return total


def _get(design, lift):
    if (design, lift) not in _RESULTS:
        _RESULTS[(design, lift)] = _sum([_simulate(design, lift, s, r)
                  for s, r in _chunks()])
    return _RESULTS[(design, lift)]


@pytest.fixture(scope="module", autouse=True)
def _precomputed(request):
    """When most of the module runs, compute every design in WORKERS processes first."""
    selected = sum(1 for item in request.session.items if item.module is request.module)
    if WORKERS > 1 and selected > 8:
        todo = [(d, lift)
                 for d in DESIGNS for lift in LIFTS if (d, lift) not in _RESULTS]
        todo.sort(key=lambda job: -job[0][-1])  # three challengers first: no long tail
        tasks = [(d, lift, s, r) for d, lift in todo for s, r in _chunks()]
        with ProcessPoolExecutor(WORKERS) as pool:
            parts = list(pool.map(_simulate, *zip(*tasks)))
        grouped = {}
        for (d, lift, _, _), part in zip(tasks, parts):
            grouped.setdefault((d, lift), []).append(part)
        for key, value in grouped.items():
            _RESULTS[key] = _sum(value)
    yield


@pytest.mark.parametrize("design", DESIGNS, ids=str)
@pytest.mark.parametrize("lift", LIFTS)
def test_disagreement_rate_reference(calibration_report, design, lift):
    counts = _get(design, lift)
    for primary, check in PAIRS:
        claim = f"disagree_{primary}_vs_{check}"
        cid = cell_id(ENGINE, claim, design=design, lift=lift)
        row = evaluate(ENGINE, claim, REFERENCE, 0.05, counts[(primary, check)] / REPS, REPS,
                       seed_for(cid), cid)
        calibration_report.append(row)
        assert row.passed is None
