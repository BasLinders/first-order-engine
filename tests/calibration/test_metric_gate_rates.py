"""
Calibration of the serial gate from the primary to the secondary metrics (roadmap C2.2;
docs/dev/derivations/multiplicity.md, sections 5.2 and 7.3).

Every replicate runs `analyze` end to end on simulated counts: a primary conversion metric and
three secondary conversion metrics per visitor, correlated through a Gaussian copula with equal
correlation rho (0 or 0.5), PRIMARY_RATE and SECONDARY_RATES, N visitors an arm, 1, 2 or 4
challengers. The primary uses the fixed-horizon score test (Dunnett across challengers), the
secondaries Holm over every (metric, challenger) pair, and the default serial gate. The adjusted
p-values a gated metric keeps give the same family without the gate (metric_gate "none").

Scenarios:
- "null": every metric unchanged in every challenger;
- "primary": the primary PRIMARY_LIFT higher in every challenger, the secondaries unchanged;
- "both": every metric higher (PRIMARY_LIFT, SECONDARY_LIFT) in every challenger;
- "secondary": only the secondaries higher.

Gated: the familywise error rate over the primary and the secondaries together, with the gate, at
most alpha in "null" and "primary". Reference rows: the same rate without the gate, and the
secondaries' power (share of true secondary effects found) with and without the gate.

Designs run in FOE_CALIBRATION_WORKERS processes.
"""

import itertools
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest
from scipy.special import ndtri

from _cells import AT_MOST, REFERENCE, cell_id, evaluate, seed_for
from foe import analyze

pytestmark = pytest.mark.calibration

ENGINE = "metric_gate"
WORKERS = int(os.environ.get("FOE_CALIBRATION_WORKERS", min(8, os.cpu_count() or 1)))
ALPHA = 0.05
REPS = 4_000
CHUNK = 250
N = 4_000
PRIMARY_RATE = 0.10
SECONDARY_RATES = (0.05, 0.20, 0.30)
PRIMARY_LIFT = 0.30
SECONDARY_LIFT = 0.25
SCENARIOS = ("null", "primary", "both", "secondary")
GRID = list(itertools.product((1, 2, 4), (0.0, 0.5), SCENARIOS))
LABELS = ("control", "v1", "v2", "v3", "v4")


def _simulate(design, start, reps):
    k, rho, scenario = design
    rng = np.random.default_rng(
        [seed_for(cell_id(ENGINE, "design", design=design)), start])
    arms = list(LABELS[: k + 1])
    base = np.array((PRIMARY_RATE,) + SECONDARY_RATES)
    rates = np.tile(base, (k + 1, 1))
    if scenario in ("primary", "both"):
        rates[1:, 0] *= 1 + PRIMARY_LIFT
    if scenario in ("both", "secondary"):
        rates[1:, 1:] *= 1 + SECONDARY_LIFT
    true_secondary = scenario in ("both", "secondary")
    m = base.size
    cov = np.full((m, m), rho) + np.eye(m) * (1.0 - rho)
    chol = np.linalg.cholesky(cov)
    cut = ndtri(rates)[:, None, :]
    out = {"fwer_gate": 0, "fwer_none": 0, "power_gate": 0.0, "power_none": 0.0}
    for _ in range(reps):
        z = rng.standard_normal((k + 1, N, m)) @ chol.T
        counts = (z < cut).sum(axis=1)  # arms x metrics
        visitors = [N] * (k + 1)
        secondary = {f"s{j}": analyze(arms, visitors, counts[:, j].tolist())
                     for j in range(1, m)}
        r = analyze(arms, visitors, counts[:, 0].tolist(), secondary=secondary)
        primary_false = scenario in ("null", "secondary") and any(
            c.is_significant for c in r.comparisons)
        gate = np.array([bool(s) for m_ in r.secondary for s in m_.significant])
        none = np.array(
            [p <= ALPHA for m_ in r.secondary for p in m_.adjusted_p_values])
        if true_secondary:
            out["fwer_gate"] += primary_false
            out["fwer_none"] += primary_false
            out["power_gate"] += gate.mean()
            out["power_none"] += none.mean()
        else:
            out["fwer_gate"] += primary_false or bool(gate.any())
            out["fwer_none"] += primary_false or bool(none.any())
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
        tasks = [(d, s, r) for d in GRID if d not in _RESULTS for s, r in _chunks()]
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


@pytest.mark.parametrize("design", GRID, ids=str)
def test_gate(calibration_report, design):
    k, rho, scenario = design
    out = _get(design)
    grid = {"challengers": k, "rho": rho, "scenario": scenario}
    rows = []
    if scenario in ("null", "primary"):
        rows.append(_cell(calibration_report, "familywise_error", AT_MOST,
                          out["fwer_gate"] / REPS, **grid))
        _cell(calibration_report, "familywise_error_ungated", REFERENCE,
              out["fwer_none"] / REPS, **grid)
    else:
        _cell(calibration_report, "secondary_power",
              REFERENCE, out["power_gate"] / REPS, **grid)
        _cell(calibration_report, "secondary_power_ungated", REFERENCE,
              out["power_none"] / REPS, **grid)
    failed = [r.message() for r in rows if r.passed is False]
    assert not failed, "\n".join(failed)
