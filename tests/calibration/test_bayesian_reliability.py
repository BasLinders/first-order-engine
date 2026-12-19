"""
Reliability of the Bayesian probabilities (`BayesianEngine`), roadmap C1.7(a).

A posterior probability q(y) = P(A | y) is calibrated under the prior it was computed with:
among the experiments whose q falls in a bin, A is true in a share equal to the mean q of the
bin (docs/dev/design/calibrated-statements.md, section 2). Each design draws the true rates from
the engine's own joint prior (the arms' Beta priors, with history split by `arm_priors`, times
the lift prior on every challenger's log lift, by rejection), draws binomial data, runs
`run_probability_analysis`, and bins every challenger's `prob_beat_control` (and, with three
arms, `prob_being_best`) against whether it truly beats the control (is truly best).

- Gate cells (claim "exactly"): in every bin with at least MIN_BIN reports, the true share is
  within 4 standard errors of the bin's mean reported probability; the standard error is
  sqrt(sum q (1 - q)) / m over the bin's m reports, the spread of the share given the reports.
  This checks the implementation (posteriors, history split, lift-prior weights), not the method.
- Reference rows: worlds the prior does not describe. The control rate is about 3%
  (Beta(30, 970)) and each challenger's true log lift is N(0, tau) with tau much smaller than the
  prior's width; the engine runs with the default N(0, 1) or the narrow prior. There, reports of
  95% or more are right in as few as two thirds of experiments (section 3.2 of the note).

Designs run in FOE_CALIBRATION_WORKERS processes.

Design: docs/dev/design/calibrated-statements.md, section 4.
"""

import itertools
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest

from _cells import EXACTLY, REFERENCE, cell_id, evaluate, seed_for
from foe.bayesian import DEFAULT_LIFT_PRIOR, BayesianEngine, History, get_lift_prior
from foe.bayesian.priors import arm_priors, get_beta_prior
from foe.core.models import ExperimentInput

pytestmark = pytest.mark.calibration

ENGINE = "bayesian_reliability"
REPS = 4_000
N_SAMPLES = 20_000
MIN_BIN = 30
EDGES = (0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 1.0)
WORKERS = int(os.environ.get("FOE_CALIBRATION_WORKERS", min(8, os.cpu_count() or 1)))

# conversions, visitors, weight: 10,000 pseudo-observations at 3%
HISTORY = (3_000, 100_000, 0.1)
PRIORS = {
    "default": (DEFAULT_LIFT_PRIOR.mean_log_lift, DEFAULT_LIFT_PRIOR.std_log_lift),
    "narrow": tuple(vars(get_lift_prior(0.0, "narrow")).values()),
    "medium": tuple(vars(get_lift_prior(0.0, "medium")).values()),
    "narrow_plus5": tuple(vars(get_lift_prior(5.0, "narrow")).values()),
}

# name: (visitors per arm, lift prior, history)
GATE = {
    "flat_3arms_1000": ((1_000, 1_000, 1_000), "default", False),
    "flat_200_50": ((200, 50), "default", False),
    "hist_narrow_20000": ((20_000, 20_000), "narrow", True),
    "hist_medium_5000": ((5_000, 5_000), "medium", True),
    "hist_narrow_20000_5000": ((20_000, 5_000), "narrow", True),
    "hist_narrow_5000_20000": ((5_000, 20_000), "narrow", True),
    "hist_plus5_3arms_20000": ((20_000, 20_000, 20_000), "narrow_plus5", True),
}
# name: (tau, visitors per arm, lift prior)
WORLDS = {
    f"tau{tau}_n{n}_{prior}": (tau, n, prior)
    for (tau, n, prior) in [
        (0.02, 5_000, "default"), (0.02, 50_000, "default"),
        (0.05, 5_000, "default"), (0.05, 50_000, "default"),
        (0.15, 5_000, "default"), (0.15, 50_000, "default"),
        (0.02, 50_000, "narrow"), (0.05, 50_000, "narrow"),
    ]
}


def _lift(name):
    m, s = PRIORS[name]
    return type(DEFAULT_LIFT_PRIOR)(mean_log_lift=m, std_log_lift=s)


def _history(on):
    return History(*HISTORY) if on else None


def _run(engine, visitors, conversions, lift, history):
    results = engine.run_probability_analysis(
        ExperimentInput(visitors=list(visitors),
                        conversions=list(map(int, conversions))),
        lift_prior=lift, n_samples=N_SAMPLES, history=history,
    )
    return [r.prob_beat_control for r in results], [r.prob_being_best for r in results]


def _gate_design(name):
    """Reports and truths of one gate design, drawn from the engine's own prior."""
    visitors, prior, hist = GATE[name]
    rng = np.random.default_rng(seed_for(cell_id(ENGINE, "design", design=name)))
    engine = BayesianEngine(seed=int(rng.integers(2**32)))
    lift, history = _lift(prior), _history(hist)
    m, s = PRIORS[prior]
    a, b = arm_priors(get_beta_prior(), history, visitors)
    out = {"pbc": [], "won": [], "pbb": [], "best": []}
    for _ in range(REPS):
        while True:  # rejection: accept with the lift prior's density over its maximum
            p = rng.beta(a, b)
            x = np.log(p[1:] / p[0])
            if rng.random() < np.exp(-np.sum((x - m) ** 2) / (2 * s * s)):
                break
        pbc, pbb = _run(engine, visitors, rng.binomial(visitors, p), lift, history)
        out["pbc"] += pbc
        out["won"] += [bool(p[i] > p[0]) for i in range(1, len(p))]
        out["pbb"] += pbb
        out["best"] += [bool(np.argmax(p) == i) for i in range(1, len(p))]
    return {k: np.asarray(v, dtype=float) for k, v in out.items()}


def _world(name):
    """Reports and truths in a world of small effects the prior does not describe."""
    tau, n, prior = WORLDS[name]
    rng = np.random.default_rng(seed_for(cell_id(ENGINE, "world", design=name)))
    engine = BayesianEngine(seed=int(rng.integers(2**32)))
    lift = _lift(prior)
    pbc, won = [], []
    for _ in range(REPS):
        p0 = rng.beta(30, 970)
        p1 = min(p0 * np.exp(rng.normal(0.0, tau)), 1.0)
        q, _ = _run(engine, (n, n), rng.binomial((n, n), (p0, p1)), lift, None)
        pbc += q
        won.append(p1 > p0)
    return {"pbc": np.asarray(pbc), "won": np.asarray(won, dtype=float)}


_RESULTS = {}


def _compute(kind, name):
    return (_gate_design if kind == "gate" else _world)(name)


def _get(kind, name):
    if (kind, name) not in _RESULTS:
        _RESULTS[(kind, name)] = _compute(kind, name)
    return _RESULTS[(kind, name)]


@pytest.fixture(scope="module", autouse=True)
def _precomputed(request):
    """When most of the module runs, compute every design in WORKERS processes first."""
    jobs = [("gate", g) for g in GATE] + [("world", w) for w in WORLDS]
    selected = sum(1 for item in request.session.items if item.module is request.module)
    if WORKERS > 1 and selected > 4:
        todo = [j for j in jobs if j not in _RESULTS]
        with ProcessPoolExecutor(WORKERS) as pool:
            for job, result in zip(todo, pool.map(_compute, *zip(*todo))):
                _RESULTS[job] = result
    yield


def _bins(q, truth):
    """(label, reports, mean reported, true share, standard error) for every bin."""
    rows = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        k = (q >= lo) & ((q < hi) if hi < 1.0 else (q <= hi))
        m = int(k.sum())
        if m == 0:
            continue
        qk = q[k]
        se = float(np.sqrt(np.sum(qk * (1.0 - qk))) / m)
        rows.append((f"{lo:.2f}-{hi:.2f}", m, float(qk.mean()),
                    float(truth[k].mean()), se))
    return rows


def _record(report, claim, kind, design, q, truth, seed_key):
    failures = []
    for label, m, mean_q, share, se in _bins(q, truth):
        gated = kind == EXACTLY and m >= MIN_BIN
        cid = cell_id(ENGINE, claim, bin=label, design=design)
        row = evaluate(
            ENGINE, claim, EXACTLY if gated else REFERENCE, mean_q, share, m,
            seed_for(seed_key), cid, se=max(se, 1e-12),
        )
        report.append(row)
        if gated and not row.passed:
            failures.append(row.message())
    assert not failures, "\n".join(failures)


@pytest.mark.parametrize("design", list(GATE))
def test_prob_beat_control_is_calibrated_under_its_prior(calibration_report, design):
    r = _get("gate", design)
    _record(calibration_report, "prob_beat_control_reliability", EXACTLY, design,
            r["pbc"], r["won"], cell_id(ENGINE, "design", design=design))


@pytest.mark.parametrize("design", [d for d, v in GATE.items() if len(v[0]) > 2])
def test_prob_being_best_is_calibrated_under_its_prior(calibration_report, design):
    r = _get("gate", design)
    _record(calibration_report, "prob_being_best_reliability", EXACTLY, design,
            r["pbb"], r["best"], cell_id(ENGINE, "design", design=design))


@pytest.mark.parametrize("world", list(WORLDS))
def test_small_effect_worlds_reference_rows(calibration_report, world):
    r = _get("world", world)
    _record(calibration_report, "prob_beat_control_reliability", REFERENCE, world,
            r["pbc"], r["won"], cell_id(ENGINE, "world", design=world))


def test_priors_are_the_engine_names():
    """The table of priors above matches get_lift_prior's widths."""
    assert PRIORS["narrow"] == (0.0, 0.10)
    assert PRIORS["medium"] == (0.0, 0.25)
    assert PRIORS["default"] == (0.0, 1.0)
    assert PRIORS["narrow_plus5"][0] == pytest.approx(np.log(1.05))
    assert list(itertools.chain(GATE, WORLDS))
