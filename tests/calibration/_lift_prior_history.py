"""
Shared code of the calibration modules for a lift prior fitted to past experiments
(`estimate_lift_prior`), roadmap C1.16: `test_lift_prior_history.py` (gate cells) and
`test_lift_prior_history_reference.py` (reference rows).

Each cell is a world of true log lifts and a history size K. For each of HISTORIES histories,
K past experiments are drawn from the world (visitors log-uniform in 5,000-100,000 an arm, a
control rate of 3%; a row without a conversion in an arm is left out), the prior is fitted with
`estimate_lift_prior`, and NEW new experiments at 50,000 visitors an arm are drawn from the same
world. A report is a `prob_beat_control` of 0.95 or more from `run_probability_analysis` under
the fitted prior; it is right when the true lift is positive.

Running the engine on every new experiment would take hours, so a screen picks the ones that can
give a report: the closed-form posterior P(lift > 0) under the fitted mixture and a normal
approximation to the likelihood. The engine runs on a random sample of at most ENGINE_CAP of the
experiments with a screen value of SCREEN or more, which gives an unbiased share right among
the engine's reports. A second sample of UNSCREENED experiments runs without the screen: it
gives the per-bin reliability rows and counts the reports the screen left out that carry no
`low_effective_sample_size` flag: none in any cell (gated everywhere since C1.20).

Design: docs/dev/derivations/lift-prior-history.md, sections 5 and 8.
"""

import math
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import norm

from _cells import AT_MOST, REFERENCE, cell_id, evaluate, seed_for
from foe.bayesian import BayesianEngine, estimate_lift_prior
from foe.core.models import ExperimentInput, RiskFlag

ENGINE = "lift_prior_history"
RATE = 0.03
VISITORS = 50_000
HISTORIES = 100
NEW = 1_000
SCREEN = 0.90
ENGINE_CAP = 2_000
UNSCREENED = 1_000
N_SAMPLES = 20_000
EDGES = (0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 1.0)
WORKERS = int(os.environ.get("FOE_CALIBRATION_WORKERS", min(8, os.cpu_count() or 1)))

WORLDS = {
    "normal_0.02": ("normal", 0.0, 0.02),
    "normal_0.05": ("normal", 0.0, 0.05),
    "normal_0.15": ("normal", 0.0, 0.15),
    "t1.3_0.005": ("t", 1.3, 0.005),
    "t2.3_0.02": ("t", 2.3, 0.02),
    "shifted": ("normal", -0.01, 0.02),
    "spike": ("spike", 0.7, 0.05),
}
GATED_WORLDS = ("normal_0.02", "normal_0.05", "normal_0.15", "t1.3_0.005", "t2.3_0.02")
GATE_CELLS = [(w, k) for w in GATED_WORLDS for k in (30, 100)]
REFERENCE_CELLS = [(w, k) for w in WORLDS for k in (
    10, 30, 100) if (w, k) not in GATE_CELLS]


def _gated(world, k):
    return world in GATED_WORLDS and k >= 30


def _lifts(world, size, rng):
    kind, a, b = WORLDS[world]
    if kind == "normal":
        return a + b * rng.standard_normal(size)
    if kind == "t":
        return b * rng.standard_t(a, size)
    lift = b * rng.standard_normal(size)
    lift[rng.random(size) < a] = 0.0
    return lift


def _experiments(lift, visitors, rng):
    x0 = rng.binomial(visitors, RATE, size=np.shape(lift))
    x1 = rng.binomial(visitors, np.minimum(RATE * np.exp(lift), 1.0))
    return x0, x1


def _screen(x0, x1, prior):
    """Closed-form P(lift > 0) under the mixture and a normal likelihood for the log lift."""
    y = np.log((x1 + 0.5) / (x0 + 0.5))
    v = 1.0 / (x1 + 0.5) + 1.0 / (x0 + 0.5)
    s2 = np.square(prior.scales)[None, :]
    w = np.asarray(prior.weights)[None, :]
    total = s2 + v[:, None]
    with np.errstate(divide="ignore"):
        log_r = np.log(w) + norm.logpdf(y[:, None], 0.0, np.sqrt(total))
    r = np.exp(log_r - log_r.max(axis=1, keepdims=True))
    r /= r.sum(axis=1, keepdims=True)
    mean = y[:, None] * s2 / total
    sd = np.sqrt(s2 * v[:, None] / total)
    return np.sum(r * norm.cdf(mean / sd), axis=1)


def _engine_q(engine, x0, x1, prior):
    """The engine's prob_beat_control, and whether it carries the low-ESS flag."""
    data = ExperimentInput(visitors=[VISITORS, VISITORS],
                           conversions=[int(x0), int(x1)])
    r = engine.run_probability_analysis(data, lift_prior=prior, n_samples=N_SAMPLES)[0]
    return r.prob_beat_control, RiskFlag.LOW_EFFECTIVE_SAMPLE_SIZE in r.risk_flags


def _compute(world, k):
    """Engine reports on screened and unscreened new experiments of one cell."""
    rng = np.random.default_rng(seed_for(cell_id(ENGINE, "cell", world=world, k=k)))
    engine = BayesianEngine(seed=int(rng.integers(2**32)))
    priors, candidates, unscreened = [], [], []
    for h in range(HISTORIES):
        n = np.exp(rng.uniform(math.log(5_000), math.log(100_000), k)).astype(int)
        x0, x1 = _experiments(_lifts(world, k, rng), n, rng)
        # A row without a conversion in an arm is refused by estimate_lift_prior; a caller
        # leaves it out (rare: an extreme lift in a fat-tailed world).
        keep = (x0 > 0) & (x1 > 0)
        priors.append(estimate_lift_prior(np.column_stack([x0, n, x1, n])[keep]))
        lift = _lifts(world, NEW, rng)
        x0, x1 = _experiments(lift, VISITORS, rng)
        q = _screen(x0, x1, priors[h])
        candidates += [(h, a, b, t)
                        for a, b, t, s in zip(x0, x1, lift, q) if s >= SCREEN]
        if h < UNSCREENED // 10:
            unscreened += [(h, a, b, t, s)
                            for a, b, t, s in list(zip(x0, x1, lift, q))[:10]]
    picked = rng.permutation(len(candidates))[:ENGINE_CAP]
    screened = [(*_engine_q(engine, a, b, priors[h]), t > 0)
                for h, a, b, t in (candidates[i] for i in picked)]
    free = [(*_engine_q(engine, a, b, priors[h]), t > 0, s)
             for h, a, b, t, s in unscreened]
    return {
        "candidates": len(candidates),
        "screened": np.asarray(screened, dtype=float).reshape(-1, 3),
        "free": np.asarray(free, dtype=float).reshape(-1, 4),
    }


_RESULTS = {}


def _get(world, k):
    if (world, k) not in _RESULTS:
        _RESULTS[(world, k)] = _compute(world, k)
    return _RESULTS[(world, k)]


def precompute(request, cells):
    """When most of a module runs, compute its cells in WORKERS processes first."""
    selected = sum(1 for item in request.session.items if item.module is request.module)
    if WORKERS > 1 and selected > 4:
        todo = [c for c in cells if c not in _RESULTS]
        with ProcessPoolExecutor(WORKERS) as pool:
            for cell, result in zip(todo, pool.map(_compute, *zip(*todo))):
                _RESULTS[cell] = result


def _seed(world, k):
    return seed_for(cell_id(ENGINE, "cell", world=world, k=k))


def check_reports(report, world, k):
    """Share wrong among the engine's reports of 0.95 or more, and the reports per 1,000."""
    r = _get(world, k)
    q, flagged, right = r["screened"].T if r["screened"].size else (np.empty(0),) * 3
    hi = q >= 0.95
    m = int(hi.sum())
    per_1000 = 1000.0 * (m / max(q.size, 1)) * r["candidates"] / (HISTORIES * NEW)
    report.append(evaluate(
        ENGINE, "reports_per_1000", REFERENCE, 0.0, per_1000, HISTORIES * \
            NEW, _seed(world, k),
        cell_id(ENGINE, "reports_per_1000", world=world, k=k),
    ))
    report.append(evaluate(
        ENGINE, "low_ess_share_of_095_reports", REFERENCE, 0.0,
        float(flagged[hi].mean()) if m else 0.0, max(m, 1), _seed(world, k),
        cell_id(ENGINE, "low_ess_share_of_095_reports", world=world, k=k),
    ))
    if m == 0:
        return
    kind = AT_MOST if _gated(world, k) else REFERENCE
    row = evaluate(
        ENGINE, "share_wrong_of_095_reports", kind, 0.05, float(
            1.0 - right[hi].mean()), m,
        _seed(world, k), cell_id(ENGINE, "share_wrong_of_095_reports", world=world, k=k),
    )
    report.append(row)
    assert row.passed is not False, row.message()


def check_bins(report, world, k):
    """Per-bin reliability of the unscreened sample (reference rows)."""
    q, _, truth, _ = _get(world, k)["free"].T
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        sel = (q >= lo) & ((q < hi) if hi < 1.0 else (q <= hi))
        m = int(sel.sum())
        if m == 0:
            continue
        se = float(np.sqrt(np.sum(q[sel] * (1.0 - q[sel]))) / m)
        report.append(evaluate(
            ENGINE, "prob_beat_control_reliability", REFERENCE, float(q[sel].mean()),
            float(truth[sel].mean()), m, _seed(world, k),
            cell_id(ENGINE, "prob_beat_control_reliability", bin=f"{lo:.2f}-{hi:.2f}",
                    world=world, k=k),
            se=max(se, 1e-12),
        ))


def check_screen(report, world, k):
    """Reports in the unscreened sample that the screen left out, without the low-ESS flag:
    none in any cell. (Before C1.20, a prior fitted on 10 past experiments close to a point mass
    and an effect far outside it could put all of the engine's draws on one side of 0, a report
    of 1.0 where the posterior under the prior is near 0.5; such cells were not gated.)
    """
    q, flagged, _, screen = _get(world, k)["free"].T
    missed = int(((q >= 0.95) & (screen < SCREEN) & (flagged == 0)).sum())
    report.append(evaluate(
        ENGINE, "unflagged_reports_below_screen", REFERENCE, 0.0, float(missed), len(q),
        _seed(world, k), cell_id(
            ENGINE, "unflagged_reports_below_screen", world=world, k=k),
    ))
    assert missed == 0, f"{missed} reports below the screen in {world}, K={k}"
