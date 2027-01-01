"""
Calibration of the cross-fitted machine-learning adjustment (roadmap C3.2; docs/dev/derivations/
cross-fitted-adjustment.md, section 10).

Every replicate runs `run_ml_adjustment` end to end on simulated user rows; the covariates are
uniform.

- noise: a normal outcome unrelated to the covariates, no effect. With 60 to 100 rows and 10
  folds, where predictions that are not centred within their folds reject too often (section 4);
  with a model that overfits; and with 400 rows, 20/80 and 20 covariates.
- curved: interactions and curves in the covariates, and an effect that varies with them, so
  the population term matters.
- binary: a conversion rate that depends on the covariates through a curved logit, no effect. flat:
  a conversion rate unrelated to them.
- arms: three challengers without an effect; the family-wise rate.

The models are FOE's ridge regression and a boosting model of 20 trees in place of 60, which keeps
the module at a few minutes. The overfitting model has deep trees, leaves of 2 rows and no shrinkage.

Gated at a two-sided 5%: non-coverage of the average effect, and the rejection rate where there is
none. Reference rows: `variance_ratio`, for the curved designs also that of linear adjustment.
"""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pytest

from _cells import AT_MOST, REFERENCE, cell_id, evaluate, seed_for
from foe.frequentist.adjustment import run_lin_adjustment
from foe.frequentist.ml_adjustment import run_ml_adjustment
from foe.stats.learners import GradientBoosting

pytestmark = pytest.mark.calibration

ENGINE = "ml_adjustment"
WORKERS = int(os.environ.get("FOE_CALIBRATION_WORKERS", min(8, os.cpu_count() or 1)))
ALPHA = 0.05
BLAS_THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
CHUNKS = 16

# kind, rows, covariates, treated share, rate, model, folds, repeats, experiments
DESIGNS = [
    ("noise", 60, 5, 0.5, 0.0, "ridge", 10, 5, 4000),
    ("noise", 100, 5, 0.5, 0.0, "ridge", 10, 5, 4000),
    ("noise", 400, 20, 0.2, 0.0, "ridge", 5, 5, 4000),
    ("noise", 400, 5, 0.5, 0.0, "overfit", 5, 1, 2000),
    ("curved", 500, 5, 0.5, 0.0, "boosting", 3, 2, 2000),
    ("curved", 1000, 5, 0.1, 0.0, "boosting", 3, 2, 2000),
    ("curved", 500, 5, 0.2, 0.0, "ridge", 5, 5, 4000),
    ("binary", 500, 5, 0.5, 0.2, "boosting", 3, 2, 2000),
    ("binary", 1000, 5, 0.1, 0.05, "boosting", 3, 2, 2000),
    ("binary", 3000, 5, 0.1, 0.02, "ridge", 5, 5, 2000),
    ("flat", 1000, 5, 0.1, 0.05, "boosting", 3, 2, 2000),
    ("arms", 800, 5, 0.25, 0.0, "ridge", 5, 5, 4000),
]
MODELS = {
    "ridge": lambda: "ridge",
    "boosting": lambda: GradientBoosting(trees=20, learning_rate=0.2),
    "overfit": lambda: GradientBoosting(trees=10, depth=5, learning_rate=1.0, min_leaf=2, l2=0.01),
}


def _signal(x):
    return (10 * np.sin(np.pi * x[:, 0] * x[:, 1]) + 20 * (x[:, 2] - 0.5) ** 2
            + 10 * x[:, 3] + 5 * x[:, 4] - 14.4) / 4.9


def _intercept(rate):
    """The logit intercept that gives the base rate, by bisection on a fixed large sample."""
    s = _signal(np.random.default_rng(1).random((200_000, 5)))
    low, high = -15.0, 15.0
    for _ in range(40):
        mid = (low + high) / 2
        low, high = (mid, high) if (1 / (1 + np.exp(-mid - s))).mean() < rate else (low, mid)
    return mid


def _frame(rng, kind, n, p, share, rate, intercept):
    x = rng.random((n, p))
    variant = np.zeros(n, dtype=int)
    k = 3 if kind == "arms" else 1
    place = rng.permutation(n)
    size = int(round(share * n))
    for j in range(k):
        variant[place[j * size: (j + 1) * size]] = j + 1
    if kind == "curved":
        # The effect is 4 (x0 - 1/2) + 1/2, with mean 1/2.
        y = _signal(x) * 2 + (variant > 0) * (4 * (x[:, 0] - 0.5) + 0.5) + rng.standard_normal(n)
    elif kind in ("binary", "flat"):
        prob = 1 / (1 + np.exp(-intercept - _signal(x))) if kind == "binary" else rate
        y = (rng.random(n) < prob).astype(float)
    else:
        y = rng.standard_normal(n)
    df = pd.DataFrame(x, columns=[f"x{j}" for j in range(p)])
    df["variant"] = np.array(["A", "B", "C", "D"])[variant]
    df["y"] = y
    return df


def _simulate(design, chunk):
    kind, n, p, share, rate, model, folds, repeats, reps = design
    rng = np.random.default_rng([seed_for(cell_id(ENGINE, "design", design=design)), chunk])
    names = [f"x{j}" for j in range(p)]
    truth = 0.5 if kind == "curved" else 0.0
    intercept = _intercept(rate) if kind == "binary" else 0.0
    out = np.zeros(4)
    for i in range(chunk, reps, CHUNKS):
        df = _frame(rng, kind, n, p, share, rate, intercept)
        rows = run_ml_adjustment(df, "y", names, MODELS[model](), control_label="A", folds=folds,
                                 repeats=repeats, seed=i)
        out[0] += any(not (r.ci[0] <= truth <= r.ci[1]) for r in rows)
        out[1] += any(r.is_significant for r in rows)
        out[2] += rows[0].variance_ratio if rows[0].variance_ratio is not None else 1.0
        if kind == "curved":
            (row,) = run_lin_adjustment(df, "y", names, control_label="A")
            out[3] += row.variance_ratio
    return out


_RESULTS = {}


def _get(design):
    if design not in _RESULTS:
        _RESULTS[design] = sum(_simulate(design, c) for c in range(CHUNKS)) / design[-1]
    return _RESULTS[design]


@pytest.fixture(scope="module", autouse=True)
def _precomputed(request):
    """When most of the module runs, compute every design in WORKERS processes first."""
    selected = sum(1 for item in request.session.items if item.module is request.module)
    if WORKERS > 1 and selected > 4:
        # Read by each worker when it imports NumPy (workers start fresh: spawn or forkserver).
        for var in BLAS_THREADS:
            os.environ.setdefault(var, "1")
        tasks = [(d, c) for d in DESIGNS for c in range(CHUNKS)]
        with ProcessPoolExecutor(WORKERS) as pool:
            parts = list(pool.map(_simulate, *zip(*tasks)))
        for d in DESIGNS:
            _RESULTS[d] = sum(q for (e, _), q in zip(tasks, parts) if e == d) / d[-1]
    yield


@pytest.mark.parametrize("design", DESIGNS, ids=str)
def test_error_rate(calibration_report, design):
    kind, n, p, share, rate, model, folds, repeats, reps = design
    miss, reject, ratio, linear = _get(design)
    grid = {"outcome": kind, "n": n, "covariates": p, "treated_share": share, "model": model,
            "folds": folds, "repeats": repeats}
    if rate:
        grid["rate"] = rate

    def cell(claim, gate, value):
        cid = cell_id(ENGINE, claim, **grid)
        row = evaluate(ENGINE, claim, gate, ALPHA, value, reps, seed_for(cid), cid)
        calibration_report.append(row)
        return row

    cell("variance_ratio", REFERENCE, ratio)
    if kind == "curved":
        cell("variance_ratio_linear", REFERENCE, linear)
        gated = cell("noncoverage", AT_MOST, miss)
    else:
        gated = cell("size", AT_MOST, reject)
    assert gated.passed is not False, gated.message()
