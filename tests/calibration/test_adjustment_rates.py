"""
Calibration of Lin's adjustment with several covariates (roadmap B5/C3.1; docs/dev/derivations/
regression-adjustment.md, section 9).

Every replicate runs `run_lin_adjustment` end to end on simulated user rows: one challenger,
covariates half lognormal (centred at their mean) and half normal.

- Continuous designs: the outcome depends on three covariates, with slopes 0.6 in the control and
  0.9 in the challenger (so the population term matters), an effect of 0.2 at the covariate
  means and heteroskedastic normal errors. 500 or 2,000 rows; 5 or 20 covariates; 50/50 or
  20/80.
- Missing design: as a continuous design with 2,000 rows and 5 covariates, the strongest
  covariate missing with a probability that rises with its own value (not with the arm), handled
  by the missingness indicator.
- Binary designs, under no effect: conversion through a logistic link of three covariates at a 5%
  base rate; 2,000 or 5,000 rows; 5 covariates; 50/50 or 10/90.
- Skewed binary designs (reference only): 5,000 rows at a 1% base rate, where the score is
  conservative (section 5.3).

Gated (two-sided 95%): non-coverage of the effect at most alpha (continuous and missing); the
binary score's two-sided size at most alpha; the covariate imbalance check's size at most its
level (0.001). Reference rows: the adjusted over the unadjusted variance (`variance_ratio`) and
the binary score's size at a 1% rate.

Designs run in FOE_CALIBRATION_WORKERS processes, each with one BLAS thread: the fits use
matrix routines that otherwise start a thread per core in every process, and the oversubscribed
threads slow the module many times over on a CI runner.
"""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pytest

from _cells import AT_MOST, REFERENCE, cell_id, evaluate, seed_for
from foe.core.models import RiskFlag
from foe.frequentist.adjustment import run_lin_adjustment

pytestmark = pytest.mark.calibration

ENGINE = "adjustment"
WORKERS = int(os.environ.get("FOE_CALIBRATION_WORKERS", min(8, os.cpu_count() or 1)))
ALPHA = 0.05
IMBALANCE_ALPHA = 0.001
REPS = 2_000
CHUNK = 250
EFFECT = 0.2
LN_MEAN = float(np.exp(0.5))
BLAS_THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")

CONTINUOUS = [("continuous", n, p, share, 0.0) for n in (500, 2000) for p in (5, 20)
              for share in (0.5, 0.2)]
MISSING = [("missing", 2000, 5, share, 0.0) for share in (0.5, 0.2)]
BINARY = [("binary", n, 5, share, 0.05) for n in (2000, 5000) for share in (0.5, 0.1)]
SKEWED = [("binary", 5000, 5, share, 0.01) for share in (0.5, 0.1)]
ALL = CONTINUOUS + MISSING + BINARY + SKEWED


def _covariates(rng, n, p):
    half = p // 2
    return np.column_stack([rng.lognormal(0, 1, (n, half)) - LN_MEAN,
                            rng.standard_normal((n, p - half))])


def _frame(rng, kind, n, p, share, rate):
    x = _covariates(rng, n, p)
    z = np.zeros(n, dtype=int)
    z[rng.permutation(n)[: int(round(share * n))]] = 1
    if kind == "binary":
        beta = np.zeros(p)
        beta[:3] = 0.5
        prob = 1 / (1 + np.exp(-(np.log(rate / (1 - rate)) + x @ beta)))
        y = (rng.random(n) < prob).astype(float)
    else:
        b0, b1 = np.zeros(p), np.zeros(p)
        b0[:3], b1[:3] = 0.6, 0.9
        noise = rng.standard_normal(n) * (1 + 0.5 * np.abs(x[:, -1]))
        y = np.where(z == 1, EFFECT + x @ b1, x @ b0) + noise
    df = pd.DataFrame(x, columns=[f"x{j}" for j in range(p)])
    if kind == "missing":
        gap = rng.random(n) < 1 / (1 + np.exp(-(1.5 * df["x0"] - 0.5)))
        df.loc[gap, "x0"] = np.nan
    df["variant"] = np.where(z == 1, "B", "A")
    df["y"] = y
    return df


def _simulate(design, start, reps):
    kind, n, p, share, rate = design
    rng = np.random.default_rng([seed_for(cell_id(ENGINE, "design", design=design)), start])
    names = [f"x{j}" for j in range(p)]
    truth = 0.0 if kind == "binary" else EFFECT
    out = {"miss": 0, "reject": 0, "imbalance": 0, "ratio": 0.0}
    for _ in range(reps):
        df = _frame(rng, kind, n, p, share, rate)
        (row,) = run_lin_adjustment(df, "y", names, control_label="A")
        out["miss"] += not (row.ci[0] <= truth <= row.ci[1])
        out["reject"] += bool(row.p_value < ALPHA)
        out["imbalance"] += RiskFlag.COVARIATE_IMBALANCE in row.risk_flags
        out["ratio"] += row.variance_ratio if row.variance_ratio is not None else np.nan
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
        # Read by each worker when it imports NumPy (workers start fresh: spawn or forkserver).
        for var in BLAS_THREADS:
            os.environ.setdefault(var, "1")
        tasks = [(d, s, r) for d in ALL if d not in _RESULTS for s, r in _chunks()]
        with ProcessPoolExecutor(WORKERS) as pool:
            parts = list(pool.map(_simulate, *zip(*tasks)))
        for (d, _, _), part in zip(tasks, parts):
            _RESULTS[d] = _add(_RESULTS.get(d), part)
    yield


def _grid(design):
    kind, n, p, share, rate = design
    grid = {"outcome": kind, "n": n, "covariates": p, "treated_share": share}
    if kind == "binary":
        grid["rate"] = rate
    return grid


def _cell(report, claim, kind, value, nominal=ALPHA, **grid):
    cid = cell_id(ENGINE, claim, **grid)
    row = evaluate(ENGINE, claim, kind, nominal, value, REPS, seed_for(cid), cid)
    report.append(row)
    return row


def _common(report, design, out):
    grid = _grid(design)
    _cell(report, "variance_ratio", REFERENCE, out["ratio"] / REPS, **grid)
    return _cell(report, "imbalance_size", AT_MOST, out["imbalance"] / REPS,
                 nominal=IMBALANCE_ALPHA, **grid)


@pytest.mark.parametrize("design", CONTINUOUS + MISSING, ids=str)
def test_coverage(calibration_report, design):
    out = _get(design)
    rows = [_cell(calibration_report, "noncoverage", AT_MOST, out["miss"] / REPS,
                  **_grid(design)),
            _common(calibration_report, design, out)]
    failed = [r.message() for r in rows if r.passed is False]
    assert not failed, "\n".join(failed)


@pytest.mark.parametrize("design", BINARY, ids=str)
def test_binary_score_size(calibration_report, design):
    out = _get(design)
    rows = [_cell(calibration_report, "size", AT_MOST, out["reject"] / REPS, **_grid(design)),
            _common(calibration_report, design, out)]
    failed = [r.message() for r in rows if r.passed is False]
    assert not failed, "\n".join(failed)


@pytest.mark.parametrize("design", SKEWED, ids=str)
def test_binary_score_conservative_at_a_low_rate(calibration_report, design):
    out = _get(design)
    _cell(calibration_report, "size", REFERENCE, out["reject"] / REPS, **_grid(design))
    _common(calibration_report, design, out)
