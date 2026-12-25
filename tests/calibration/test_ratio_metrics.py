"""
Calibration cells of ratio metrics with the delta method (roadmap B1,
docs/dev/derivations/ratio-metrics.md sections 5 and 8).

Worlds (section 5): K buyers an arm; orders per buyer 1 + Poisson(0.2) ("single"), 1 + Poisson(1)
("few") or Geometric(0.25) ("heavy", mean 4, long tail); log order value 4 + u_i + e_ij with a
buyer effect u_i ~ N(0, sigma_u) and e_ij ~ N(0, 0.8). Buyers without orders are left out: the
test does not depend on them.

Every cell runs through ``ContinuousMetricEngine.ratio_test_from_sums`` on each arm's sums, which
equals the engine on the order rows with ``unit_col`` (unit tests), at a fraction of the time.

- Tails (two arms, null): orders single / few / heavy, sigma_u 0 and 1, 50 / 200 / 1,000 buyers,
  and 5,000 buyers at sigma_u 1: each tail of the two-sided 5% test at most 0.025 within 4 Monte
  Carlo standard errors.
- Coverage (two arms, the challenger's order values 5% higher): the 95% interval for the
  difference in ratios and Fieller's interval for the relative lift, from ``mean_comparisons``,
  each misses at most 0.05, orders few / heavy, sigma_u 0 and 1, 50 / 200 / 1,000 buyers.
- Several arms (null, sigma_u 1, heavy orders): three and four arms with control_label, 50 / 200 /
  1,000 buyers; the global p-value (the smallest Bonferroni-adjusted p against the control) below
  0.05 at most 0.05.
- Reference rows, never gated: the engine without ``unit_col`` on the order rows, per transaction
  with the default route (the rates of section 5.1), at 200 buyers, heavy orders, sigma_u 0 and 1.
"""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pytest

from _cells import AT_MOST, REFERENCE, cell_id, evaluate, seed_for
from foe.continuous import ContinuousMetricEngine
from foe.core.models import ContinuousMetricConfig, RatioSums

pytestmark = pytest.mark.calibration

ENGINE = "ratio_metrics"
ALPHA = 0.05
TAIL = ALPHA / 2.0
LIFT = 1.05
SIGMA_E = 0.8
WORKERS = int(os.environ.get("FOE_CALIBRATION_WORKERS", min(8, os.cpu_count() or 1)))

TAIL_REPS = 5_000
COVERAGE_REPS = 4_000
ARMS_REPS = 4_000
ENGINE_REPS = 400

ORDERS = ("single", "few", "heavy")
SIGMAS = (0.0, 1.0)
BUYERS = (50, 200, 1000)


def _orders(rng, kind, k):
    if kind == "single":
        return 1 + rng.poisson(0.2, k)
    if kind == "few":
        return 1 + rng.poisson(1.0, k)
    return rng.geometric(0.25, k)


def _arm(rng, kind, k, sigma_u, scale=1.0):
    """Per-buyer (S_i, N_i) and the order values with their buyer index."""
    n = _orders(rng, kind, k)
    u = rng.normal(0.0, sigma_u, k) if sigma_u > 0 else np.zeros(k)
    owner = np.repeat(np.arange(k), n)
    values = scale * np.exp(4.0 + u[owner] + rng.normal(0.0, SIGMA_E, owner.size))
    s = np.bincount(owner, weights=values, minlength=k)
    return s, n.astype(float), values, owner


def _sums(label, s, n):
    return RatioSums(
        label=label, units=int(s.size), sum_numerator=float(s.sum()),
        sum_denominator=float(n.sum()), sum_numerator_sq=float((s * s).sum()),
        sum_denominator_sq=float((n * n).sum()), sum_cross=float((s * n).sum()),
    )


def _true_mean(sigma_u):
    """Expected order value at scale 1: E exp(4 + u + e)."""
    return float(np.exp(4.0 + sigma_u ** 2 / 2.0 + SIGMA_E ** 2 / 2.0))


# ------------------------------------------------------------------------------------- cells


def _tails(args):
    kind, sigma_u, k, reps, seed = args
    rng = np.random.default_rng(seed)
    upper = lower = 0
    for _ in range(reps):
        a = _sums("A", *_arm(rng, kind, k, sigma_u)[:2])
        b = _sums("B", *_arm(rng, kind, k, sigma_u)[:2])
        r = ContinuousMetricEngine.ratio_test_from_sums([a, b], alpha=ALPHA)
        if r.p_value < ALPHA:
            upper += r.test_statistic > 0
            lower += r.test_statistic < 0
    return upper / reps, lower / reps


def _coverage(args):
    kind, sigma_u, k, reps, seed = args
    rng = np.random.default_rng(seed)
    mu = _true_mean(sigma_u)
    diff_true = (LIFT - 1.0) * mu
    miss_diff = miss_rel = 0
    for _ in range(reps):
        a = _sums("A", *_arm(rng, kind, k, sigma_u)[:2])
        b = _sums("B", *_arm(rng, kind, k, sigma_u, scale=LIFT)[:2])
        r = ContinuousMetricEngine.ratio_test_from_sums(
            [a, b], alpha=ALPHA, control_label="A")
        mc = r.mean_comparisons[0]
        miss_diff += not (mc.ci_low <= diff_true <= mc.ci_high)
        miss_rel += not (mc.ratio_ci_low <= LIFT <= mc.ratio_ci_high)
    return miss_diff / reps, miss_rel / reps


def _arms(args):
    n_arms, k, reps, seed = args
    rng = np.random.default_rng(seed)
    labels = [chr(ord("A") + i) for i in range(n_arms)]
    hits = 0
    for _ in range(reps):
        sums = [_sums(lbl, *_arm(rng, "heavy", k, 1.0)[:2]) for lbl in labels]
        r = ContinuousMetricEngine.ratio_test_from_sums(
            sums, alpha=ALPHA, control_label="A")
        hits += r.p_value < ALPHA
    return hits / reps


def _engine_rows(args):
    sigma_u, k, reps, seed = args
    rng = np.random.default_rng(seed)
    config = ContinuousMetricConfig(kpi="value")
    hits = 0
    for _ in range(reps):
        frames = []
        for label in ("A", "B"):
            values = _arm(rng, "heavy", k, sigma_u)[2]
            frames.append(pd.DataFrame(
                {"experience_variant_label": label, "value": values}))
        r = ContinuousMetricEngine.run_comparison_suite(pd.concat(frames), config)
        hits += r.p_value < ALPHA
    return hits / reps


TAIL_GRID = [(o, s, k) for o in ORDERS for s in SIGMAS for k in BUYERS] + [
    (o, 1.0, 5000) for o in ORDERS
]
COVERAGE_GRID = [(o, s, k) for o in ("few", "heavy") for s in SIGMAS for k in BUYERS]
ARMS_GRID = [(m, k) for m in (3, 4) for k in BUYERS]
ENGINE_GRID = [(s, 200) for s in SIGMAS]


def _run(fn, jobs):
    if WORKERS > 1:
        with ProcessPoolExecutor(max_workers=WORKERS) as pool:
            return list(pool.map(fn, jobs))
    return [fn(j) for j in jobs]


@pytest.fixture(scope="module")
def results():
    out = {}
    tail_ids = [cell_id(ENGINE, "tails", orders=o, sigma_u=s, buyers=k)
                        for o, s, k in TAIL_GRID]
    cov_ids = [cell_id(ENGINE, "coverage", orders=o, sigma_u=s, buyers=k)
               for o, s, k in COVERAGE_GRID]
    arm_ids = [cell_id(ENGINE, "global_p", arms=m, buyers=k) for m, k in ARMS_GRID]
    eng_ids = [cell_id(ENGINE, "engine_order_rows", sigma_u=s, buyers=k)
                       for s, k in ENGINE_GRID]
    jobs = (
        [(_tails, (*g, TAIL_REPS, seed_for(c))) for g, c in zip(TAIL_GRID, tail_ids)]
        + [(_coverage, (*g, COVERAGE_REPS, seed_for(c)))
            for g, c in zip(COVERAGE_GRID, cov_ids)]
        + [(_arms, (*g, ARMS_REPS, seed_for(c))) for g, c in zip(ARMS_GRID, arm_ids)]
        + [(_engine_rows, (*g, ENGINE_REPS, seed_for(c)))
            for g, c in zip(ENGINE_GRID, eng_ids)]
    )
    values = _run(_call, jobs)
    for cid, v in zip(tail_ids + cov_ids + arm_ids + eng_ids, values):
        out[cid] = v
    return out


def _call(job):
    fn, args = job
    return fn(args)


@pytest.mark.parametrize("grid", TAIL_GRID, ids=lambda g: f"{g[0]}-s{g[1]:g}-k{g[2]}")
def test_each_tail_at_most_nominal(results, calibration_report, grid):
    o, s, k = grid
    cid = cell_id(ENGINE, "tails", orders=o, sigma_u=s, buyers=k)
    upper, lower = results[cid]
    rows = [
        evaluate(ENGINE, f"tail_{side}", AT_MOST, TAIL, rate, TAIL_REPS, seed_for(cid),
                 f"{cid}/{side}")
        for side, rate in (("upper", upper), ("lower", lower))
    ]
    calibration_report.extend(rows)
    for row in rows:
        assert row.passed, row.message()


@pytest.mark.parametrize("grid", COVERAGE_GRID, ids=lambda g: f"{g[0]}-s{g[1]:g}-k{g[2]}")
def test_intervals_cover(results, calibration_report, grid):
    o, s, k = grid
    cid = cell_id(ENGINE, "coverage", orders=o, sigma_u=s, buyers=k)
    miss_diff, miss_rel = results[cid]
    rows = [
        evaluate(ENGINE, f"miss_{name}", AT_MOST, ALPHA, rate, COVERAGE_REPS, seed_for(cid),
                 f"{cid}/{name}")
        for name, rate in (("difference", miss_diff), ("relative_fieller", miss_rel))
    ]
    calibration_report.extend(rows)
    for row in rows:
        assert row.passed, row.message()


@pytest.mark.parametrize("grid", ARMS_GRID, ids=lambda g: f"arms{g[0]}-k{g[1]}")
def test_global_p_with_several_arms(results, calibration_report, grid):
    m, k = grid
    cid = cell_id(ENGINE, "global_p", arms=m, buyers=k)
    row = evaluate(ENGINE, "global_p", AT_MOST, ALPHA,
                   results[cid], ARMS_REPS, seed_for(cid), cid)
    calibration_report.append(row)
    assert row.passed, row.message()


@pytest.mark.parametrize("grid", ENGINE_GRID, ids=lambda g: f"s{g[0]:g}-k{g[1]}")
def test_engine_on_order_rows_is_reference(results, calibration_report, grid):
    s, k = grid
    cid = cell_id(ENGINE, "engine_order_rows", sigma_u=s, buyers=k)
    row = evaluate(ENGINE, "engine_order_rows", REFERENCE, ALPHA, results[cid], ENGINE_REPS,
                   seed_for(cid), cid)
    calibration_report.append(row)
    assert row.passed is None
