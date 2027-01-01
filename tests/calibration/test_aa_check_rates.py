"""
Error rates and power of ``aa_check`` (roadmap item A7; docs/dev/design/aa-checks.md, section 8).

Every replicate runs the whole of ``aa_check`` on simulated orders: 5% of the users buy, a buyer
places one or more orders of lognormal size (spread 1), and an activity measure is missing for 2%
of the users. Metrics: revenue (missing is zero), a 0/1 purchase flag and the activity measure.

Gated on correct setups, with 4,000 users in two or three variants and in a 1:4 split:

- ``problem_found`` at most the sum of its two tests' levels, 0.01 for the sizes and 0.01 for the
  missing values;
- a metric that differs at most alpha, over the family of metrics and challengers.

Power on faults: a lost share of one variant's users equal to ``smallest_detectable_loss`` is
found in the 80% it states, users in two variants always, and orders sent twice in one variant
change the revenue per user but not the sizes. The last rate has no nominal value and is recorded.

The resampled rate of Welch's test and the score test is compared with the rate over fresh data.
On skewed revenue in a 1:4 split both are above alpha (section 5.1): recorded, not gated. A test
per order of users with several orders is above alpha, and must be found out.

The designs run in FOE_CALIBRATION_WORKERS processes.
"""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pytest

import foe.continuous.lognormal as lognormal
from _cells import AT_MOST, EXACTLY, REFERENCE, cell_id, evaluate, seed_for
from foe.analysis import AAStatus, aa_check
from foe.core.models import RiskFlag
from foe.stats.goodness_of_fit import detectable_loss

pytestmark = pytest.mark.calibration

ENGINE = "aa_check"
ALPHA = 0.05
REPS = 4_000
USERS = 4_000
DRAWS_PER_TEST = 2_000
WORKERS = int(os.environ.get("FOE_CALIBRATION_WORKERS", min(8, os.cpu_count() or 1)))
CHUNKS = 8
# name -> (planned split, fault)
DESIGNS = {
    "two variants": ((1, 1), None),
    "three variants": ((1, 1, 1), None),
    "split 1:4": ((1, 4), None),
    "lost users": ((1, 1), "lost"),
    "users in both": ((1, 1), "both"),
    "orders sent twice": ((1, 1), "doubled"),
}
CORRECT = [name for name, (_, fault) in DESIGNS.items() if fault is None]
RESAMPLED = [("revenue", (1, 1), "unit"), ("revenue", (1, 4), "unit"), ("buys", (1, 4), "unit"),
             ("order", (1, 1), "row")]
DATASETS = 24


def _orders(rng, split, fault=None):
    share = np.array(split) / sum(split)
    n = USERS
    if fault == "lost":
        # The loss leaves USERS users on average, the number the detectable loss is stated for.
        loss = detectable_loss(USERS, split, 0.01, 0.8)
        n = round(USERS / (1 - share[1] * loss))
    arm = rng.choice(len(split), n, p=share)
    if fault == "lost":
        arm = arm[(arm != 1) | (rng.random(n) >= loss)]
        n = arm.size
    buys = rng.random(n) < 0.05
    per_user = np.where(buys, rng.geometric(0.7, n), 1)
    user = np.repeat(np.arange(n), per_user)
    active = np.where(rng.random(n) < 0.02, np.nan, rng.gamma(2, 1, n))
    first = np.r_[True, user[1:] != user[:-1]]
    df = pd.DataFrame({
        "user": user, "arm": arm[user],
        "revenue": np.where(buys[user], rng.lognormal(3.5, 1, user.size), np.nan),
        "buys": (buys[user] & first).astype(float),
        "active": np.where(first, active[user], 0.0),
    })
    if fault == "doubled":
        df = pd.concat(
            [df, df[(df.arm == 1) & buys[user]].assign(buys=0.0, active=0.0)])
    if fault == "both":
        moved = df[df.user < 4]
        df = pd.concat([df, moved.assign(arm=1 - moved.arm)])
    return df


def _check(df, split, **kw):
    given = {"metrics": ["revenue", "buys", "active"],
        "zero_if_missing": "revenue", **kw}
    return aa_check(df, "arm", unit_col="user", expected_split=split, alpha=ALPHA, **given)


def _run(job):
    name, chunk = job
    split, fault = DESIGNS[name]
    rng = np.random.default_rng(
        [seed_for(cell_id(ENGINE, "design", design=name)), chunk])
    problem = differs = srm = 0
    full, lognormal.DRAWS = lognormal.DRAWS, DRAWS_PER_TEST
    try:
        for _ in range(REPS // CHUNKS):
            r = _check(_orders(rng, split, fault), split)
            problem += r.status == AAStatus.PROBLEM_FOUND
            differs += any(m.is_different for m in r.metrics)
            srm += r.srm.is_mismatch
    finally:
        lognormal.DRAWS = full
    return np.array([problem, differs, srm])


def _user_orders(rng):
    """Every user has orders, of a size that depends on the user."""
    n = rng.geometric(0.4, 1_000)
    user = np.repeat(np.arange(n.size), n)
    size = np.exp(rng.normal(0, 0.6, n.size)[user] + rng.normal(4, 0.5, user.size))
    return pd.DataFrame({"user": user, "arm": rng.integers(0, 2, n.size)[user], "order": size})


def _resampled(job):
    """Per dataset: the resampled rate, and whether it was flagged."""
    (metric, split, per), chunk = job
    rng = np.random.default_rng(
        [seed_for(cell_id(ENGINE, "resampled", design=(metric, split, per))), chunk])
    out = []
    for _ in range(DATASETS // CHUNKS):
        df = _user_orders(rng) if metric == "order" else _orders(rng, split)
        r = _check(df, split, metrics=metric, zero_if_missing=metric if metric == "revenue" else (),
                   resamples=2_000, resample_per=per, seed=int(rng.integers(2 ** 31)))
        out.append(
            (r.resampling[0].rate, RiskFlag.RESAMPLED_RATE_ABOVE_ALPHA in r.risk_flags))
    return out


@pytest.fixture(scope="module")
def pool():
    with ProcessPoolExecutor(WORKERS) as executor:
        yield executor


@pytest.fixture(scope="module")
def rates(pool):
    jobs = [(name, chunk) for name in DESIGNS for chunk in range(CHUNKS)]
    counts = {name: np.zeros(3) for name in DESIGNS}
    for (name, _), found in zip(jobs, pool.map(_run, jobs)):
        counts[name] += found
    return {name: dict(zip(("problem", "differs", "srm"), c / REPS)) for name, c in counts.items()}


@pytest.fixture(scope="module")
def resampled(pool):
    jobs = [(design, chunk) for design in RESAMPLED for chunk in range(CHUNKS)]
    found = {design: [] for design in RESAMPLED}
    for (design, _), rows in zip(jobs, pool.map(_resampled, jobs)):
        found[design] += rows
    return found


def _cell(report, claim, kind, nominal, estimate, reps, name):
    cid = cell_id(ENGINE, claim, design=name)
    seed = seed_for(cell_id(ENGINE, "design", design=name))
    result = evaluate(ENGINE, claim, kind, nominal, float(estimate), reps, seed, cid)
    report.append(result)
    if kind != REFERENCE:
        assert result.passed, result.message()


@pytest.mark.parametrize("name", CORRECT)
def test_a_correct_setup_is_rarely_called_a_problem(calibration_report, rates, name):
    _cell(calibration_report, "false_problem", AT_MOST,
          0.02, rates[name]["problem"], REPS, name)


@pytest.mark.parametrize("name", CORRECT)
def test_metrics_of_a_correct_setup_rarely_differ(calibration_report, rates, name):
    _cell(calibration_report, "false_difference", AT_MOST,
          ALPHA, rates[name]["differs"], REPS, name)


def test_the_detectable_loss_is_found_as_often_as_stated(calibration_report, rates):
    _cell(calibration_report, "power_lost_users", EXACTLY, 0.8, rates["lost users"]["srm"], REPS,
          "lost users")


def test_users_in_both_variants_are_always_found(rates):
    assert rates["users in both"]["problem"] == 1.0


def test_orders_sent_twice_show_in_the_metrics_only(calibration_report, rates):
    found = rates["orders sent twice"]
    _cell(calibration_report, "power_doubled_orders", REFERENCE, ALPHA, found["differs"], REPS,
          "orders sent twice")
    _cell(calibration_report, "false_problem", AT_MOST,
          0.02, found["problem"], REPS, "orders sent twice")
    assert found["differs"] > 2 * ALPHA


@pytest.mark.parametrize("design", RESAMPLED[:3], ids=str)
def test_resampled_rate(calibration_report, resampled, design):
    mean = np.mean([rate for rate, _ in resampled[design]])
    _cell(calibration_report, "resampled_rate", REFERENCE,
          ALPHA, mean, DATASETS * 2_000, str(design))
    assert 0.03 < mean < 0.10


def test_a_test_per_order_is_always_found_out(resampled):
    assert all(flagged for _, flagged in resampled[RESAMPLED[3]])
