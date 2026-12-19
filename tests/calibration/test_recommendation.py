"""
Calibration cells of the recommendation (`foe.analysis.recommend`), roadmap A2.

Every replicate runs `analyze(..., recommend=True)` end to end on simulated counts, so the cells
check the decision rules as a caller meets them: the SRM gate, the correction across
challengers, the sign rules, the mixture sequential test read at its first crossing, the
group-sequential direction from z, and the Bayesian level 0.95 ** (1 / k).

Claims (docs/dev/design/recommendation.md, section 8):

- no difference: P(the overall action is ship) at most alpha (0.05);
- no difference: P(some challenger has harm_shown) at most alpha / 2 for the frequentist and
  sequential methods (for these harm_shown is a significant lower rate, one tail of a
  two-sided test), at most 0.05 for the Bayesian method (P(beat control) <= 1 - level, the
  mirror of its ship rule);
- the first challenger worse: P(ship includes it) at most alpha / 2 (Bayesian: 0.05).

Reference rows: P(ship includes a better challenger) (power), and for the mixture sequential
test the same rate when the last look is read instead of the first crossing.

Scenarios: "null" (every rate equal); with one challenger "worse" and "better" (its rate moved
down or up); with three challengers one "mixed" run in which the first challenger is worse, the
second better and the third equal. A challenger's own action depends only on its comparison with
the control and on k (the Sidak or Bayesian level), so the mixed run gives each challenger the
distribution of a separate worse or better run with the same replicates, at a third less work.

The exact method is left out: its rule is the fixed method's code, C1.3 gates its test's rates,
and one analysis takes seconds.

Designs run in FOE_CALIBRATION_WORKERS processes, the costliest first.
"""

import datetime as dt
import itertools
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest

from _cells import AT_MOST, REFERENCE, cell_id, evaluate, seed_for
from foe import analyze
from foe.core.models import RecommendedAction, SequentialStatus

pytestmark = pytest.mark.calibration

ENGINE = "recommendation"
ALPHA = 0.05
BAYES = 0.05  # 1 - 0.95: each Bayesian rule is one-sided at the family level
WORKERS = int(os.environ.get("FOE_CALIBRATION_WORKERS", min(8, os.cpu_count() or 1)))
CHUNK = 250

# (p0, control visitors, challenger visitors per control visitor, challengers)
FIXED = list(itertools.product((0.01, 0.05), (1_000, 20_000), (1.0, 0.25), (1, 3)))
FIXED_REPS = 4_000
FIXED_EFFECT = 0.10  # relative, worse / better
BAYES_DESIGNS = list(itertools.product((0.01, 0.05), (5_000,), (1.0, 0.25), (1, 3)))
BAYES_REPS = 2_000
BAYES_DRAWS = 20_000
# (p0, daily visitors per arm, challengers); 14 daily looks, MDE 30% of p0
SEQ = list(itertools.product((0.05,), (200, 2_000), (1, 3)))
SEQ_REPS = 2_000
SEQ_DAYS = 14
SEQ_MDE = 0.30
COST = {"fixed": 1, "bayesian": 3, "sequential": 4,
    "group_sequential": 12}  # ms per analysis
DAY0 = dt.date(2026, 1, 1)
SHIP = RecommendedAction.SHIP


def _labels(k):
    return ["control"] + [f"v{i}" for i in range(k)]


def _scenarios(k):
    return ("null", "worse", "better") if k == 1 else ("null", "mixed")


def _rates(p0, k, scenario, effect):
    rates = [p0] * (k + 1)
    if scenario in ("worse", "mixed"):
        rates[1] = p0 - effect
    if scenario == "better":
        rates[1] = p0 + effect
    if scenario == "mixed":
        rates[2] = p0 + effect
    return np.array(rates)


def _where(k, side):
    """(scenario, challenger label) of the worse or better challenger."""
    if k == 1:
        return side, "v0"
    return "mixed", "v0" if side == "worse" else "v1"


def _tally(counts, rec, last_look_better=None):
    counts["ship_any"] += rec.action == SHIP
    counts["harm_any"] += any(r.harm_shown for r in rec.by_variant)
    for label in ("v0", "v1"):
        counts[f"ship_{label}"] += rec.action == SHIP and label in rec.variants
    if last_look_better is not None:
        counts["ship_better_last_look"] += last_look_better


def _simulate(method, design, scenario, start, reps):
    """Counts of the outcomes over replicates start .. start + reps of one design."""
    cid = cell_id(ENGINE, "design", method=method, design=design, scenario=scenario)
    rng = np.random.default_rng([seed_for(cid), start])
    counts = dict.fromkeys(("ship_any", "harm_any", "ship_v0", "ship_v1",
                            "ship_better_last_look"), 0)
    if method in ("fixed", "bayesian"):
        p0, n, ratio, k = design
        effect = FIXED_EFFECT * p0
        visitors = [n] + [round(n * ratio)] * k
        split = [1.0] + [ratio] * k
        rates = _rates(p0, k, scenario, effect)
        options = {"n_samples": BAYES_DRAWS,
            "seed": 0} if method == "bayesian" else None
        for _ in range(reps):
            conversions = rng.binomial(visitors, rates).tolist()
            if options:
                options["seed"] = int(rng.integers(2**31))
            result = analyze(_labels(k), visitors, conversions, method=method,
                             expected_split=split, options=options, recommend=True)
            _tally(counts, result.recommendation)
        return counts
    p0, daily, k = design
    labels = _labels(k)
    rates = _rates(p0, k, scenario, SEQ_MDE * p0)
    days = np.arange(1, SEQ_DAYS + 1)
    if method == "sequential":
        options = {"tau": (SEQ_MDE * p0) ** 2}
    else:
        options = {"max_visitors": 2 * daily * SEQ_DAYS}
    for _ in range(reps):
        cum = np.cumsum(rng.binomial(daily, rates, size=(SEQ_DAYS, k + 1)), axis=0)
        looks = [
            {"date": DAY0 + dt.timedelta(days=d), "variant_name": label,
             "visitors": int(daily * days[d]), "conversions": int(cum[d, j])}
            for d in range(SEQ_DAYS) for j, label in enumerate(labels)
        ]
        result = analyze(labels, [daily * SEQ_DAYS] * (k + 1), cum[-1].tolist(), method=method,
                         looks=looks, options=options, recommend=True)
        last = None
        if method == "sequential" and scenario != "null":
            better = 1 if scenario == "mixed" else 0
            last = (result.recommendation.action != RecommendedAction.INVESTIGATE_DATA_QUALITY
                    and result.comparisons[better].final.status == SequentialStatus.WINNER)
        _tally(counts, result.recommendation, last)
    return counts


def _jobs():
    out = []
    for method, designs, reps in (("fixed", FIXED, FIXED_REPS),
                                  ("bayesian", BAYES_DESIGNS, BAYES_REPS),
                                  ("sequential", SEQ, SEQ_REPS),
                                  ("group_sequential", SEQ, SEQ_REPS)):
        for design in designs:
            for scenario in _scenarios(design[-1]):
                out.append((method, design, scenario, reps))
    return out


def _cost(method, design):
    return COST[method] * (1 + design[-1])


_RESULTS = {}


def _chunks(reps):
    return [(s, min(CHUNK, reps - s)) for s in range(0, reps, CHUNK)]


def _sum(parts):
    total = dict.fromkeys(parts[0], 0)
    for part in parts:
        for key, value in part.items():
            total[key] += value
    return total


def _get(method, design, scenario, reps):
    key = (method, design, scenario)
    if key not in _RESULTS:
        _RESULTS[key] = _sum([_simulate(method, design, scenario, s, r)
                             for s, r in _chunks(reps)])
    return _RESULTS[key]


@pytest.fixture(scope="module", autouse=True)
def _precomputed(request):
    """When most of the module runs, compute every design in WORKERS processes first."""
    selected = sum(1 for item in request.session.items if item.module is request.module)
    if WORKERS > 1 and selected > 8:
        todo = [(m, d, s, r) for m, d, s, r in _jobs() if (m, d, s) not in _RESULTS]
        tasks = [(m, d, s, start, n) for m, d, s, r in todo for start, n in _chunks(r)]
        tasks.sort(key=lambda t: -_cost(t[0], t[1]))  # costliest first: no long tail
        with ProcessPoolExecutor(WORKERS) as pool:
            parts = list(pool.map(_simulate, *zip(*tasks)))
        grouped = {}
        for (m, d, s, _, _), part in zip(tasks, parts):
            grouped.setdefault((m, d, s), []).append(part)
        for key, value in grouped.items():
            _RESULTS[key] = _sum(value)
    yield


def _record(report, method, design, claim, kind, nominal, count, reps):
    cid = cell_id(ENGINE, claim, method=method, design=design)
    row = evaluate(ENGINE, claim, kind, nominal, count / reps, reps, seed_for(cid), cid)
    report.append(row)
    assert row.passed is not False, row.message()


def _cells(method, designs, reps):
    return [pytest.param(method, d, reps, id=f"{method}-{d}") for d in designs]


ALL = (_cells("fixed", FIXED, FIXED_REPS) + _cells("bayesian", BAYES_DESIGNS, BAYES_REPS)
       + _cells("sequential", SEQ, SEQ_REPS) + _cells("group_sequential", SEQ, SEQ_REPS))


@pytest.mark.parametrize("method,design,reps", ALL)
def test_ship_rate_without_a_difference(calibration_report, method, design, reps):
    c = _get(method, design, "null", reps)
    _record(calibration_report, method, design, "ship_rate_null", AT_MOST,
            BAYES if method == "bayesian" else ALPHA, c["ship_any"], reps)


@pytest.mark.parametrize("method,design,reps", ALL)
def test_harm_rate_without_a_difference(calibration_report, method, design, reps):
    c = _get(method, design, "null", reps)
    _record(calibration_report, method, design, "harm_shown_rate_null", AT_MOST,
            BAYES if method == "bayesian" else ALPHA / 2, c["harm_any"], reps)


@pytest.mark.parametrize("method,design,reps", ALL)
def test_ship_rate_when_worse(calibration_report, method, design, reps):
    scenario, label = _where(design[-1], "worse")
    c = _get(method, design, scenario, reps)
    _record(calibration_report, method, design, "ship_rate_worse", AT_MOST,
            BAYES if method == "bayesian" else ALPHA / 2, c[f"ship_{label}"], reps)


@pytest.mark.parametrize("method,design,reps", ALL)
def test_power_reference(calibration_report, method, design, reps):
    scenario, label = _where(design[-1], "better")
    c = _get(method, design, scenario, reps)
    _record(calibration_report, method, design, "ship_rate_better", REFERENCE, ALPHA,
            c[f"ship_{label}"], reps)
    if method == "sequential":
        _record(calibration_report, method, design, "ship_rate_better_last_look", REFERENCE,
                ALPHA, c["ship_better_last_look"], reps)
