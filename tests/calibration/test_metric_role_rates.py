"""
Calibration of secondary and guardrail metrics (roadmap B3; docs/dev/derivations/metric-roles-rope.md).

Every replicate runs `analyze` end to end on simulated counts.

Corrections across secondary metrics. Five conversion metrics per visitor, correlated through a
Gaussian copula with equal correlation rho (-0.2, 0, 0.5, 0.9), base rates 5%, 10%, 20%, 3% and
30%, 2,000 visitors an arm, one or two challengers. Under the global null every metric is
unchanged; in the mixed design metrics 1 and 2 are 25% higher in every challenger. The family is
every (metric, challenger) pair. Holm and Benjamini-Yekutieli are gated at every rho:
Holm's familywise error and BY's false discovery rate hold under any dependence. Benjamini-Hochberg
is gated at rho >= 0, where the two-sided p-values of the copula are positively dependent, and
recorded at rho = -0.2. The uncorrected rate and the power are reference rows.

e-BH over mSPRT. Three metrics (5%, 10%, 20%), correlated at rho 0 and 0.6, 4,000 visitors an arm
in eight equal looks, tau 1e-4, all unchanged. The familywise error of e-BH at alpha 0.05 is
gated at the last look (through analyze) and at the first look where any metric is rejected
(the e-values of every look through the same e_bh): an e-process stopped at any time is an
e-value, so both are at most alpha.

Guardrails. A guardrail whose true effect sits at its margin (relative, -m for higher-is-better,
+m for lower-is-better) is declared non-inferior at most at the interval's one-sided level
(alpha_per_comparison / 2), and two independent guardrails at their margins are both declared
non-inferior at most at that level (an intersection-union test). With no true change the
regressed rate is at most the same level, and the non-inferior rate is a reference row (power).
Base rates 5% and 20%, margins 5% and 10%, 20,000 visitors an arm, one or two challengers.

Recommendation. A primary 20% better (5% base, 20,000 visitors an arm) with one guardrail at its
10% margin ships at most at the guardrail's level; with the guardrail unchanged, and with no
guardrail, P(ship) is a reference row.

ROPE (B4). A primary on a 3% base rate, 200,000 visitors an arm, with a ROPE of +-5% relative
(+-0.15 points on the difference for the mixture sequential test, which has no relative
interval). In each replicate the challengers' true effect sits at the ROPE's upper edge, at its
lower edge, and at 0. At the upper edge P(above_rope) and P(inside) are each at most the
interval's one-sided level, at the lower edge P(below_rope) and P(inside); P(inside) at 0 is a
reference row (power). Methods: fixed (one and two challengers), Bayesian (the equal-tailed
posterior interval, 20,000 draws, one and two challengers), group-sequential and mixture
sequential (four equal looks, the interval at the last look).

Designs run in FOE_CALIBRATION_WORKERS processes.
"""

import datetime as dt
import itertools
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest
from scipy.special import ndtri

from _cells import AT_MOST, REFERENCE, cell_id, evaluate, seed_for
from foe import analyze
from foe.core.models import (
    GroupSequentialOptions,
    GuardrailOutcome,
    MetricSpec,
    RecommendedAction,
    RopeStatus,
    SequentialDataPoint,
    SequentialOptions,
)
from foe.stats.multiple_testing import e_bh

pytestmark = pytest.mark.calibration

ENGINE = "metric_roles"
WORKERS = int(os.environ.get("FOE_CALIBRATION_WORKERS", min(8, os.cpu_count() or 1)))
ALPHA = 0.05
CHUNK = 500

# Corrections across secondary metrics
FAMILY_REPS = 2_000
FAMILY_N = 2_000
FAMILY_RATES = (0.05, 0.10, 0.20, 0.03, 0.30)
FAMILY_LIFT = 0.25
CORRECTIONS = ("holm", "benjamini_hochberg", "benjamini_yekutieli", "none")
FAMILY = list(itertools.product((-0.2, 0.0, 0.5, 0.9), (1, 2), ("null", "mixed")))

# e-BH over mSPRT
EBH_REPS = 1_000
EBH_N = 4_000
EBH_LOOKS = 8
EBH_RATES = (0.05, 0.10, 0.20)
EBH_TAU = 1e-4
EBH = [(0.0,), (0.6,)]

# Guardrails
GUARD_REPS = 4_000
GUARD_N = 20_000
GUARD = [(p0, m, d, 1) for p0, m, d in itertools.product(
    (0.05, 0.20), (0.05, 0.10), ("higher_is_better", "lower_is_better"))]
GUARD += [(0.05, 0.10, "higher_is_better", 2), (0.20, 0.05, "lower_is_better", 2)]

# Recommendation
REC_REPS = 4_000
REC = [(0.05, 0.20, 0.20, 0.10)]  # primary base, primary lift, guardrail base, margin

# ROPE
ROPE_REPS = 4_000
ROPE_N = 200_000
ROPE_BASE = 0.03
ROPE_R = 0.05                      # relative half-width
ROPE_R_DIFF = ROPE_BASE * ROPE_R   # the same on the difference
ROPE_LOOKS = 4
ROPE_TAU = ROPE_R_DIFF ** 2
ROPE = [("fixed", 1), ("fixed", 2), ("bayesian", 1), ("bayesian", 2), ("group_sequential", 1),
        ("sequential", 1)]

ARMS = ("control", "v0", "v1")


def _rng(kind, design, start):
    return np.random.default_rng([seed_for(cell_id(ENGINE, kind, design=design)), start])


def _visitors(rng, arms, n, rates, rho):
    """Per-visitor 0/1 outcomes, shape (arms, n, K): a Gaussian copula with equal correlation."""
    k = rates.shape[1]
    cov = np.full((k, k), rho) + np.eye(k) * (1.0 - rho)
    z = rng.standard_normal((arms, n, k)) @ np.linalg.cholesky(cov).T
    return z < ndtri(rates)[:, None, :]


def _fixed(variants, n, conversions, **kw):
    return analyze(list(variants), [n] * len(variants), [int(c) for c in conversions], **kw)


# --------------------------------------------------------------------- #
#  Simulation
# --------------------------------------------------------------------- #

def _family(design, start, reps):
    rho, k, scenario = design
    rng = _rng("family", design, start)
    arms = ARMS[: k + 1]
    rates = np.tile(FAMILY_RATES, (k + 1, 1))
    true = np.zeros(len(FAMILY_RATES), dtype=bool)
    if scenario == "mixed":
        rates[1:, :2] *= 1 + FAMILY_LIFT
        true[:2] = True
    true = np.repeat(true, k)  # (metric, challenger) pairs, metric-major
    out = {c: {"fwer": 0, "fdp": 0.0, "power": 0.0} for c in CORRECTIONS}
    for _ in range(reps):
        counts = _visitors(rng, k + 1, FAMILY_N, rates, rho).sum(axis=1)  # (arms, K)
        secondary = {f"m{j}": _fixed(arms, FAMILY_N, counts[:, j])
                     for j in range(len(FAMILY_RATES))}
        primary = rng.binomial(FAMILY_N, 0.10, k + 1)
        for c in CORRECTIONS:
            r = _fixed(arms, FAMILY_N, primary, secondary=secondary, metric_correction=c)
            hits = np.array([bool(s) for m in r.secondary for s in m.significant])
            false = int((hits & ~true).sum())
            out[c]["fwer"] += false > 0
            out[c]["fdp"] += false / max(int(hits.sum()), 1)
            if true.any():
                out[c]["power"] += (hits & true).sum() / true.sum()
    return out


def _looks(outcomes, arms):
    """Cumulative counts of every look; outcomes has shape (arms, n)."""
    n = outcomes.shape[1]
    edges = [n * (i + 1) // EBH_LOOKS for i in range(EBH_LOOKS)]
    cum = np.cumsum(outcomes, axis=1)
    return [SequentialDataPoint(date=dt.date(2026, 1, 1) + dt.timedelta(days=i),
                                variant_name=arm, visitors=e, conversions=int(cum[a, e - 1]))
            for i, e in enumerate(edges) for a, arm in enumerate(arms)]


def _ebh(design, start, reps):
    (rho,) = design
    rng = _rng("ebh", design, start)
    arms = ARMS[:2]
    rates = np.tile(EBH_RATES, (2, 1))
    opts = SequentialOptions(tau=EBH_TAU)
    specs = [MetricSpec(name=f"m{j}", role="secondary", scale="difference")
             for j in range(len(EBH_RATES))]
    out = {"last": 0, "any": 0}
    for _ in range(reps):
        x = _visitors(rng, 2, EBH_N, rates, rho)
        secondary = {}
        for j in range(len(EBH_RATES)):
            looks = _looks(x[:, :, j], arms)
            secondary[f"m{j}"] = analyze(list(arms), [EBH_N] * 2, x[:, :, j].sum(axis=1).tolist(),
                                         method="sequential", looks=looks, options=opts)
        primary = rng.binomial(EBH_N, 0.10, 2)
        r = _fixed(arms, EBH_N, primary, secondary=secondary, metrics=specs,
                   metric_correction="e_bh")
        out["last"] += any(m.significant[0] for m in r.secondary)
        llr = np.array([[p.llr for p in s.comparisons[0].looks] for s in secondary.values()])
        out["any"] += any((e_bh(np.exp(llr[:, t])) <= ALPHA).any() for t in range(llr.shape[1]))
    return out


def _guard(design, start, reps):
    p0, m, direction, k = design
    rng = _rng("guard", design, start)
    arms = ARMS[: k + 1]
    harm = p0 * (1 - m) if direction == "higher_is_better" else p0 * (1 + m)
    specs = [MetricSpec(name=g, role="guardrail", margin=m, direction=direction)
             for g in ("g1", "g2", "g0")]
    out = {"ni_margin": 0, "ni_both": 0, "ni_null": 0, "reg_null": 0, "alpha": None}
    for _ in range(reps):
        at = [rng.binomial(GUARD_N, [p0] + [harm] * k) for _ in range(2)]
        null = rng.binomial(GUARD_N, [p0] * (k + 1))
        primary = rng.binomial(GUARD_N, [0.10] * (k + 1))
        r = _fixed(arms, GUARD_N, primary, metrics=specs, guardrails={
            "g1": _fixed(arms, GUARD_N, at[0]), "g2": _fixed(arms, GUARD_N, at[1]),
            "g0": _fixed(arms, GUARD_N, null)})
        g1, g2, g0 = r.guardrails
        out["alpha"] = g1.alpha
        ni = GuardrailOutcome.NON_INFERIOR
        out["ni_margin"] += g1.outcomes[0] == ni
        out["ni_both"] += g1.outcomes[0] == ni and g2.outcomes[0] == ni
        out["ni_null"] += g0.outcomes[0] == ni
        out["reg_null"] += g0.outcomes[0] == GuardrailOutcome.REGRESSED
    return out


def _rec(design, start, reps):
    p0, lift, g0, m = design
    rng = _rng("rec", design, start)
    arms = ARMS[:2]
    spec = [MetricSpec(name="g", role="guardrail", margin=m)]
    out = {"margin": 0, "null": 0, "none": 0, "alpha": None}
    for _ in range(reps):
        primary = rng.binomial(GUARD_N, [p0, p0 * (1 + lift)])
        at = _fixed(arms, GUARD_N, rng.binomial(GUARD_N, [g0, g0 * (1 - m)]))
        null = _fixed(arms, GUARD_N, rng.binomial(GUARD_N, [g0, g0]))
        ship = RecommendedAction.SHIP
        r = _fixed(arms, GUARD_N, primary, recommend=True, metrics=spec, guardrails={"g": at})
        out["alpha"] = r.guardrails[0].alpha
        out["margin"] += r.recommendation.action == ship
        r = _fixed(arms, GUARD_N, primary, recommend=True, metrics=spec, guardrails={"g": null})
        out["null"] += r.recommendation.action == ship
        out["none"] += _fixed(arms, GUARD_N, primary, recommend=True).recommendation.action == ship
    return out


def _cumulative(rng, rates, n, looks):
    """Cumulative looks of independent arms: rates has one rate per arm."""
    arms = ARMS[: len(rates)]
    per = n // looks
    counts = np.cumsum(rng.binomial(per, np.tile(rates, (looks, 1))), axis=0)
    return [SequentialDataPoint(date=dt.date(2026, 1, 1) + dt.timedelta(days=i),
                                variant_name=arm, visitors=per * (i + 1),
                                conversions=int(counts[i, a]))
            for i in range(looks) for a, arm in enumerate(arms)], counts[-1], per * looks


def _rope_once(method, rng, rates):
    k = len(rates) - 1
    arms = list(ARMS[: k + 1])
    if method in ("fixed", "bayesian"):
        x = rng.binomial(ROPE_N, rates)
        kw = {"options": {"n_samples": 20_000, "seed": int(rng.integers(2**31))}} \
            if method == "bayesian" else {}
        r = analyze(arms, [ROPE_N] * (k + 1), x.tolist(), method=method,
                    rope={"low": -ROPE_R, "high": ROPE_R}, **kw)
    else:
        looks, last, n = _cumulative(rng, rates, ROPE_N, ROPE_LOOKS)
        if method == "sequential":
            opts = SequentialOptions(tau=ROPE_TAU)
            rope = {"low": -ROPE_R_DIFF, "high": ROPE_R_DIFF, "scale": "difference"}
        else:
            opts = GroupSequentialOptions(max_visitors=n * (k + 1))
            rope = {"low": -ROPE_R, "high": ROPE_R}
        r = analyze(arms, [n] * (k + 1), last.tolist(), method=method, looks=looks,
                    options=opts, rope=rope)
    return r.rope


def _rope(design, start, reps):
    method, k = design
    rng = _rng("rope", design, start)
    truths = {"upper": 1 + ROPE_R, "lower": 1 - ROPE_R, "zero": 1.0}
    out = {t: {s.value: 0 for s in RopeStatus} for t in truths}
    out["alpha"] = None
    for _ in range(reps):
        for t, f in truths.items():
            rope = _rope_once(method, rng, [ROPE_BASE] + [ROPE_BASE * f] * k)
            out["alpha"] = rope.effects[0].alpha_side
            for status in rope.statuses:
                out[t][status.value] += 1
    return out


SIMULATE = {"family": (_family, FAMILY, FAMILY_REPS), "ebh": (_ebh, EBH, EBH_REPS),
            "guard": (_guard, GUARD, GUARD_REPS), "rec": (_rec, REC, REC_REPS),
            "rope": (_rope, ROPE, ROPE_REPS)}


def _add(total, part):
    if total is None:
        return part
    for key, value in part.items():
        if isinstance(value, dict):
            _add(total[key], value)
        elif key == "alpha":
            total[key] = value
        else:
            total[key] += value
    return total


def _chunks(reps):
    return [(s, min(CHUNK, reps - s)) for s in range(0, reps, CHUNK)]


_RESULTS = {}


def _get(kind, design):
    if (kind, design) not in _RESULTS:
        fn, _, reps = SIMULATE[kind]
        total = None
        for s, r in _chunks(reps):
            total = _add(total, fn(design, s, r))
        _RESULTS[(kind, design)] = total
    return _RESULTS[(kind, design)]


def _run(job):
    kind, design, start, reps = job
    return SIMULATE[kind][0](design, start, reps)


@pytest.fixture(scope="module", autouse=True)
def _precomputed(request):
    """When most of the module runs, compute every design in WORKERS processes first."""
    selected = sum(1 for item in request.session.items if item.module is request.module)
    if WORKERS > 1 and selected > 8:
        jobs = [(kind, d, s, r) for kind, (_, designs, reps) in SIMULATE.items()
                for d in designs if (kind, d) not in _RESULTS for s, r in _chunks(reps)]
        jobs.sort(key=lambda j: j[0] not in ("ebh", "rope"))  # the slowest first: no long tail
        with ProcessPoolExecutor(WORKERS) as pool:
            parts = list(pool.map(_run, jobs))
        for (kind, d, _, _), part in zip(jobs, parts):
            _RESULTS[(kind, d)] = _add(_RESULTS.get((kind, d)), part)
    yield


def _cell(report, claim, kind, nominal, estimate, reps, **grid):
    cid = cell_id(ENGINE, claim, **grid)
    row = evaluate(ENGINE, claim, kind, nominal, estimate, reps, seed_for(cid), cid)
    report.append(row)
    return row


# --------------------------------------------------------------------- #
#  Cells
# --------------------------------------------------------------------- #

@pytest.mark.parametrize("design", FAMILY, ids=str)
def test_corrections_across_metrics(calibration_report, design):
    rho, _, scenario = design
    out, reps = _get("family", design), FAMILY_REPS
    rows = []
    for c in CORRECTIONS:
        fwer, fdr = out[c]["fwer"] / reps, out[c]["fdp"] / reps
        gate_fdr = c == "benjamini_yekutieli" or (c == "benjamini_hochberg" and rho >= 0)
        if c == "holm":
            rows.append(_cell(calibration_report, "fwer_holm", AT_MOST, ALPHA, fwer, reps,
                              design=design))
        elif c == "none":
            _cell(calibration_report, "fwer_uncorrected", REFERENCE, ALPHA, fwer, reps,
                  design=design)
        else:
            rows.append(_cell(calibration_report, f"fdr_{c}", AT_MOST if gate_fdr else REFERENCE,
                              ALPHA, fdr, reps, design=design))
        if scenario == "mixed":
            _cell(calibration_report, f"power_{c}", REFERENCE, ALPHA, out[c]["power"] / reps,
                  reps, design=design)
    failed = [r.message() for r in rows if r.passed is False]
    assert not failed, "\n".join(failed)


@pytest.mark.parametrize("design", EBH, ids=str)
def test_e_bh_over_msprt(calibration_report, design):
    out = _get("ebh", design)
    rows = [_cell(calibration_report, f"fwer_e_bh_{when}", AT_MOST, ALPHA, out[when] / EBH_REPS,
                  EBH_REPS, design=design) for when in ("last", "any")]
    failed = [r.message() for r in rows if r.passed is False]
    assert not failed, "\n".join(failed)


@pytest.mark.parametrize("design", GUARD, ids=str)
def test_guardrail_at_its_margin(calibration_report, design):
    out, reps = _get("guard", design), GUARD_REPS
    level = out["alpha"]
    rows = [
        _cell(calibration_report, "non_inferior_at_margin", AT_MOST, level,
              out["ni_margin"] / reps, reps, design=design),
        _cell(calibration_report, "both_non_inferior_at_margin", AT_MOST, level,
              out["ni_both"] / reps, reps, design=design),
        _cell(calibration_report, "regressed_without_change", AT_MOST, level,
              out["reg_null"] / reps, reps, design=design),
    ]
    _cell(calibration_report, "non_inferior_without_change", REFERENCE, level,
          out["ni_null"] / reps, reps, design=design)
    failed = [r.message() for r in rows if r.passed is False]
    assert not failed, "\n".join(failed)


@pytest.mark.parametrize("design", REC, ids=str)
def test_ship_with_a_guardrail_at_its_margin(calibration_report, design):
    out, reps = _get("rec", design), REC_REPS
    row = _cell(calibration_report, "ship_guardrail_at_margin", AT_MOST, out["alpha"],
                out["margin"] / reps, reps, design=design)
    _cell(calibration_report, "ship_guardrail_unchanged", REFERENCE, out["alpha"],
          out["null"] / reps, reps, design=design)
    _cell(calibration_report, "ship_without_guardrail", REFERENCE, out["alpha"],
          out["none"] / reps, reps, design=design)
    assert row.passed is not False, row.message()


@pytest.mark.parametrize("design", ROPE, ids=str)
def test_rope_at_its_edges(calibration_report, design):
    out = _get("rope", design)
    n = ROPE_REPS * design[1]  # one status per challenger
    level = out["alpha"]
    rows = [
        _cell(calibration_report, "above_rope_at_upper_edge", AT_MOST, level,
              out["upper"]["above_rope"] / n, n, design=design),
        _cell(calibration_report, "inside_at_upper_edge", AT_MOST, level,
              out["upper"]["inside"] / n, n, design=design),
        _cell(calibration_report, "below_rope_at_lower_edge", AT_MOST, level,
              out["lower"]["below_rope"] / n, n, design=design),
        _cell(calibration_report, "inside_at_lower_edge", AT_MOST, level,
              out["lower"]["inside"] / n, n, design=design),
    ]
    _cell(calibration_report, "inside_without_change", REFERENCE, level,
          out["zero"]["inside"] / n, n, design=design)
    failed = [r.message() for r in rows if r.passed is False]
    assert not failed, "\n".join(failed)
