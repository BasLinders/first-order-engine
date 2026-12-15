"""
Calibration cells of the Bayesian decision rules (`BayesianEngine`), roadmap C1.3.

The conclusion calls a challenger a "Strong Winner" when `prob_beat_control` is at least 0.95.
Under the null (equal rates in every arm) every such call is a false positive. The cells compute
its rate exactly and hold it to the band of a 20,000-replicate cell:

- `prob_beat_control` for given counts is an integral, int f1(p) F0(p) dp for the arms' Beta
  posteriors, and with a lift prior (a normal density on t = log(p1 / p0), the engine's
  importance weight) a two-dimensional one over log p0 and t, split at t = 0. Both by
  Gauss-Legendre quadrature, accurate to 1e-9 against base R (notebook 15);
- P rises with the challenger's count, so for every control count a bisection finds the smallest
  challenger count with P >= 0.95, and the rate is a sum over the control count's binomial
  distribution. With three challengers of equal size the challengers are independent given the
  control count, so the family-wise rate is exact as well. A challenger's own rate among three
  equals the one-challenger rate, which the one-challenger cell already holds.

Claims and reference rows (docs/dev/design/calibration-gate.md, section 10):

- "Strong Winner" at most 5%: flat prior Beta(1, 1) and lift priors centred at 0 (narrow, medium,
  wide), one challenger; informed priors built from history (`get_informed_beta_prior`), shared
  by the arms, whose rate may have drifted from the true one;
- `mc_margin`: its interval around `prob_beat_control` covers the exact value in exactly 95% of
  seeds (Monte Carlo over seeds of the engine);
- reference rows: "Clear Loser" (P <= 0.10), the family-wise "Strong Winner" rate with three
  challengers, lift priors centred away from 0, and the monetary conclusion's rules from engine
  draws.

Cells in C1_15 fail: every arm gets the same Beta prior, and an arm with fewer visitors is pulled
further towards its mean, which favours the smaller arm when the mean is far from the true rate;
and `mc_margin`'s Kish effective sample size understates the Monte Carlo error when the lift
prior's weights depend on the event (roadmap C1.15). Exact cells are strict. Margin cells in
NEAR_TOLERANCE sit within 5 MC standard errors of the tolerance and are not strict.

`test_quadrature_matches_the_engine` checks the quadrature against `run_probability_analysis`.

Design: docs/dev/design/calibration-gate.md, section 10.
"""

import functools
import inspect
import itertools
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest
from scipy import special
from scipy.stats import binom

from _cells import (
    AT_MOST, EXACTLY, REFERENCE, cell_id, evaluate, evaluate_exact, seed_for,
)
from foe.bayesian import BayesianEngine, get_lift_prior
from foe.bayesian.engine import BetaPrior, LiftPrior, mc_margin
from foe.core.models import BusinessCaseInput, ExperimentInput
from foe.core.priors import get_informed_beta_prior

pytestmark = pytest.mark.calibration

ENGINE = "bayesian"
WINNER = 0.95  # prob_beat_control at or above: "Strong Winner"
LOSER = 0.10  # at or below: "Clear Loser"
NOMINAL = 0.05
STRICT = "FOE_CALIBRATION_SEED" not in os.environ
WORKERS = int(os.environ.get("FOE_CALIBRATION_WORKERS", min(8, os.cpu_count() or 1)))

RATIOS = (0.25, 1.0, 4.0)  # challenger visitors per control visitor
FLAT_RATES = (0.01, 0.05, 0.20)
FLAT_N = (50, 200, 1_000, 5_000, 20_000)
LIFT_RATES = (0.01, 0.05)
LIFT_N = (200, 1_000, 5_000, 20_000)
# (name, expected lift %, width); the first three are claims, the rest reference rows
LIFT_PRIORS = (("0_narrow", 0.0, "narrow"), ("0_medium", 0.0, "medium"), ("0_wide", 0.0, "wide"),
               ("5_medium", 5.0, "medium"), ("10_medium", 10.0, "medium"),
               ("10_narrow", 10.0, "narrow"), ("20_narrow", 20.0, "narrow"))
CENTRED = {"0_narrow", "0_medium", "0_wide"}
HISTORY_RATE = 0.03
PSEUDO_N = (1_000, 10_000)  # weight x historical visitors
INFORMED_RATES = (0.027, 0.03, 0.033)
INFORMED_N = (5_000, 20_000, 50_000)
MARGIN_SEEDS = 2_000
MARGIN_CHUNK = 500
# (name, prior centre %, width or None for no lift prior, n0, x0, n1, x1)
MARGIN_CASES = (
    ("flat", None, None, 1_000, 50, 1_000, 62),
    ("narrow_0_near", 0.0, "narrow", 20_000, 1_000, 20_000, 1_080),
    ("narrow_10_against", 10.0, "narrow", 20_000, 1_000, 20_000, 900),
    ("narrow_20_against", 20.0, "narrow", 50_000, 2_500, 50_000, 2_400),
    ("narrow_0_large", 0.0, "narrow", 200_000, 10_000, 200_000, 10_350),
    ("narrow_10_large", 10.0, "narrow", 200_000, 10_000, 200_000, 9_800),
)
MONEY_RATES = (0.01, 0.05)
MONEY_SPLITS = ((1_000, 1_000), (5_000, 1_250), (5_000, 5_000), (1_250, 5_000))
MONEY_REPS = 2_000
MONEY_SIMULATIONS = 20_000

GL1 = np.polynomial.legendre.leggauss(64)
GL2 = np.polynomial.legendre.leggauss(64)
PRIOR_SD_RANGE = 12.0  # the lift prior's weight is below exp(-72) beyond 12 SD
SUPPORT_SD = 9.0

# Expected failures. Exact cells over the band are strict (they do not change with the seed).
# Margin cells: strict more than 5 MC standard errors past the tolerance; NEAR_TOLERANCE clearly
# off nominal and within 5 MC standard errors of the tolerance (section 3.2).
C1_15 = {
    ("flat", 0.01, 50, 0.25),
    ("flat", 0.01, 200, 0.25),
    ("flat", 0.01, 1_000, 0.25),
    ("flat", 0.01, 5_000, 0.25),
    ("flat", 0.05, 50, 0.25),
    ("flat", 0.05, 200, 0.25),
    ("flat", 0.05, 1_000, 0.25),
    ("flat", 0.2, 50, 0.25),
    ("informed", 1_000, 0.027, 50_000, 0.25),
    ("informed", 10_000, 0.027, 20_000, 0.25),
    ("informed", 10_000, 0.027, 50_000, 0.25),
    ("informed", 10_000, 0.033, 20_000, 4.0),
    ("informed", 10_000, 0.033, 50_000, 4.0),
    ("margin", "narrow_10_against"),
    ("margin", "narrow_20_against"),
}
NEAR_TOLERANCE = {
    ("margin", "narrow_0_near"),
    ("margin", "narrow_0_large"),
    ("margin", "narrow_10_large"),
}


def _marks(key):
    if key in C1_15:
        return pytest.mark.xfail(
            reason="shared Beta prior favours the smaller arm, or Kish margin (C1.15)",
            strict=STRICT or key[0] != "margin",
        )
    if key in NEAR_TOLERANCE:
        return pytest.mark.xfail(reason="near the tolerance (section 10)", strict=False)
    return ()


def _params(names, cells):
    return pytest.mark.parametrize(names, [pytest.param(*c, marks=_marks(c)) for c in cells])


# --------------------------------------------------------------------------------------------
# prob_beat_control by quadrature
# --------------------------------------------------------------------------------------------


def _nodes(lo, hi, rule):
    x, w = rule
    lo = np.asarray(lo, float)[..., None]
    half = (np.asarray(hi, float)[..., None] - lo) / 2
    return lo + half * (x + 1), half * w


def _log_beta_pdf(p, a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (a - 1) * np.log(p) + (b - 1) * np.log1p(-p) - special.betaln(a, b)
    return np.where((p > 0) & (p < 1), out, -np.inf)


def p_beat(a0, b0, a1, b1, lift=None):
    """P(p1 > p0) for Beta(a0, b0) and Beta(a1, b1) posteriors; with lift = (mean, sd) each
    pair is weighted by the normal density of log(p1 / p0), as the engine's lift prior."""
    a0, b0, a1, b1 = np.broadcast_arrays(*(np.asarray(v, float) for v in (a0, b0, a1, b1)))
    if lift is None:
        p, w = _nodes(special.betaincinv(a1, b1, 1e-13), special.betaincinv(a1, b1, 1 - 1e-13),
                      GL1)
        f1 = np.exp(_log_beta_pdf(p, a1[..., None], b1[..., None]))
        return np.sum(w * f1 * special.betainc(a0[..., None], b0[..., None], p), axis=-1)
    m, s = lift
    # Outer integral over u = log p0 (the posterior can be very skewed at small counts); inner
    # over t where both arm 1's posterior and the prior have mass, split at t = 0.
    u, wu = _nodes(np.log(special.betaincinv(a0, b0, 1e-12)),
                   np.log(special.betaincinv(a0, b0, 1 - 1e-12)), GL2)
    p0 = np.exp(u)
    t_lo = np.maximum(np.log(special.betaincinv(a1, b1, 1e-12))[..., None] - u,
                      m - PRIOR_SD_RANGE * s)
    t_hi = np.minimum(np.log(special.betaincinv(a1, b1, 1 - 1e-12))[..., None] - u,
                      m + PRIOR_SD_RANGE * s)
    t_hi = np.maximum(t_hi, t_lo)
    base = np.log(wu) + u + _log_beta_pdf(p0, a0[..., None], b0[..., None])

    def piece(lo, hi):
        t, wt = _nodes(lo, hi, GL2)
        p1 = p0[..., None] * np.exp(t)
        with np.errstate(divide="ignore"):
            return (base[..., None] + np.log(wt) + np.log(p1) - 0.5 * ((t - m) / s) ** 2
                    + _log_beta_pdf(p1, a1[..., None, None], b1[..., None, None]))

    neg = piece(t_lo, np.minimum(0.0, t_hi).clip(min=t_lo))
    pos = piece(np.maximum(0.0, t_lo).clip(max=t_hi), t_hi)
    top = np.maximum(neg.max(axis=(-2, -1)), pos.max(axis=(-2, -1)))[..., None, None]
    num = np.exp(pos - top).sum(axis=(-2, -1))
    return num / (num + np.exp(neg - top).sum(axis=(-2, -1)))


def _support(n, p):
    sd = np.sqrt(n * p * (1 - p))
    return (max(0, int(n * p - SUPPORT_SD * sd) - 2),
            min(n, int(n * p + SUPPORT_SD * sd) + 3))


def _crossing(n0, n1, p, prior, lift, x0, level, upper):
    """Per control count: the smallest challenger count with P >= level (upper), or the
    largest with P <= level (lower). The search runs over the challenger's support; a crossing
    outside it moves the rate by less than its tail mass."""
    lo_s, hi_s = _support(n1, p)
    lo = np.full(x0.shape, lo_s - 1, dtype=np.int64)  # predicate false here
    hi = np.full(x0.shape, hi_s + 1, dtype=np.int64)  # predicate true here
    while np.any(hi - lo > 1):
        act = hi - lo > 1
        mid = (lo + hi) // 2
        xs, x1 = x0[act], mid[act]
        prob = p_beat(prior[0] + xs, prior[1] + n0 - xs, prior[0] + x1, prior[1] + n1 - x1,
                      lift)
        cond = prob >= level if upper else prob > level
        hi[act] = np.where(cond, x1, hi[act])
        lo[act] = np.where(cond, lo[act], x1)
    return hi if upper else lo


# --------------------------------------------------------------------------------------------
# Designs (cached; the module fixture fills the cache from worker processes)
# --------------------------------------------------------------------------------------------

_RESULTS = {}


def _design(fn):
    signature = inspect.signature(fn)

    @functools.wraps(fn)
    def cached(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        key = (fn.__name__, tuple(bound.arguments.values()))
        if key not in _RESULTS:
            _RESULTS[key] = fn(*bound.args)
        return _RESULTS[key]

    cached.compute = fn
    return cached


def _n1(n0, ratio):
    return int(round(n0 * ratio))


def _lift_params(name):
    _, centre, width = next(p for p in LIFT_PRIORS if p[0] == name)
    prior = get_lift_prior(centre, width)
    return prior.mean_log_lift, prior.std_log_lift


@_design
def _exact(kind, shape, p, n0, ratio):
    """Exact null rates of one design. kind: 'flat' (shape unused), 'lift' (shape: prior name)
    or 'informed' (shape: pseudo-observations)."""
    n1 = _n1(n0, ratio)
    if kind == "informed":
        prior = get_informed_beta_prior(round(HISTORY_RATE * shape), shape, 1.0)
    else:
        prior = (1.0, 1.0)
    lift = _lift_params(shape) if kind == "lift" else None
    lo, hi = _support(n0, p)
    x0 = np.arange(lo, hi + 1)
    w = binom.pmf(x0, n0, p)
    win = binom.sf(_crossing(n0, n1, p, prior, lift, x0, WINNER, True) - 1, n1, p)
    out = {"win": float(np.sum(w * win)),
           "win_3": float(np.sum(w * (1 - (1 - win) ** 3)))}
    if kind == "flat":
        loser = binom.cdf(_crossing(n0, n1, p, prior, lift, x0, LOSER, False), n1, p)
        out["loser"] = float(np.sum(w * loser))
    return out


def _margin_case(name):
    case = next(c for c in MARGIN_CASES if c[0] == name)
    _, centre, width, n0, x0, n1, x1 = case
    lift = None if width is None else get_lift_prior(centre, width)
    return lift, n0, x0, n1, x1


@_design
def _margin_hits(name, chunk):
    """Seeds of the engine in one chunk whose mc_margin covers the exact prob_beat_control."""
    lift, n0, x0, n1, x1 = _margin_case(name)
    exact = float(p_beat(1 + x0, 1 + n0 - x0, 1 + x1, 1 + n1 - x1,
                         None if lift is None else (lift.mean_log_lift, lift.std_log_lift)))
    data = ExperimentInput(visitors=[n0, n1], conversions=[x0, x1])
    base = seed_for(cell_id(ENGINE, "mc_margin_coverage", case=name))
    hits = 0
    for i in range(chunk * MARGIN_CHUNK, (chunk + 1) * MARGIN_CHUNK):
        r = BayesianEngine().run_probability_analysis(data, lift_prior=lift, seed=base + i)[0]
        hits += abs(r.prob_beat_control - exact) <= mc_margin(r.prob_beat_control,
                                                               r.effective_sample_size)
    return hits


@_design
def _money(p, n0, n1):
    """Shares of the monetary conclusion's rules over null replicates of the engine."""
    seed = seed_for(cell_id(ENGINE, "monetary", rate=p, control_n=n0, challenger_n=n1))
    rng = np.random.default_rng(seed)
    engine = BayesianEngine(seed=seed)
    biz = BusinessCaseInput(aovs={"A": 50.0, "B": 50.0}, runtime_days=14, projection_period=90)
    counts = {"Strong": 0, "Asymmetric": 0, "Clear": 0, "Inconclusive": 0}
    for _ in range(MONEY_REPS):
        x = [int(rng.binomial(n0, p)), int(rng.binomial(n1, p))]
        row = engine.run_monetary_projection([n0, n1], x, biz, variant_labels=["A", "B"],
                                             n_simulations=MONEY_SIMULATIONS)[0]
        counts[row["conclusion"].split(":")[0].split()[0]] += 1
    return {k: v / MONEY_REPS for k, v in counts.items()}, seed


def _jobs():
    jobs = [("_exact", ("flat", None, p, n0, r))
            for p, n0, r in itertools.product(FLAT_RATES, FLAT_N, RATIOS)]
    jobs += [("_exact", ("lift", name, p, n0, r))
             for (name, _, _), p, n0, r in itertools.product(LIFT_PRIORS, LIFT_RATES, LIFT_N,
                                                              RATIOS)]
    jobs += [("_exact", ("informed", k, p, n0, r))
             for k, p, n0, r in itertools.product(PSEUDO_N, INFORMED_RATES, INFORMED_N, RATIOS)]
    jobs += [("_margin_hits", (c[0], i)) for c in MARGIN_CASES
             for i in range(MARGIN_SEEDS // MARGIN_CHUNK)]
    jobs += [("_money", (p, n0, n1)) for p in MONEY_RATES for n0, n1 in MONEY_SPLITS]

    def size(job):  # largest first
        name, a = job
        if name == "_exact":
            return a[3] * (1 + a[4]) * (4 if a[0] == "lift" else 1)
        return 1e6

    return sorted(jobs, key=size, reverse=True)


def _compute(name, args):
    return globals()[name].compute(*args)


@pytest.fixture(scope="module", autouse=True)
def _precomputed(request):
    """When most of the module runs, compute every design in WORKERS processes first. The lone
    cells of a narrow selection (-k) compute their designs as they come."""
    selected = sum(1 for item in request.session.items if item.module is request.module)
    jobs = [j for j in _jobs() if (j[0], j[1]) not in _RESULTS]
    if WORKERS > 1 and selected > len(jobs) // 4:
        with ProcessPoolExecutor(WORKERS) as pool:
            for job, result in zip(jobs, pool.map(_compute, *zip(*jobs))):
                _RESULTS[job] = result
    yield


# --------------------------------------------------------------------------------------------
# Cells
# --------------------------------------------------------------------------------------------


def _record_exact(report, claim, kind, nominal, value, **grid):
    cid = cell_id(ENGINE, claim, **grid)
    row = evaluate_exact(ENGINE, claim, kind, nominal, value, cid)
    report.append(row)
    if kind != REFERENCE:
        assert row.passed, row.message()


FLAT_CELLS = [("flat", p, n0, r) for p, n0, r in itertools.product(FLAT_RATES, FLAT_N, RATIOS)]
LIFT_CELLS = [("lift", name, p, n0, r) for (name, _, _), p, n0, r in
              itertools.product(LIFT_PRIORS, LIFT_RATES, LIFT_N, RATIOS)]
INFORMED_CELLS = [("informed", k, p, n0, r) for k, p, n0, r in
                  itertools.product(PSEUDO_N, INFORMED_RATES, INFORMED_N, RATIOS)]
MARGIN_CELLS = [("margin", c[0]) for c in MARGIN_CASES]


@_params("cell,p,n0,ratio", FLAT_CELLS)
def test_strong_winner_flat_prior(calibration_report, cell, p, n0, ratio):
    rates = _exact("flat", None, p, n0, ratio)
    _record_exact(calibration_report, "strong_winner_rate", AT_MOST, NOMINAL, rates["win"],
                  prior="flat", rate=p, control_n=n0, ratio=ratio, challengers=1)


@pytest.mark.parametrize("p,n0,ratio", [c[1:] for c in FLAT_CELLS])
def test_flat_prior_reference_rows(calibration_report, p, n0, ratio):
    """'Clear Loser' with one challenger and the family-wise 'Strong Winner' rate with three."""
    rates = _exact("flat", None, p, n0, ratio)
    _record_exact(calibration_report, "clear_loser_rate", REFERENCE, LOSER, rates["loser"],
                  prior="flat", rate=p, control_n=n0, ratio=ratio, challengers=1)
    _record_exact(calibration_report, "strong_winner_familywise", REFERENCE, NOMINAL,
                  rates["win_3"], prior="flat", rate=p, control_n=n0, ratio=ratio,
                  challengers=3)


@_params("cell,prior,p,n0,ratio", LIFT_CELLS)
def test_strong_winner_lift_prior(calibration_report, cell, prior, p, n0, ratio):
    rates = _exact("lift", prior, p, n0, ratio)
    kind = AT_MOST if prior in CENTRED else REFERENCE
    _record_exact(calibration_report, "strong_winner_rate", kind, NOMINAL, rates["win"],
                  prior=f"lift_{prior}", rate=p, control_n=n0, ratio=ratio, challengers=1)


@_params("cell,pseudo_n,p,n0,ratio", INFORMED_CELLS)
def test_strong_winner_informed_prior(calibration_report, cell, pseudo_n, p, n0, ratio):
    """History rate 3% with pseudo_n pseudo-observations, shared by both arms; true rate p."""
    rates = _exact("informed", pseudo_n, p, n0, ratio)
    _record_exact(calibration_report, "strong_winner_rate", AT_MOST, NOMINAL, rates["win"],
                  prior=f"informed_{pseudo_n}", history_rate=HISTORY_RATE, rate=p, control_n=n0,
                  ratio=ratio, challengers=1)


@_params("cell,case", MARGIN_CELLS)
def test_mc_margin_coverage(calibration_report, cell, case):
    hits = sum(_margin_hits(case, i) for i in range(MARGIN_SEEDS // MARGIN_CHUNK))
    cid = cell_id(ENGINE, "mc_margin_coverage", case=case)
    row = evaluate(ENGINE, "mc_margin_coverage", EXACTLY, 0.95, hits / MARGIN_SEEDS,
                   MARGIN_SEEDS, seed_for(cid), cid)
    calibration_report.append(row)
    assert row.passed, row.message()


@pytest.mark.parametrize("p,n0,n1", [(p, n0, n1) for p in MONEY_RATES
                                     for n0, n1 in MONEY_SPLITS])
def test_monetary_rules(calibration_report, p, n0, n1):
    """Reference rows: how often each monetary conclusion appears under the null."""
    shares, seed = _money(p, n0, n1)
    for rule, claim in (("Strong", "monetary_strong_winner"),
                        ("Asymmetric", "monetary_asymmetric_bet"),
                        ("Clear", "monetary_clear_loser")):
        cid = cell_id(ENGINE, claim, rate=p, control_n=n0, challenger_n=n1)
        calibration_report.append(evaluate(ENGINE, claim, REFERENCE, NOMINAL, shares[rule],
                                           MONEY_REPS, seed, cid))


@pytest.mark.parametrize("prior", [None, "informed", "0_wide", "10_medium", "0_narrow"])
def test_quadrature_matches_the_engine(prior):
    """p_beat against run_probability_analysis at 1,000,000 draws, on count pairs across the
    grid's sizes and splits."""
    pairs = ((200, 2, 50, 1), (1_000, 10, 250, 6), (5_000, 250, 1_250, 70),
             (20_000, 4_000, 5_000, 1_050), (50, 0, 200, 0), (20_000, 600, 80_000, 2_500))
    for n0, x0, n1, x1 in pairs:
        beta, lift, quad_lift = (1.0, 1.0), None, None
        if prior == "informed":
            beta = get_informed_beta_prior(300, 10_000, 1.0)
        elif prior is not None:
            lift = LiftPrior(*_lift_params(prior))
            quad_lift = (lift.mean_log_lift, lift.std_log_lift)
        exact = float(p_beat(beta[0] + x0, beta[1] + n0 - x0, beta[0] + x1, beta[1] + n1 - x1,
                             quad_lift))
        r = BayesianEngine().run_probability_analysis(
            ExperimentInput(visitors=[n0, n1], conversions=[x0, x1]),
            beta_prior=BetaPrior(*beta), lift_prior=lift, n_samples=1_000_000, seed=7,
        )[0]
        # Kish's size can understate the Monte Carlo error under a lift prior (C1.15), so the
        # band is 10 of its standard errors rather than 4.
        tol = 10 * np.sqrt(max(exact * (1 - exact), 1e-6) / r.effective_sample_size)
        assert abs(r.prob_beat_control - exact) <= tol, (prior, n0, x0, n1, x1, exact, r)


def test_crossing_matches_a_full_scan():
    """The bisection finds the same challenger counts as evaluating every count."""
    n0, n1, p = 1_000, 250, 0.05
    lo, hi = _support(n0, p)
    x0 = np.arange(lo, hi + 1)
    for lift in (None, _lift_params("10_medium")):
        found = _crossing(n0, n1, p, (1.0, 1.0), lift, x0, WINNER, True)
        lo1, hi1 = _support(n1, p)
        x1 = np.arange(lo1, hi1 + 1)
        grid = p_beat(1 + x0[:, None], 1 + n0 - x0[:, None], 1 + x1[None, :],
                      1 + n1 - x1[None, :], lift)
        first = np.where(grid.max(axis=1) >= WINNER, x1[np.argmax(grid >= WINNER, axis=1)],
                         hi1 + 1)
        assert np.array_equal(found, first)
