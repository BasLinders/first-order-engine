"""
Calibration cells of the Bayesian model for means (`BayesianEngine.run_mean_analysis_from_sums`),
roadmap B2 (docs/dev/derivations/sequential-means.md, sections 6 and 7.5).

World: revenue per visitor, 5% of visitors buy, spend per buyer lognormal (mean 1, shape sigma)
or Lomax (generalized Pareto from 0, mean 1, shape xi), as in `test_continuous_metrics`; 2,000 and
20,000 control visitors, the challenger with as many or a quarter of them; one challenger. Each
experiment's sums go through the engine with the default lift prior N(0, 1) and 20,000 draws:
once with the route the engine chooses, and once on each route forced.

Claims (docs/dev/design/calibration-gate.md, section 4):

- under equal means, P(beat control) >= 0.95 ("winner" side) and <= 0.05 (the same tail on the
  loser side) each at most 5%: with the route the engine chooses, and on each route on the
  data it is chosen for (the hurdle model on lognormal cells, the model on the values on Lomax
  cells);
- reliability: with true log lifts N(0, s) on the spend per buyer and the lift prior N(0, s) the
  world is drawn from, among the experiments whose P(beat control) falls in a bin the challenger
  truly beats the control in a share within 4 standard errors of the bin's mean P (as C1.7,
  `test_bayesian_reliability`). The arms get the reference prior, not the world's, so this holds
  where the data outweigh the arm priors, which the volumes here do.

Reference rows, recorded but not gated: the share of experiments on the route "lognormal", the
hurdle model on Lomax cells (not taken there, section 6.2), and the reliability under the default
lift prior N(0, 1) in worlds of small lifts (C1.7's gap).

The model on the values carries Welch's skew on one side with unequal arms or unequal tails
(section 7.5): on lognormal cells, where the engine takes the hurdle model, its rates are
reference rows (up to 19.7%); on Lomax cells, where it is the route taken, the cells with a
quarter of the visitors in the challenger exceed 5% (7.0-9.7%), the one in HEAVY_TAILS strictly. NEAR_TOLERANCE cells lie within 5 Monte Carlo
standard errors of the tolerance and can land on either side with other draws.
"""

import itertools

import numpy as np
import pandas as pd
import pytest

from _cells import AT_MOST, EXACTLY, REFERENCE, cell_id, evaluate, seed_for
from _sequential_means import STRICT, Designs
from foe.bayesian import BayesianEngine, LiftPrior
from foe.bayesian.means import SUM_COLUMNS
from foe.core.models import AnalysisUnit, MeanRoute

pytestmark = pytest.mark.calibration

ENGINE = "bayesian_means"
REPS = 4_000
N_SAMPLES = 20_000
BUY = 0.05
WINNER = 0.95
LOSER = 0.05
NOMINAL = 0.05

# (family, control shape, challenger shape)
TAILS = (
    ("lognormal", 1.0, 1.0),
    ("lognormal", 1.5, 1.5),
    ("lognormal", 0.75, 1.5),
    ("lomax", 0.3, 0.3),
)
CONTROL_N = (2_000, 20_000)
RATIOS = (1.0, 0.25)  # challenger visitors per control visitor
ROUTES = ("auto", "normal", "lognormal")
SIDES = ("winner", "loser")
NULL_GRID = list(itertools.product(TAILS, CONTROL_N, RATIOS))
NULL_CELLS = [(*t, n, r) for t, n, r in NULL_GRID]
FP_GRID = [(route, side, *c)
            for route, side, c in itertools.product(ROUTES, SIDES, NULL_CELLS)]

REL_REPS = 4_000
MIN_BIN = 30
EDGES = (0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 1.0)
# (true spread s of the log lift, visitors per arm, lift prior): gate with the world's prior,
# reference rows with the default.
GATE = [(0.05, 5_000, "world"), (0.05, 50_000, "world"), (0.15, 5_000, "world"),
        (0.15, 50_000, "world")]
WORLDS = [(0.02, 5_000, "default"), (0.02, 50_000, "default"), (0.05, 5_000, "default"),
          (0.05, 50_000, "default")]

# Expected failures from the committed run, keyed by (claim, route, side, *cell); the estimate
# follows each key. HEAVY_TAILS: more than 5 MC standard errors over the tolerance, the model on
# the values on Lomax spend with a quarter of the visitors in the challenger (Welch's skew on a
# tail that is not lognormal; section 7.5). NEAR_TOLERANCE: more than 1 MC SE above nominal and
# within 5 MC SE of the tolerance, which can land on either side with other draws.
HEAVY_TAILS = {
    ("false_positive_rate", "normal", "loser", "lomax", 0.3, 0.3, 2000, 0.25),  # 0.0973
}
NEAR_TOLERANCE = {
    ("false_positive_rate", "auto", "loser", "lomax", 0.3, 0.3, 2000, 0.25),  # 0.0710
    ("false_positive_rate", "auto", "loser", "lomax", 0.3, 0.3, 20000, 0.25),  # 0.0700
    ("false_positive_rate", "normal", "loser", "lomax", 0.3, 0.3, 20000, 0.25),  # 0.0703
    ("false_positive_rate", "auto", "loser", "lognormal", 0.75, 1.5, 20000, 0.25),  # 0.0575
    ("false_positive_rate", "lognormal", "winner",
     "lognormal", 0.75, 1.5, 20000, 1.0),  # 0.0537
}

DESIGNS = Designs()


def _spend(rng, size, family, shape):
    """Spend per buyer with mean 1: lognormal with log-sd ``shape``, or Lomax with shape xi."""
    if family == "lognormal":
        return rng.lognormal(-0.5 * shape * shape, shape, size)
    return (1 - shape) / shape * ((1 - rng.random(size)) ** (-shape) - 1)


def arm_sums(rng, reps, visitors, family, shape, scale=1.0):
    """(reps, 9) sums per experiment in the order of SUM_COLUMNS; scale multiplies the spend
    (an array of one factor per experiment, or a number)."""
    k = rng.binomial(visitors, BUY, reps)
    seg = np.repeat(np.arange(reps), k)
    x = _spend(rng, int(k.sum()), family, shape) * np.broadcast_to(scale, (reps,))[seg]
    x = np.maximum(x, np.finfo(float).tiny)  # Lomax can round to 0
    logs = np.log(x)
    out = np.empty((reps, len(SUM_COLUMNS)))
    out[:, 0], out[:, 1], out[:, 2] = visitors, k, 0
    out[:, 3] = np.bincount(seg, x, reps)
    out[:, 4] = np.bincount(seg, x * x, reps)
    for j in range(1, 5):
        out[:, 4 + j] = np.bincount(seg, logs ** j, reps)
    return out


def _frame(control, challenger):
    return pd.DataFrame(
        [control, challenger], columns=SUM_COLUMNS
    ).assign(variant_name=["Control", "B"])


def _pbc(engine, frame, route, lift_prior=None):
    (r,) = engine.run_mean_analysis_from_sums(
        frame, "Control", unit=AnalysisUnit.PER_VISITOR, route=route,
        lift_prior=lift_prior, n_samples=N_SAMPLES,
    )
    return r.prob_beat_control, r.route


@DESIGNS
def _null(family, shape0, shape1, n0, ratio):
    """Per route (auto, normal, lognormal): shares of P >= 0.95 and P <= 0.05, and the share of
    experiments on the route "lognormal" when the engine chooses."""
    cid = cell_id(ENGINE, "draws", family=family, shape0=shape0, shape1=shape1, n0=n0,
                  ratio=ratio)
    seed = seed_for(cid)
    rng = np.random.default_rng(seed)
    engine = BayesianEngine(seed=int(rng.integers(2**32)))
    ctrl = arm_sums(rng, REPS, n0, family, shape0)
    var = arm_sums(rng, REPS, int(n0 * ratio), family, shape1)
    p = np.full((3, REPS), np.nan)
    hurdle = 0
    for i in range(REPS):
        frame = _frame(ctrl[i], var[i])
        p[0, i], route = _pbc(engine, frame, None)
        hurdle += route == MeanRoute.LOGNORMAL
        p[1, i], _ = _pbc(engine, frame, MeanRoute.NORMAL)
        if min(ctrl[i, 1], var[i, 1]) >= 2:
            p[2, i], _ = _pbc(engine, frame, MeanRoute.LOGNORMAL)
    ok = ~np.isnan(p)
    winner = np.where(ok, p >= WINNER, False).sum(1) / ok.sum(1)
    loser = np.where(ok, p <= LOSER, False).sum(1) / ok.sum(1)
    return winner, loser, hurdle / REPS, ok.sum(1), seed


@DESIGNS
def _reliability(s, n, prior):
    """P(beat control) and whether the challenger truly beats the control, with true log lifts
    N(0, s) on the spend per buyer (lognormal 1, equal arms)."""
    cid = cell_id(ENGINE, "reliability", s=s, n=n, prior=prior)
    seed = seed_for(cid)
    rng = np.random.default_rng(seed)
    engine = BayesianEngine(seed=int(rng.integers(2**32)))
    lift = rng.normal(0.0, s, REL_REPS)
    ctrl = arm_sums(rng, REL_REPS, n, "lognormal", 1.0)
    var = arm_sums(rng, REL_REPS, n, "lognormal", 1.0, np.exp(lift))
    lift_prior = LiftPrior(0.0, s) if prior == "world" else None
    q = np.array([_pbc(engine, _frame(ctrl[i], var[i]), None, lift_prior)[0]
                  for i in range(REL_REPS)])
    return q, (lift > 0).astype(float), seed


def _marks(key):
    if key in HEAVY_TAILS:
        return pytest.mark.xfail(
            reason="the model on the values carries Welch's skew on Lomax spend (B2 §7.5)", strict=STRICT
        )
    if key in NEAR_TOLERANCE:
        return pytest.mark.xfail(reason="near the tolerance (B2 §7.5)", strict=False)
    return ()


@pytest.fixture(scope="module", autouse=True)
def _precomputed(request):
    selected = sum(1 for item in request.session.items if item.module is request.module)
    jobs = [("_null", c) for c in NULL_CELLS] + [("_reliability", c)
             for c in GATE + WORLDS]
    DESIGNS.precompute(jobs, selected, __name__)
    yield


def _gated(route, family):
    """Whether a route's rates are claims on this family: the route chosen, and each forced
    route on the data it is chosen for."""
    return route == "auto" or (route == "lognormal") == (family == "lognormal")


@pytest.mark.parametrize(
    "route,side,family,shape0,shape1,n0,ratio",
    [pytest.param(*c, marks=_marks(("false_positive_rate", *c))) for c in FP_GRID],
)
def test_false_positives(calibration_report, route, side, family, shape0, shape1, n0, ratio):
    winner, loser, hurdle, reps, seed = _null(family, shape0, shape1, n0, ratio)
    j = ROUTES.index(route)
    grid = dict(family=family, shape0=shape0, shape1=shape1, n0=n0, ratio=ratio)
    if route == "auto" and side == "winner":
        calibration_report.append(evaluate(
            ENGINE, "lognormal_route_share", REFERENCE, 1.0, hurdle, REPS, seed,
            cell_id(ENGINE, "lognormal_route_share", **grid),
        ))
    rate = (winner if side == "winner" else loser)[j]
    kind = AT_MOST if _gated(route, family) else REFERENCE
    cid = cell_id(ENGINE, "false_positive_rate", route=route, side=side, **grid)
    row = evaluate(ENGINE, "false_positive_rate", kind,
                   NOMINAL, rate, int(reps[j]), seed, cid)
    calibration_report.append(row)
    assert row.passed is not False, row.message()


def _bins(q, truth):
    """(label, reports, mean reported, true share, standard error) for every bin."""
    rows = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        k = (q >= lo) & ((q < hi) if hi < 1.0 else (q <= hi))
        m = int(k.sum())
        if m:
            qk = q[k]
            se = float(np.sqrt(np.sum(qk * (1.0 - qk))) / m)
            rows.append((f"{lo:.2f}-{hi:.2f}", m, float(qk.mean()),
                        float(truth[k].mean()), se))
    return rows


def _record_bins(report, kind, s, n, prior):
    q, truth, seed = _reliability(s, n, prior)
    failures = []
    for label, m, mean_q, share, se in _bins(q, truth):
        gated = kind == EXACTLY and m >= MIN_BIN
        cid = cell_id(ENGINE, "prob_beat_control_reliability",
                      bin=label, s=s, n=n, prior=prior)
        row = evaluate(ENGINE, "prob_beat_control_reliability", EXACTLY if gated else REFERENCE,
                       mean_q, share, m, seed, cid, se=max(se, 1e-12))
        report.append(row)
        if gated and not row.passed:
            failures.append(row.message())
    right = truth[q >= WINNER]
    if right.size:
        cid = cell_id(ENGINE, "winner_reports_right", s=s, n=n, prior=prior)
        report.append(evaluate(ENGINE, "winner_reports_right", REFERENCE, WINNER,
                               float(right.mean()), int(right.size), seed, cid))
    assert not failures, "\n".join(failures)


@pytest.mark.parametrize("s,n,prior", GATE)
def test_reliability_under_the_world_prior(calibration_report, s, n, prior):
    _record_bins(calibration_report, EXACTLY, s, n, prior)


@pytest.mark.parametrize("s,n,prior", WORLDS)
def test_reliability_reference_rows(calibration_report, s, n, prior):
    _record_bins(calibration_report, REFERENCE, s, n, prior)


def test_sums_match_the_values():
    """arm_sums gives the sums run_mean_analysis computes from the same values: the engine
    reports the same route and, with the same seed, nearly the same P(beat control)."""
    rng = np.random.default_rng(1225)
    n = 4_000
    rows = []
    for label, shape in (("Control", 1.0), ("B", 1.0)):
        buy = rng.random(n) < BUY
        y = np.where(buy, _spend(rng, n, "lognormal", shape), 0.0)
        rows.append(pd.DataFrame({"variant_name": label, "y": y}))
    df = pd.concat(rows, ignore_index=True)
    sums = []
    for label in ("Control", "B"):
        y = df.loc[df.variant_name == label, "y"].to_numpy()
        pos = y[y > 0]
        sums.append([y.size, pos.size, 0, y.sum(), (y * y).sum()]
                    + [(np.log(pos) ** j).sum() for j in range(1, 5)])
    (a,) = BayesianEngine().run_mean_analysis(df, "y", "Control", group_col="variant_name",
                                              n_samples=N_SAMPLES, seed=7)
    (b,) = BayesianEngine().run_mean_analysis_from_sums(_frame(*sums), "Control",
                                                        n_samples=N_SAMPLES, seed=7)
    assert a.route == b.route == MeanRoute.LOGNORMAL
    assert abs(a.prob_beat_control - b.prob_beat_control) < 0.03
