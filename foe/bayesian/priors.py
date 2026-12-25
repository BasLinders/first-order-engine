"""
Priors of the Bayesian engine and the Monte Carlo error of its weighted draws.

Every arm gets a Beta prior on its conversion rate, and every challenger a
normal prior on its log lift log(p_i / p_0). Without a lift prior from the
caller the engine uses DEFAULT_LIFT_PRIOR, N(0, 1): independent priors on the
arms alone favour the smaller arm under the null (roadmap C1.15). History
enters through History, whose pseudo-observations are split between the arms
in proportion to their visitors. Derivation: docs/dev/derivations/bayesian-priors.md.

estimate_lift_prior fits a MixtureLiftPrior, a zero-centred scale mixture of
normals on the log lift, to the user's past experiments (roadmap C1.16;
docs/dev/derivations/lift-prior-history.md).
"""

import warnings
from dataclasses import dataclass
from typing import Any, Dict, Literal, Optional, Sequence, Tuple, Union

import numpy as np
from foe.core.models import BetaPriorSettings, HistorySettings, LiftPriorSettings
from foe.stats.distributions import norm


# BetaPrior, LiftPrior and History are intentionally plain dataclasses rather
# than Pydantic models. They are still public inputs: foe.schemas publishes
# their JSON schemas and from_json validates them.

@dataclass(frozen=True)
class BetaPrior:
    alpha: float = 1.0
    beta: float = 1.0


@dataclass(frozen=True)
class LiftPrior:
    mean_log_lift: float
    std_log_lift: float


@dataclass(frozen=True)
class History:
    """
    Historical conversions and visitors of the metric, used as prior
    information on the arms' common rate.

    weight is the fraction of the historical visitors counted as pseudo-
    observations: k = weight * visitors at the historical rate
    h = conversions / visitors. The engine splits the k pseudo-observations
    between the arms in proportion to their visitors (arm_priors), so every
    arm is pulled the same fraction k / (N + k) of the way towards h and a
    rate that has drifted since the history favours neither arm.

    Raises:
        ValueError: If visitors or conversions are negative, conversions
            exceed visitors, or weight is outside [0, 1].
    """

    conversions: int
    visitors: int
    weight: float = 0.1

    def __post_init__(self):
        if self.visitors < 0:
            raise ValueError(f"History visitors must be >= 0, got {self.visitors}.")
        if self.conversions < 0:
            raise ValueError(
                f"History conversions must be >= 0, got {self.conversions}.")
        if self.conversions > self.visitors:
            raise ValueError(
                f"History conversions ({self.conversions}) cannot exceed visitors "
                f"({self.visitors})."
            )
        if not 0.0 <= self.weight <= 1.0:
            raise ValueError(f"History weight must be in [0, 1], got {self.weight!r}.")


@dataclass(frozen=True)
class NormalInverseGammaPrior:
    """
    Conjugate prior of an arm's mean and variance in the Bayesian model of means (Gelman et al.,
    *Bayesian data analysis*, 3rd ed., section 3.3, eq. (3.6)), in the scaled inverse-chi^2 form:

        mu | sigma^2 ~ N(mu0, sigma^2 / kappa0),  sigma^2 ~ Inv-chi^2(nu0, sigma0_sq),

    that is sigma^2 ~ Inverse-Gamma(nu0 / 2, nu0 sigma0_sq / 2). kappa0 and nu0 count prior
    observations of the mean and of the variance. Every arm gets the same prior, on the scale of
    the route it is given for: the values (route "normal") or the logs of the positive values
    (route "lognormal"); so a prior is passed together with ``route``. Without one the engine
    uses the reference prior p(mu, sigma^2) proportional to 1 / sigma^2 (kappa0 = 0, nu0 = -1).
    A shared informative prior pulls the smaller arm further, as a shared Beta prior does.

    Raises:
        ValueError: If kappa0, nu0 or sigma0_sq is not positive, or mu0 is not finite.
    """

    mu0: float
    kappa0: float
    nu0: float
    sigma0_sq: float

    def __post_init__(self):
        if not np.isfinite(self.mu0):
            raise ValueError(f"mu0 must be finite, got {self.mu0!r}.")
        for name in ("kappa0", "nu0", "sigma0_sq"):
            value = getattr(self, name)
            if not (np.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be positive and finite, got {value!r}.")


# Scales of the mixture lift prior on the log-lift scale: 0.001 * sqrt(2)**k, k = 0..21
# (0.001 to 1.45). Derivation note docs/dev/derivations/lift-prior-history.md, section 3.
MIXTURE_SCALES: Tuple[float, ...] = tuple(
    float(0.001 * np.sqrt(2.0) ** k) for k in range(22))
MIN_PAST_EXPERIMENTS = 10


@dataclass(frozen=True)
class MixtureLiftPrior:
    """
    A zero-centred scale mixture of normals on each challenger's log lift:
    density sum_k weights[k] * N(0, scales[k]**2). Built by estimate_lift_prior
    from past experiments; pass it as lift_prior= to the engine. Centred at 0,
    so it favours neither direction (prior_prob_positive_lift is 0.5).

    n_experiments and log_likelihood describe the fit (None for a mixture
    given by hand).

    Raises:
        ValueError: If scales and weights differ in length or are empty, a
            scale is not positive, or the weights are negative or do not sum
            to 1 (within 1e-6).
    """

    scales: Tuple[float, ...]
    weights: Tuple[float, ...]
    n_experiments: Optional[int] = None
    log_likelihood: Optional[float] = None

    def __post_init__(self):
        scales = tuple(float(s) for s in self.scales)
        weights = tuple(float(w) for w in self.weights)
        if not scales or len(scales) != len(weights):
            raise ValueError(
                "scales and weights must be non-empty and of the same length.")
        if any(not s > 0 for s in scales):
            raise ValueError("Every scale must be positive.")
        if any(w < 0 for w in weights) or abs(sum(weights) - 1.0) > 1e-6:
            raise ValueError("weights must be non-negative and sum to 1.")
        object.__setattr__(self, "scales", scales)
        object.__setattr__(self, "weights", weights)

    @property
    def mean_log_lift(self) -> float:
        """0: the mixture is centred at no lift."""
        return 0.0

    @property
    def std_log_lift(self) -> float:
        """Standard deviation of the mixture, sqrt(sum w_k s_k**2)."""
        return float(np.sqrt(np.dot(self.weights, np.square(self.scales))))


AnyLiftPrior = Union[LiftPrior, MixtureLiftPrior]


def lift_prior_logpdf(lift_prior: AnyLiftPrior, x: np.ndarray) -> np.ndarray:
    """Log density of a lift prior at log lifts x, elementwise."""
    x = np.asarray(x, dtype=float)
    if isinstance(lift_prior, MixtureLiftPrior):
        out = np.full(x.shape, -np.inf)
        for s, w in zip(lift_prior.scales, lift_prior.weights):
            if w > 0:
                out = np.logaddexp(out, np.log(w) + norm.logpdf(x, 0.0, s))
        return out
    return norm.logpdf(x, lift_prior.mean_log_lift, lift_prior.std_log_lift)


def _past_rows(past_experiments) -> np.ndarray:
    rows = np.asarray(past_experiments, dtype=float)
    if rows.ndim != 2 or rows.shape[1] != 4:
        raise ValueError(
            "past_experiments must be rows of (control conversions, control visitors, "
            "challenger conversions, challenger visitors)."
        )
    if not np.all(np.isfinite(rows)) or np.any(rows != np.round(rows)):
        raise ValueError("past_experiments must hold whole, finite counts.")
    if rows.shape[0] < MIN_PAST_EXPERIMENTS:
        raise ValueError(
            f"estimate_lift_prior needs at least {MIN_PAST_EXPERIMENTS} past experiments, "
            f"got {rows.shape[0]}."
        )
    x0, n0, x1, n1 = rows.T
    bad = np.flatnonzero((x0 < 1) | (x1 < 1) | (x0 > n0) | (x1 > n1))
    if bad.size:
        raise ValueError(
            f"Rows {bad.tolist()} need at least one conversion in each arm and no more "
            "conversions than visitors."
        )
    return rows


# Most Newton steps for one barrier weight (about 120 in all are typical).
_BARRIER_NEWTON_STEPS = 100


def _max_likelihood_weights(lik: np.ndarray) -> np.ndarray:
    """
    The mixture weights w on the simplex that maximise sum_i log(lik[i] @ w).

    The function is concave in w, so a log-barrier interior-point method finds
    its maximum (Boyd & Vandenberghe, Convex Optimization, sections 10.2 and
    11.3): for barrier weights mu = 1, 0.1, ..., 1e-11 it maximises
    sum_i log(lik[i] @ w) + mu * sum_k log(w_k) subject to sum_k w_k = 1 by
    Newton's method with the equality constraint, a step that keeps w
    positive and a backtracking line search. The barrier keeps the Hessian
    invertible where neighbouring scales have nearly the same likelihoods.
    Weights below 1e-12 are set to 0 at the end.
    """
    n_rows, n_scales = lik.shape
    w = np.full(n_scales, 1.0 / n_scales)
    kkt = np.zeros((n_scales + 1, n_scales + 1))
    kkt[:n_scales, n_scales] = 1.0
    kkt[n_scales, :n_scales] = 1.0

    def objective(v: np.ndarray, mu: float) -> float:
        return float(np.sum(np.log(lik @ v)) + mu * np.sum(np.log(v)))

    mu = 1.0
    while True:
        for _ in range(_BARRIER_NEWTON_STEPS):
            a = lik / (lik @ w)[:, None]
            grad = a.sum(axis=0) + mu / w
            kkt[:n_scales, :n_scales] = -(a.T @ a) - np.diag(mu / w ** 2)
            rhs = np.r_[-grad, 0.0]
            try:
                d = np.linalg.solve(kkt, rhs)[:n_scales]
            except np.linalg.LinAlgError:
                d = np.linalg.lstsq(kkt, rhs, rcond=None)[0][:n_scales]
            decrement = float(grad @ d)
            if decrement <= 2e-12:
                break
            shrinking = d < 0
            step = 1.0
            if shrinking.any():
                step = min(1.0, 0.99 * float(np.min(-w[shrinking] / d[shrinking])))
            start = objective(w, mu)
            while step > 1e-14 and objective(w + step * d, mu) < start + 0.25 * step * decrement:
                step /= 2.0
            w = w + step * d
        if n_scales * mu <= 1e-10:
            break
        mu /= 10.0
    w = np.where(w < 1e-12, 0.0, w)
    return w / w.sum()


def estimate_lift_prior(past_experiments: Sequence[Sequence[int]]) -> MixtureLiftPrior:
    """
    A lift prior from past experiments on the same metric: the spread of their
    true log lifts, with each experiment's own noise taken out.

    Each row is one challenger-control comparison: (control conversions,
    control visitors, challenger conversions, challenger visitors). Its log
    lift is y = log(x1/n1) - log(x0/n0), with variance 1/x1 - 1/n1 + 1/x0 -
    1/n0 (delta method). The true log lifts are modelled as draws from a
    zero-centred scale mixture of normals on the scales MIXTURE_SCALES, and
    the weights maximise the marginal likelihood prod_i sum_k w_k N(y_i; 0,
    s_k**2 + v_i) (Stephens 2017, eq. (2.3)), found by an interior-point
    method. The log likelihood is concave in the weights, so the result is
    the maximum: on simulated histories of 10 to 1,000 experiments it is
    within 1e-7 of it.

    Pass every experiment on the metric, not only the shipped or significant
    ones, and leave out the experiment you are analysing: a selected history
    makes the prior too wide, and the experiment's own data would count
    twice. The rows of an experiment with several challengers share its
    control and are taken as independent. The prior describes experiments
    like the past ones; a different kind of change is a different world.
    Derivation and measured reliability: docs/dev/derivations/lift-prior-history.md.

    Args:
        past_experiments: At least 10 rows of whole counts (control
            conversions, control visitors, challenger conversions, challenger
            visitors), one row per challenger-control comparison.

    Returns:
        The fitted MixtureLiftPrior, with n_experiments and log_likelihood.

    Raises:
        ValueError: With fewer than 10 rows, a row without a conversion in an
            arm, more conversions than visitors, or counts that are not whole.
    """
    rows = _past_rows(past_experiments)
    x0, n0, x1, n1 = rows.T
    y = np.log(x1 / n1) - np.log(x0 / n0)
    v = 1.0 / x1 - 1.0 / n1 + 1.0 / x0 - 1.0 / n0
    scales = np.asarray(MIXTURE_SCALES)
    total = scales[None, :] ** 2 + v[:, None]
    log_lik = -0.5 * np.log(2.0 * np.pi * total) - 0.5 * y[:, None] ** 2 / total
    shift = log_lik.max(axis=1, keepdims=True)
    lik = np.exp(log_lik - shift)
    w = _max_likelihood_weights(lik)
    ll = float(np.sum(np.log(lik @ w) + shift[:, 0]))
    return MixtureLiftPrior(
        scales=tuple(scales.tolist()), weights=tuple(w.tolist()),
        n_experiments=int(rows.shape[0]), log_likelihood=ll,
    )


_LIFT_PRIOR_STD: Dict[str, float] = {
    "narrow": 0.10,
    "medium": 0.25,
    "wide":   1.00,
}

# Original names, kept as aliases so existing callers keep working. They
# describe the prior's width only when expected_lift_pct is 0: a narrow prior
# around a non-zero lift is a confident directional belief, not skepticism.
_LIFT_PRIOR_WIDTH_ALIASES: Dict[str, str] = {
    "skeptical":     "narrow",
    "moderate":      "medium",
    "uninformative": "wide",
}

LiftPriorWidth = Literal[
    "narrow", "medium", "wide", "skeptical", "moderate", "uninformative"
]

# The lift prior when the caller passes none: N(0, 1) on log lift, the 'wide'
# prior centred at 0. Zero-centred, so it favours neither arm; it ties the
# arms together, which independent Beta priors on the arms do not.
DEFAULT_LIFT_PRIOR = LiftPrior(mean_log_lift=0.0, std_log_lift=_LIFT_PRIOR_STD["wide"])


def get_beta_prior() -> BetaPrior:
    """
    The Beta(1, 1) prior of every arm's rate. Prior beliefs about the lift
    are expressed via get_lift_prior, and history via History.
    """
    return BetaPrior(alpha=1.0, beta=1.0)


def get_lift_prior(
    expected_lift_pct: float,
    skepticism: LiftPriorWidth,
) -> LiftPrior:
    r"""
    Builds a normal prior on log-lift, centred at
    \(\log(1 + \text{expected\_lift\_pct}/100)\), with a width that controls
    how strongly lifts far from that centre are penalised.

    Args:
        expected_lift_pct: Expected relative lift as a percentage (e.g. 5.0
                           for +5%). Use 0.0 for no directional expectation.
                           Must be greater than -100.
        skepticism:        Prior width on the log-lift scale: 'narrow'
                           (\(\sigma\) 0.10), 'medium' (0.25) or 'wide' (1.00).
                           The original names 'skeptical', 'moderate' and
                           'uninformative' are accepted as aliases.

    Only a prior centred at 0 is skeptical. A narrow prior around a non-zero
    expected lift is a confident belief in that direction (+20% / narrow
    alone gives \(P(\text{lift} > 0) \approx 0.97\)); see
    prior_prob_positive_lift. get_lift_prior(0, 'wide') is the engine's
    default (DEFAULT_LIFT_PRIOR).
    """
    width = _LIFT_PRIOR_WIDTH_ALIASES.get(skepticism, skepticism)
    if width not in _LIFT_PRIOR_STD:
        raise ValueError(
            f"skepticism must be one of {list(_LIFT_PRIOR_STD)} (or the aliases "
            f"{list(_LIFT_PRIOR_WIDTH_ALIASES)}), got {skepticism!r}."
        )
    if expected_lift_pct <= -100:
        raise ValueError("expected_lift_pct must be greater than -100.")

    return LiftPrior(
        mean_log_lift=np.log1p(expected_lift_pct / 100.0),
        std_log_lift=_LIFT_PRIOR_STD[width],
    )


def prior_prob_positive_lift(lift_prior: Optional[AnyLiftPrior]) -> float:
    """
    P(lift > 0) implied by the lift prior alone, before seeing any data.

    0.5 means the prior is neutral about direction. Anything else means the
    prior by itself pushes prob_beat_control toward one side. A non-zero
    expected lift combined with a narrow ('skeptical') prior is a strong
    directional belief: +10% / narrow gives ~0.83 here. Callers should
    surface this value so the prior's pull on the decision is visible.

    None stands for the engine's default, DEFAULT_LIFT_PRIOR (0.5). A
    MixtureLiftPrior is centred at 0, so it gives 0.5 too. The
    arms' shared Beta prior is symmetric in log-lift, so it does not move
    this probability.
    """
    lift_prior = lift_prior or DEFAULT_LIFT_PRIOR
    return float(norm.cdf(lift_prior.mean_log_lift / lift_prior.std_log_lift))


def arm_priors(
    beta_prior: BetaPrior,
    history: Optional[History],
    visitors: Sequence[int],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Per-arm Beta parameters: beta_prior for every arm, plus with history the
    arm's share k * n_a / N of the k = weight * history.visitors pseudo-
    observations at the historical rate h:

        alpha_a = beta_prior.alpha + h * k * n_a / N
        beta_a  = beta_prior.beta  + (1 - h) * k * n_a / N

    Each arm's posterior mean then moves the same fraction k / (N + k) of the
    way towards h (derivation note, section 3.2). With no visitors yet the
    arms share k equally.
    """
    n = np.asarray(visitors, dtype=float)
    alphas = np.full(n.shape, float(beta_prior.alpha))
    betas = np.full(n.shape, float(beta_prior.beta))
    if history is None or history.visitors == 0 or history.weight == 0:
        return alphas, betas
    k = history.weight * history.visitors
    h = history.conversions / history.visitors
    total = n.sum()
    share = n / total if total > 0 else np.full(n.shape, 1.0 / n.size)
    return alphas + h * k * share, betas + (1.0 - h) * k * share


def mc_standard_error(weights: np.ndarray, values: np.ndarray) -> float:
    r"""
    Monte Carlo standard error of a self-normalised importance-sampling
    estimate \(\tilde\mu = \sum_i w_i f_i\) with normalised weights:

    \[
    \sqrt{\sum_i w_i^2 (f_i - \tilde\mu)^2}
    \]

    (Owen, *Monte Carlo theory, methods and examples*, ch. 9, eq. (9.9)).
    With uniform weights it is \(\sqrt{\tilde\mu(1 - \tilde\mu)/n}\) for an
    indicator f. Unlike the Kish effective sample size it depends on f, so it
    stays right when the weights are correlated with the event.
    """
    mu = float(np.average(values, weights=weights))
    return float(np.sqrt(np.sum(weights ** 2 * (values - mu) ** 2)))


def mc_margin(
    p: Optional[float] = None,
    ess: Optional[float] = None,
    z: float = 1.96,
    *,
    se: Optional[float] = None,
) -> float:
    r"""
    Monte Carlo margin of error of a probability estimated from the engine's
    weighted draws: \(z \cdot \mathrm{se}\).

    Pass a result's Monte Carlo standard error, e.g.
    ``mc_margin(se=result.prob_beat_control_mc_se)``. With the default
    \(z = 1.96\) this is the half-width of an approximate 95% interval for the
    Monte Carlo error alone; it says nothing about uncertainty from the data,
    which the probability itself already expresses.

    Deprecated form: ``mc_margin(p, ess)`` returns
    \(z \sqrt{p(1 - p)/\mathrm{ess}}\) with the Kish effective sample size.
    It understates the error when the lift prior's weights are correlated
    with the event (75-91% coverage at a nominal 95% under a lift prior the
    data contradict) and will be removed in the next major version.
    """
    if z <= 0:
        raise ValueError(f"z must be positive, got {z!r}.")
    if se is not None:
        if p is not None or ess is not None:
            raise ValueError("Pass either se or (p, ess), not both.")
        if not se >= 0:
            raise ValueError(f"se must be non-negative, got {se!r}.")
        return float(z * se)
    if p is None or ess is None:
        raise ValueError("Pass se=, the result's Monte Carlo standard error.")
    warnings.warn(
        "mc_margin(p, ess) is deprecated: the Kish effective sample size "
        "understates the Monte Carlo error under a lift prior. Pass "
        "se=result.prob_beat_control_mc_se (or prob_being_best_mc_se).",
        DeprecationWarning,
        stacklevel=2,
    )
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p must be in [0, 1], got {p!r}.")
    if ess <= 0:
        raise ValueError(f"ess must be positive, got {ess!r}.")
    return float(z * np.sqrt(p * (1.0 - p) / ess))


def prior_settings(
    beta_prior: BetaPrior, lift_prior: AnyLiftPrior, history: Optional[History]
) -> Dict[str, Any]:
    """The priors as the settings echo records them."""
    mixture = isinstance(lift_prior, MixtureLiftPrior)
    return {
        "beta_prior": BetaPriorSettings(alpha=beta_prior.alpha, beta=beta_prior.beta),
        "lift_prior": LiftPriorSettings(
            mean_log_lift=lift_prior.mean_log_lift,
            std_log_lift=lift_prior.std_log_lift,
            scales=list(lift_prior.scales) if mixture else None,
            weights=list(lift_prior.weights) if mixture else None,
        ),
        "history": (
            HistorySettings(
                conversions=history.conversions,
                visitors=history.visitors,
                weight=history.weight,
            )
            if history is not None
            else None
        ),
    }
