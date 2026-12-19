"""
Priors of the Bayesian engine and the Monte Carlo error of its weighted draws.

Every arm gets a Beta prior on its conversion rate, and every challenger a
normal prior on its log lift log(p_i / p_0). Without a lift prior from the
caller the engine uses DEFAULT_LIFT_PRIOR, N(0, 1): independent priors on the
arms alone favour the smaller arm under the null (roadmap C1.15). History
enters through History, whose pseudo-observations are split between the arms
in proportion to their visitors. Derivation: docs/dev/derivations/bayesian-priors.md.
"""

import warnings
from dataclasses import dataclass
from typing import Dict, Literal, Optional, Sequence, Tuple

import numpy as np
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


def prior_prob_positive_lift(lift_prior: Optional[LiftPrior]) -> float:
    """
    P(lift > 0) implied by the lift prior alone, before seeing any data.

    0.5 means the prior is neutral about direction. Anything else means the
    prior by itself pushes prob_beat_control toward one side. A non-zero
    expected lift combined with a narrow ('skeptical') prior is a strong
    directional belief: +10% / narrow gives ~0.83 here. Callers should
    surface this value so the prior's pull on the decision is visible.

    None stands for the engine's default, DEFAULT_LIFT_PRIOR (0.5). The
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
