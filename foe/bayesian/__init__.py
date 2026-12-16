"""
foe.bayesian: Bayesian Beta-Binomial analysis: lift priors,
posterior comparisons and monetary projection.

Import from this package (``from foe.bayesian import BayesianEngine``); the
submodules are an implementation detail.
"""

from foe.bayesian.engine import BayesianEngine
from foe.bayesian.priors import (
    DEFAULT_LIFT_PRIOR,
    BetaPrior,
    History,
    LiftPrior,
    LiftPriorWidth,
    get_beta_prior,
    get_lift_prior,
    prior_prob_positive_lift,
    mc_margin,
)

__all__ = [
    "BayesianEngine",
    "BetaPrior",
    "DEFAULT_LIFT_PRIOR",
    "History",
    "get_beta_prior",
    "get_lift_prior",
    "LiftPrior",
    "LiftPriorWidth",
    "mc_margin",
    "prior_prob_positive_lift",
]
