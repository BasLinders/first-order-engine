"""
foe.bayesian: Bayesian Beta-Binomial analysis: lift priors,
posterior comparisons and monetary projection. estimate_lift_prior
fits a MixtureLiftPrior to past experiments.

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
    MIN_PAST_EXPERIMENTS,
    MIXTURE_SCALES,
    MixtureLiftPrior,
    NormalInverseGammaPrior,
    estimate_lift_prior,
    get_beta_prior,
    get_lift_prior,
    prior_prob_positive_lift,
    mc_margin,
)

__all__ = [
    "BayesianEngine",
    "BetaPrior",
    "DEFAULT_LIFT_PRIOR",
    "estimate_lift_prior",
    "History",
    "get_beta_prior",
    "get_lift_prior",
    "LiftPrior",
    "LiftPriorWidth",
    "mc_margin",
    "MIN_PAST_EXPERIMENTS",
    "MIXTURE_SCALES",
    "MixtureLiftPrior",
    "NormalInverseGammaPrior",
    "prior_prob_positive_lift",
]
