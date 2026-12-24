"""Options of the Bayesian model for means, shared with the settings echo."""

from enum import Enum


class MeanRoute(str, Enum):
    """
    The model a Bayesian analysis of means used (roadmap B2,
    docs/dev/derivations/sequential-means.md, section 6).

    NORMAL
        The values are modelled as normal with a Normal-Inverse-chi^2 prior: under the
        reference prior each arm's mean is t(n - 1) around its sample mean with scale s / sqrt(n).
    LOGNORMAL
        A hurdle model: the share of units with a positive value (Beta posterior, per visitor)
        times the mean of the positive values, whose logs are modelled as normal; the mean is
        p exp(mu + sigma^2 / 2). Taken when every arm's positive values look lognormal.
    """

    NORMAL = "normal"
    LOGNORMAL = "lognormal"
