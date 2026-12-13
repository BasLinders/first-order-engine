"""Options of the continuous-metric engine, shared with the settings echo."""

from enum import Enum


class AnalysisUnit(str, Enum):
    """
    The unit one row of the metric represents. Determines zero handling and,
    for the Gamma family, which likelihood model is used.

    PER_VISITOR
        Rows are visitors; non-buyers count as 0 and are kept. Captures both
        conversion-rate and spend effects. The Gamma path uses a two-part
        (hurdle) model: Bernoulli(convert) x Gamma(spend | convert).
    PER_TRANSACTION
        Rows are orders; zero-value rows are excluded. Measures order value
        among buyers only. The Gamma path uses a single Gamma per variant.
    """

    PER_VISITOR = "per_visitor"
    PER_TRANSACTION = "per_transaction"


class ContinuousApproach(str, Enum):
    """Which analysis path the engine should take."""

    HEURISTIC = "heuristic"          # normality/variance decision tree
    GAMMA_GLM = "gamma"              # Gamma / two-part GLM: test of means (+ distribution LRT)
