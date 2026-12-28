"""Shared result types and constants for the continuous metric engine."""

import math
from dataclasses import dataclass, field

import numpy as np

from foe.core.models import MeanComparison, PairwiseComparisonResult, RiskFlag, TwoPartResult


# NB2 dispersion at or below this is treated as "at the lower bound", i.e. the
# counts are equi- or underdispersed and the fit has collapsed onto Poisson.
# In NB2, Var = mu + alpha * mu^2, so alpha = 1e-4 adds 1% to the variance only
# once mu = 100 -- far above the range of a count KPI.
NB_ALPHA_LOWER_BOUND = 1e-4


@dataclass(frozen=True)
class NegBinFitResult:
    r"""
    Third element returned by ContinuousMetricEngine.fit_negbin.

    params keeps the layout of the earlier implementation's results:
    the exog coefficients, then alpha last. For an intercept-only fit
    params[0] is \(\log(\text{mean})\). A group with only
    zero counts has log-mean \(-\infty\), so its coefficients are not finite.
    """
    params: np.ndarray
    llf: float
    alpha: float
    group_means: np.ndarray


@dataclass
class _PathOutcome:
    """Internal carrier for what an analysis path produced."""

    test_name: str
    p_value: float
    test_statistic: float | None = None
    test_statistic_name: str | None = None
    effect_size: float | None = None
    effect_size_name: str | None = None
    is_normal: bool | None = None
    is_homogeneous: bool | None = None
    normality_stat: float | None = None
    normality_p: float | None = None
    levene_stat: float | None = None
    levene_p: float | None = None
    posthoc: list[PairwiseComparisonResult] | None = None
    posthoc_test_name: str | None = None
    dispersion_alpha: float | None = None
    variance_mean_ratio: float | None = None
    # Secondary distribution test (Gamma route; heuristic non-normal branch).
    distribution_test_name: str | None = None
    distribution_test_statistic: float | None = None
    distribution_p_value: float | None = None
    distribution_effect_size: float | None = None
    distribution_effect_size_name: str | None = None
    # Conclusion phrase: "the <kpi> distributions <distribution_difference>".
    distribution_difference: str = "differ in shape or spread"
    gof_p_values: dict | None = None
    highest_mean_label: str | None = None
    # Zero-inflated per-visitor data: conversion x spend-per-buyer tests.
    two_part: TwoPartResult | None = None
    # Each challenger vs the control, on every route that tests means.
    mean_comparisons: list[MeanComparison] | None = None
    extra_warnings: list[str] = field(default_factory=list)
    flags: list[RiskFlag] = field(default_factory=list)


def _finite_or_none(x) -> float | None:
    """float(x) if finite, else None (keeps NaN out of the result model)."""
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None
