"""
A mean per visitor (revenue per visitor) as the primary of ``analyze()`` (roadmap item A12; design
note docs/dev/design/continuous-primary.md).

``as_sums`` turns the call's ``values`` into each arm's ``MeanSums``, with ``conversions`` as the
visitors with a positive total. ``run_means`` calls the engine of the method on them:
``ContinuousMetricEngine.mean_test_from_sums`` (fixed),
``BayesianEngine.run_mean_analysis_from_sums`` (bayesian), or ``process_mean_trajectory`` of
``SequentialEngine`` (sequential) or ``GSDEngine`` (group_sequential) on the looks. ``difference`` is the challenger's
difference from the control that the decision rules read the direction from, for either kind of
primary.
"""

import math
from typing import Any, Dict, List, Optional, Sequence, Union

import pandas as pd

from foe.bayesian import BayesianEngine, BetaPrior
from foe.continuous import ContinuousMetricEngine
from foe.continuous.arm_stats import SUM_COLUMNS
from foe.core.models import (
    AnalysisMethod,
    AnalysisPlan,
    AnalysisResult,
    AnalysisUnit,
    ArmValues,
    BayesianOptions,
    BayesianResult,
    FixedOptions,
    GroupSequentialMeanTrajectory,
    GroupSequentialOptions,
    MeanRoute,
    MeanSums,
    MeanTestResult,
    MetricKind,
    SequentialMeanTrajectory,
    SequentialOptions,
)
from foe.core.models.means import interval_side
from foe.core.models.methods import DEFAULT_ALPHA
from foe.core.models.options import MethodOptions
from foe.sequential import GSDEngine, SequentialEngine


def as_sums(
    values: Sequence[Union[ArmValues, Dict[str, Any]]], variants: Sequence[str],
    visitors: Sequence[int], conversions: Sequence[int],
) -> List[MeanSums]:
    """One MeanSums per arm, in arm order; refuses sums that do not fit the counts."""
    if isinstance(values, (ArmValues, dict, str)) or not isinstance(values, Sequence):
        raise ValueError(
            "values takes a list with one ArmValues (or dict of its fields) per arm.")
    if len(values) != len(variants):
        raise ValueError(
            f"values has {len(values)} entries for {len(variants)} variants.")
    arms = [v if isinstance(v, ArmValues) else ArmValues.model_validate(v)
                            for v in values]
    sums = [
        MeanSums(label=label, units=n, positive_units=x, **arm.model_dump())
        for label, n, x, arm in zip(variants, visitors, conversions, arms)
    ]
    if len({s.has_logs for s in sums}) > 1:
        raise ValueError("Give the sums of logs for every variant, or for none.")
    return sums


def check_plan_kind(plan: AnalysisPlan, is_mean: bool) -> None:
    """Refuses a call whose data are not of the planned metric's kind."""
    if (plan.metric_kind == MetricKind.MEAN) != is_mean:
        planned = "a mean per visitor" if plan.metric_kind == MetricKind.MEAN else (
            "a conversion rate (metric_kind is None)")
        given = "values were given" if is_mean else "no values were given"
        raise ValueError(f"The plan's primary metric is {planned}, but {given}.")


def check_routes(
    sums: Sequence[MeanSums], options: Sequence[MethodOptions], planned: bool
) -> None:
    """
    The routes against the sums of logs: 'lognormal' needs them, and under a plan a route left to
    the lognormality check does too. Otherwise leaving them out, after seeing the data, would
    choose Welch's test. The sequential methods have no route: they always use Welch's variance.
    """
    if sums[0].has_logs:
        return
    for route in (o.route for o in options if isinstance(o, (FixedOptions, BayesianOptions))):
        if route == MeanRoute.LOGNORMAL:
            raise ValueError(
                "route='lognormal' needs the sums of logs in values (sum_log, sum_log_sq, "
                "sum_log_cube, sum_log_fourth)."
            )
        if planned and route is None:
            raise ValueError(
                "The plan leaves the test to the lognormality check (route is None), which needs "
                "the sums of logs in values: sum_log, sum_log_sq, sum_log_cube, sum_log_fourth."
            )


def run_means(
    method: AnalysisMethod, opts: MethodOptions, sums: Sequence[MeanSums],
    alpha: Optional[float], look_id: Optional[str], lift_prior: Any,
    looks: Optional[pd.DataFrame] = None,
) -> List[Union[MeanTestResult, BayesianResult, SequentialMeanTrajectory,
                GroupSequentialMeanTrajectory]]:
    """One comparison per challenger, in arm order, as the method's engine returns them; the
    sequential methods read ``looks`` (``inputs.looks_frame``)."""
    if method == AnalysisMethod.FIXED:
        assert isinstance(opts, FixedOptions)
        return ContinuousMetricEngine.mean_test_from_sums(
            sums, alpha=DEFAULT_ALPHA if alpha is None else alpha, alternative=opts.alternative,
            route=opts.route, look_id=look_id,
        )
    if isinstance(opts, (SequentialOptions, GroupSequentialOptions)):
        return _run_looks(opts, [s.label for s in sums], alpha, look_id, looks)
    assert isinstance(opts, BayesianOptions)
    frame = pd.DataFrame({
        "variant_name": [s.label for s in sums],
        **{c: pd.Series([getattr(s, c) for s in sums], dtype=float) for c in SUM_COLUMNS},
    })
    return BayesianEngine().run_mean_analysis_from_sums(
        frame, sums[0].label, unit=AnalysisUnit.PER_VISITOR, route=opts.route,
        beta_prior=BetaPrior(**opts.beta_prior.model_dump()
                             ) if opts.beta_prior else None,
        lift_prior=lift_prior, n_samples=opts.n_samples, seed=opts.seed, look_id=look_id,
    )


def _run_looks(
    opts: Union[SequentialOptions, GroupSequentialOptions], labels: List[str],
    alpha: Optional[float], look_id: Optional[str], looks: Optional[pd.DataFrame],
) -> List[Union[SequentialMeanTrajectory, GroupSequentialMeanTrajectory]]:
    if isinstance(opts, SequentialOptions):
        found = SequentialEngine().process_mean_trajectory(
            looks, mde=math.sqrt(opts.tau), alpha=alpha, beta=opts.type_ii_error,
            num_variants=len(labels) - 1, max_units=opts.max_visitors,
            control_group_name=labels[0], look_id=look_id,
        )
    else:
        found = GSDEngine().process_mean_trajectory(
            looks, alpha=alpha, max_units=opts.max_visitors,
            spending_method=opts.spending_function, control_group_name=labels[0],
            alternative=opts.alternative, look_id=look_id,
        )
    by_name = {t.variant_name: t for t in found}
    return [by_name[label] for label in labels[1:]]


def is_mean(result: AnalysisResult) -> bool:
    """Whether the primary is a mean per visitor."""
    return result.metric_kind == MetricKind.MEAN


def difference(result: AnalysisResult, i: int, comparison: Any = None) -> float:
    """
    Challenger ``i`` minus the control, for its sign, from ``comparison`` (a sensitivity check's;
    None: the primary's). Conversions: the observed rates. A mean: the
    side of 0 the fixed test's interval lies on, or the posterior mean of the difference; under
    the lognormal model these can differ in sign from the sample means. For the sequential
    methods, which compare sample means: their difference at the latest look.
    """
    comparison = result.comparisons[i] if comparison is None else comparison
    if isinstance(comparison, MeanTestResult):
        return interval_side(comparison.ci_diff)
    if is_mean(result) and isinstance(comparison, BayesianResult):
        return comparison.expected_uplift - comparison.expected_loss
    if is_mean(result):
        return result.arms[i + 1].mean - result.arms[0].mean
    return result.arms[i + 1].rate - result.arms[0].rate


def order_key(result: AnalysisResult, i: int) -> float:
    """What challengers to ship are ordered by, highest first: the observed rate, or the
    estimated difference of the means."""
    comparison = result.comparisons[i]
    if isinstance(comparison, MeanTestResult):
        return comparison.absolute_diff
    return difference(result, i) if is_mean(result) else result.arms[i + 1].rate


__all__ = ["as_sums", "check_plan_kind", "check_routes", "difference", "is_mean", "order_key",
           "run_means"]
