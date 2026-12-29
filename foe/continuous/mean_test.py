"""
The fixed-horizon test of a mean per visitor from each arm's sums (roadmap item A12;
docs/dev/design/continuous-primary.md, sections 4-6).

Two routes, as in the Bayesian model for means:

- "lognormal": the generalized test of ``foe.continuous.lognormal`` (Krishnamoorthy and Mathew
  2003), whose draws need only the number, mean and variance of the logs of the positive totals;
- "normal": Welch's test of the sample means, with Fieller's interval for the ratio.

The rule (C1.11) takes the lognormal test when every arm's positive totals pass D'Agostino's K^2
test on their logs at the Sidak level, and Welch's test otherwise. Used without that check the
lognormal test rejects equal means when the spend is not lognormal and its shape differs between
the arms, more often as the sample grows. Challengers are compared with the control at the
Bonferroni level alpha / m.

Each arm's draws come from its own stream, seeded from its statistics: the same sums give the same
result, and renaming or reordering the challengers changes no draw.
"""

import math
from typing import List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from foe.continuous.arm_stats import (
    SUM_COLUMNS,
    ArmStats,
    check_p_value,
    stats_from_sums,
)
from foe.continuous.lognormal import check_level, generalized_draws, keyed_streams
from foe.core.input_hash import input_hash, numeric
from foe.core.models import (
    AlternativeHypothesis,
    AnalysisUnit,
    Correction,
    MeanRoute,
    MeanSums,
    MeanTestResult,
    MetricKind,
    RiskFlag,
    RouteReason,
)
from foe.core.models.settings import echo
from foe.core.settings_echo import peeking_flags
from foe.core.wording import fmt_p_value
from foe.stats.distributions import t as t_dist
from foe.stats.ratio import fieller_interval

TEST_NAMES = {MeanRoute.NORMAL: "Welch's t-test", MeanRoute.LOGNORMAL: "lognormal test of means"}
_INF = math.inf
_TWO, _GREATER = AlternativeHypothesis.TWO_SIDED, AlternativeHypothesis.GREATER
# A sum of squares around the mean at most this fraction of sum_sq is rounding: all totals equal.
_CONSTANT = 1e-12


class _Pair(NamedTuple):
    """One challenger's test: the means, the p-value, the intervals (difference; ratio of the
    means, None without a positive control mean) and whether there was a variance to test with."""

    mean: float
    control_mean: float
    p_value: float
    ci_diff: Tuple[float, float]
    ci_ratio: Optional[Tuple[float, float]]
    tested: bool = True


def arm_stats(sums: MeanSums) -> ArmStats:
    """The arm's statistics; log moments NaN without sums of logs, and the variance 0 when all
    its totals are equal up to rounding."""
    values = {c: getattr(sums, c) for c in SUM_COLUMNS}
    stats = stats_from_sums(
        {c: math.nan if v is None else v for c, v in values.items()}, AnalysisUnit.PER_VISITOR
    )
    if stats.variance * (stats.units - 1) <= _CONSTANT * sums.sum_sq:
        stats = ArmStats(**{**vars(stats), "variance": 0.0})
    return stats


def choose_test(
    arms: Sequence[ArmStats], labels: Sequence[str], logs: bool, route: Optional[MeanRoute],
) -> Tuple[MeanRoute, RouteReason, Optional[float]]:
    """The route, why it was taken, and the check's p-value (None when it was not needed)."""
    if route is not None:
        route = MeanRoute(route)
        if route == MeanRoute.LOGNORMAL:
            if not logs:
                raise ValueError("The route 'lognormal' needs the sums of logs (sum_log, ...).")
            for label, a in zip(labels, arms):
                if a.negative or a.positive < 2 or not a.log_variance > 0:
                    raise ValueError(
                        f"Variant '{label}': the route 'lognormal' needs at least 2 positive "
                        "totals that are not all equal, and no negative ones."
                    )
        return route, RouteReason.GIVEN, None
    if not logs:
        return MeanRoute.NORMAL, RouteReason.NO_LOG_SUMS, None
    p = check_p_value(arms)
    if p is None:
        return MeanRoute.NORMAL, RouteReason.CHECK_NOT_POSSIBLE, None
    if p < check_level(len(arms)):
        return MeanRoute.NORMAL, RouteReason.CHECK_FAILED, p
    return MeanRoute.LOGNORMAL, RouteReason.CHECK_PASSED, p


def _sided(low: float, high: float, alternative: AlternativeHypothesis) -> Tuple[float, float]:
    """The interval with the side the alternative leaves open."""
    if alternative == _TWO:
        return low, high
    return (low, _INF) if alternative == _GREATER else (-_INF, high)


def _tail(level: float, alternative: AlternativeHypothesis) -> float:
    return level / 2.0 if alternative == _TWO else level


def _p_value(below: float, above: float, alternative: AlternativeHypothesis) -> float:
    """From the one-sided p-values of "greater" (below: no higher than the control) and "less"."""
    if alternative == _TWO:
        return min(2.0 * min(below, above), 1.0)
    return below if alternative == _GREATER else above


def _welch(a: ArmStats, c: ArmStats, level: float, alternative: AlternativeHypothesis) -> _Pair:
    va, vc = a.variance / a.units, c.variance / c.units
    diff, has_ratio = a.mean - c.mean, c.mean > 0
    if not va + vc > 0:
        return _Pair(a.mean, c.mean, 1.0, (-_INF, _INF), (-_INF, _INF) if has_ratio else None,
                     tested=False)
    df = (va + vc) ** 2 / (va ** 2 / (a.units - 1) + vc ** 2 / (c.units - 1))
    se = math.sqrt(va + vc)
    crit = float(t_dist.ppf(1.0 - _tail(level, alternative), df))
    ratio = None
    if has_ratio:
        found = fieller_interval(a.mean, c.mean, va, vc, 0.0, crit)
        ratio = _sided(found.low, found.high, alternative) if found.bounded else (-_INF, _INF)
    return _Pair(
        a.mean, c.mean,
        _p_value(float(t_dist.sf(diff / se, df)), float(t_dist.sf(-diff / se, df)), alternative),
        _sided(diff - crit * se, diff + crit * se, alternative), ratio,
    )


def _lognormal(
    arms: Sequence[ArmStats], level: float, alternative: AlternativeHypothesis
) -> List[_Pair]:
    estimates, _, draws = zip(*(
        generalized_draws(rng, a.positive, a.log_mean, a.log_variance, a.units)
        for rng, a in zip(keyed_streams([a.key() for a in arms]), arms)
    ))
    tail = _tail(level, alternative)
    control, m0 = np.exp(draws[0]), math.exp(estimates[0])
    out = []
    for estimate, t in zip(estimates[1:], draws[1:]):
        d = t - draws[0]
        low, high = np.quantile(np.exp(t) - control, [tail, 1.0 - tail])
        r_low, r_high = np.exp(np.quantile(d, [tail, 1.0 - tail]))
        out.append(_Pair(
            math.exp(estimate), m0,
            _p_value(float(np.mean(d <= 0.0)), float(np.mean(d >= 0.0)), alternative),
            _sided(float(low), float(high), alternative),
            _sided(float(r_low), float(r_high), alternative),
        ))
    return out


def _conclusion(kpi: str, label: str, control: str, route: MeanRoute, pair: _Pair,
                significant: bool, alternative: AlternativeHypothesis, level: float,
                corrected: bool) -> str:
    if not pair.tested:
        return (
            f"No test: {kpi} per visitor does not vary within '{label}' or '{control}', so the "
            "means cannot be compared."
        )
    against = f", tested at {level:.4g} because of the other challengers" if corrected else ""
    found = f"the {TEST_NAMES[route]} ({fmt_p_value(pair.p_value)}{against})"
    if significant:
        # The side of the interval, which is the test's; a two-sided interval excludes 0.
        up = pair.ci_diff[0] >= 0 if alternative == _TWO else alternative == _GREATER
        return (
            f"Significant difference: {found} finds that '{label}' has a "
            f"{'higher' if up else 'lower'} mean {kpi} per visitor than '{control}'."
        )
    what = {_TWO: "different", _GREATER: "higher"}.get(alternative, "lower")
    return (
        f"Inconclusive: {found} does not show a {what} mean {kpi} per visitor for '{label}' "
        f"than for '{control}'. That does not show that the means are the same."
    )


def mean_test_from_sums(
    sums: Sequence[MeanSums],
    kpi: str = "value",
    alpha: float = 0.05,
    alternative: AlternativeHypothesis = AlternativeHypothesis.TWO_SIDED,
    route: Optional[MeanRoute] = None,
    look_id: Optional[str] = None,
) -> List[MeanTestResult]:
    """
    Fixed-horizon test of each challenger's mean per visitor against the control's, from sums.

    Args:
        sums: One MeanSums per arm, the control first. The sums of logs are given for every arm
            or for none.
        kpi: The metric's name in the conclusions ("revenue").
        alpha: Family-wise significance level; each of m challengers is tested at alpha / m.
        alternative: Two-sided, or one-sided for a higher ("greater") or lower ("less") mean.
        route: None applies the rule: the lognormal test when every arm's positive totals look
            lognormal, Welch's test otherwise or without the sums of logs. "normal" is Welch's
            test and "lognormal" the lognormal test, whatever the data look like. Name a route
            before seeing the data, not after comparing the two.
        look_id: Echoed; on this fixed-horizon test it adds fixed_horizon_peeking.

    Returns:
        list[MeanTestResult]: One per challenger, in the order given, with the means, their
        difference and relative lift with intervals, the p-value, the route and why it was taken.
        With heavy tails that are not lognormal and unequal arms, Welch's test finds the smaller
        arm worse too often; split revenue tests equally.

        risk_flags: insufficient_variance when neither arm's totals vary (p_value 1, no
        interval), relative_interval_unbounded, fixed_horizon_peeking.

        analysis_settings: alpha, alpha_per_comparison, correction (bonferroni, or none with one
        challenger), alternative, unit, route, metric_kind and input_hash over the sums, one row per arm in the order given.

    Raises:
        ValueError: Fewer than 2 arms, duplicate labels, alpha outside (0, 1), sums of logs for
            some arms only, or the route "lognormal" without the data it needs.
    """
    sums = list(sums)
    labels = [s.label for s in sums]
    if len(sums) < 2:
        raise ValueError("mean_test_from_sums needs the sums of at least two variants.")
    if len(set(labels)) != len(labels):
        raise ValueError(f"Variant labels must be unique; got {labels}.")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")
    logs = {s.has_logs for s in sums}
    if len(logs) > 1:
        raise ValueError("Give the sums of logs for every variant, or for none.")
    alternative = AlternativeHypothesis(alternative)
    arms = [arm_stats(s) for s in sums]
    route, reason, check_p = choose_test(arms, labels, logs.pop(), route)
    m = len(arms) - 1
    level = alpha / m
    settings = echo(
        input_hash([numeric(c, [getattr(s, c) for s in sums]) for c in SUM_COLUMNS],
                   sort_rows=False),
        look_id=look_id, alpha=alpha, alpha_per_comparison=level,
        correction=Correction.BONFERRONI if m > 1 else Correction.NONE,
        alternative=alternative, unit=AnalysisUnit.PER_VISITOR, route=route,
        metric_kind=MetricKind.MEAN,
    )
    if route == MeanRoute.LOGNORMAL:
        pairs = _lognormal(arms, level, alternative)
    else:
        pairs = [_welch(a, arms[0], level, alternative) for a in arms[1:]]
    return [
        _result(kpi, label, labels[0], route, reason, check_p, pair, level, alternative, settings)
        for label, pair in zip(labels[1:], pairs)
    ]


def _result(kpi, label, control, route, reason, check_p, pair: _Pair, level, alternative,
            settings) -> MeanTestResult:
    flags = [] if pair.tested else [RiskFlag.INSUFFICIENT_VARIANCE]
    relative = None
    if pair.ci_ratio is not None:
        relative = (pair.ci_ratio[0] - 1.0, pair.ci_ratio[1] - 1.0)
        if pair.tested and relative == (-_INF, _INF):
            flags.append(RiskFlag.RELATIVE_INTERVAL_UNBOUNDED)
    method = "generalized" if route == MeanRoute.LOGNORMAL else "fieller"
    significant = pair.tested and pair.p_value < level
    return MeanTestResult(
        variant_label=label,
        control_label=control,
        route=route,
        route_reason=reason,
        check_p_value=check_p,
        mean=pair.mean,
        control_mean=pair.control_mean,
        absolute_diff=pair.mean - pair.control_mean,
        uplift=pair.mean / pair.control_mean - 1.0 if pair.control_mean > 0 else None,
        p_value=pair.p_value,
        is_significant=significant,
        ci_diff=pair.ci_diff,
        ci_relative=relative,
        ci_relative_method=method if relative is not None else None,
        conclusion=_conclusion(kpi, label, control, route, pair, significant, alternative, level,
                               settings.correction == Correction.BONFERRONI),
        risk_flags=flags + peeking_flags(settings.look_id),
        analysis_settings=settings,
    )


__all__ = ["TEST_NAMES", "arm_stats", "choose_test", "mean_test_from_sums"]
