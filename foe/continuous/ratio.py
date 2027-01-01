"""
Ratio metrics per transaction with the delta method (roadmap B1).

With a unit column, a per-transaction metric such as average order value is the ratio of
totals per arm, R = sum of S_i / sum of N_i over randomisation units i (S_i a unit's value
sum, N_i its order count). Orders of one unit are correlated; units are independent. The
delta-method variance of R (foe.stats.ratio_metric) allows for that, where a test on the
order rows takes every order as independent. See docs/dev/derivations/ratio-metrics.md.
"""

from typing import Optional, Sequence

import pandas as pd

from foe.core.models import (
    AnalysisSettings,
    AnalysisUnit,
    ContinuousApproach,
    Correction,
    ContinuousMetricResult,
    MeanComparison,
    PairwiseComparisonResult,
    RatioSums,
    RiskFlag,
)
from foe.core.input_hash import input_hash, numeric
from foe.core.models.settings import echo
from foe.core.settings_echo import peeking_flags
from foe.core.wording import fmt_p_value
from foe.continuous._types import _finite_or_none, _PathOutcome
from foe.stats.distributions import norm
from foe.stats.ratio_metric import RatioEstimate, compare_ratios, ratio_estimate


TEST_NAME = "Delta-method test of ratio of totals"
POSTHOC_NAME = "Delta-method z test vs control (Bonferroni)"


def unit_sums(
    work: pd.DataFrame, group_col: str, kpi: str, unit_col: str
) -> list[RatioSums]:
    """
    One RatioSums per arm from order rows (one row per order, zero rows already removed):
    S_i is a unit's KPI sum and N_i its number of rows. Arms in sorted label order.
    """
    per_unit = (
        work.groupby([group_col, unit_col], observed=True)[kpi]
        .agg(["sum", "count"])
        .reset_index()
    )
    out = []
    for label, g in per_unit.groupby(group_col, observed=True, sort=True):
        if len(g) < 2:
            raise ValueError(
                f"Variant '{label}': the ratio test needs at least 2 units with orders "
                f"(got {len(g)})."
            )
        s = g["sum"].to_numpy(dtype=float)
        n = g["count"].to_numpy(dtype=float)
        out.append(RatioSums(
            label=str(label),
            units=int(len(g)),
            sum_numerator=float(s.sum()),
            sum_denominator=float(n.sum()),
            sum_numerator_sq=float((s * s).sum()),
            sum_denominator_sq=float((n * n).sum()),
            sum_cross=float((s * n).sum()),
        ))
    return out


def _estimate(sums: RatioSums) -> RatioEstimate:
    return ratio_estimate(
        sums.units, sums.sum_numerator, sums.sum_denominator,
        sums.sum_numerator_sq, sums.sum_denominator_sq, sums.sum_cross,
    )


def _check_arms(sums: Sequence[RatioSums], control_label: Optional[str]) -> None:
    labels = [s.label for s in sums]
    if len(labels) < 2:
        raise ValueError(f"A ratio test needs at least 2 arms, got {len(labels)}.")
    if len(set(labels)) != len(labels):
        raise ValueError(f"Arm labels must be unique, got {labels}.")
    if control_label is not None and str(control_label) not in labels:
        raise ValueError(
            f"control_label '{control_label}' is not one of the arms {labels}.")
    if control_label is None and len(labels) > 2:
        raise ValueError(
            "A ratio test with 3 or more arms needs control_label: each arm is tested "
            "against the control."
        )


def summary_rows(sums: Sequence[RatioSums], group_col: str) -> list[dict]:
    """summary_stats rows: the arm, its ratio, standard error, units and orders."""
    rows = []
    for s in sums:
        est = _estimate(s)
        rows.append({
            group_col: s.label, "ratio": est.ratio, "se": est.se,
            "units": s.units, "orders": s.sum_denominator,
        })
    return rows


def ratio_outcome(
    sums: Sequence[RatioSums], alpha: float, control_label: Optional[str]
) -> _PathOutcome:
    """
    The delta-method test of equal ratios of totals.

    Two arms: the Wald z test of the difference (no control needed for the p-value; with
    control_label, a MeanComparison of the variant against the control). Three or more
    arms (control_label required): each challenger against the control, Bonferroni over
    the challengers, and the global p-value is the smallest adjusted p-value.
    """
    _check_arms(sums, control_label)
    est = {s.label: _estimate(s) for s in sums}
    labels = [s.label for s in sums]
    if control_label is None:  # two arms: the second against the first, sorted.
        control, challengers = labels[0], labels[1:]
    else:
        control = str(control_label)
        challengers = [lbl for lbl in labels if lbl != control]
    m = len(challengers)

    outcome = _PathOutcome(test_name=TEST_NAME, p_value=1.0)
    if all(e.variance == 0 for e in est.values()):
        outcome.flags.append(RiskFlag.INSUFFICIENT_VARIANCE)
        outcome.extra_warnings.append(
            "Every unit has the same ratio in every arm: the ratio has no variance "
            "and the delta-method test is not informative."
        )

    comps = {lbl: compare_ratios(est[lbl], est[control], alpha) for lbl in challengers}
    unbounded = False
    if control_label is not None:
        outcome.mean_comparisons = []
        for lbl in challengers:
            c = comps[lbl]
            unbounded = unbounded or not c.ci_ratio.bounded
            outcome.mean_comparisons.append(MeanComparison(
                variant=lbl, control=control, method="delta",
                confidence_level=1.0 - alpha,
                mean_variant=est[lbl].ratio, mean_control=est[control].ratio,
                mean_diff=c.difference,
                ci_low=c.ci_difference[0], ci_high=c.ci_difference[1],
                ratio=c.ratio,
                ratio_ci_low=c.ci_ratio.low, ratio_ci_high=c.ci_ratio.high,
                p_value=c.p_value,
            ))
    if unbounded:
        outcome.flags.append(RiskFlag.RELATIVE_INTERVAL_UNBOUNDED)

    if m == 1:
        c = comps[challengers[0]]
        outcome.p_value = c.p_value
        outcome.test_statistic = c.z
        outcome.test_statistic_name = "z"
    else:
        zb = float(norm.ppf(1.0 - alpha / (2.0 * m)))
        rows = []
        for lbl in challengers:
            c = comps[lbl]
            p_adj = min(1.0, c.p_value * m)
            rows.append(PairwiseComparisonResult(
                comparison=f"{lbl} vs {control}", group_a=lbl, group_b=control,
                statistic=c.z if c.z is not None else 0.0, statistic_name="z",
                p_value=c.p_value, p_adj=p_adj, adjustment="bonferroni",
                is_significant=bool(p_adj < alpha), mean_diff=c.difference,
                ci_low=c.difference - zb * c.se_difference,
                ci_high=c.difference + zb * c.se_difference,
            ))
        outcome.posthoc = rows
        outcome.posthoc_test_name = POSTHOC_NAME
        outcome.p_value = min(r.p_adj for r in rows)
    outcome.highest_mean_label = max(labels, key=lambda lbl: est[lbl].ratio)
    return outcome


def ratio_conclusion(kpi: str, outcome: _PathOutcome, alpha: float) -> str:
    """Conclusion text for the ratio of totals (mean KPI per order, units clustered)."""
    p = fmt_p_value(outcome.p_value)
    if outcome.p_value < alpha:
        return (
            f"Significant difference: the {TEST_NAME.lower()} ({p}) finds a statistically "
            f"significant difference in {kpi} per order between the variants, with orders "
            f"grouped by unit. '{outcome.highest_mean_label}' has the highest {kpi} per order."
        )
    return (
        f"Inconclusive: the {TEST_NAME.lower()} ({p}) finds no statistically significant "
        f"difference in {kpi} per order between the variants, with orders grouped by unit. "
        "That does not show that the variants have the same ratio."
    )


def ratio_result(
    sums: Sequence[RatioSums],
    kpi: str,
    alpha: float,
    control_label: Optional[str],
    settings: AnalysisSettings,
    group_col: str,
    approach: ContinuousApproach = ContinuousApproach.HEURISTIC,
    warnings: Optional[list[str]] = None,
    extra_flags: Optional[list[RiskFlag]] = None,
) -> ContinuousMetricResult:
    """Build the ContinuousMetricResult of the delta-method test from the arms' sums."""
    outcome = ratio_outcome(sums, alpha, control_label)
    p_value = float(min(max(outcome.p_value, 0.0), 1.0))
    return ContinuousMetricResult(
        kpi=kpi,
        approach_used=approach,
        unit=AnalysisUnit.PER_TRANSACTION,
        test_name=outcome.test_name,
        p_value=p_value,
        is_significant=bool(p_value < alpha),
        test_statistic=_finite_or_none(outcome.test_statistic),
        test_statistic_name=outcome.test_statistic_name,
        summary_stats=summary_rows(sums, group_col),
        posthoc_results=outcome.posthoc,
        posthoc_test_name=outcome.posthoc_test_name,
        conclusion=ratio_conclusion(kpi, outcome, alpha),
        warnings=list(warnings or []) + outcome.extra_warnings,
        risk_flags=outcome.flags + list(extra_flags or []),
        analysis_settings=settings,
        mean_comparisons=outcome.mean_comparisons,
    )


def ratio_test_from_sums(
    sums: Sequence[RatioSums],
    kpi: str = "ratio",
    alpha: float = 0.05,
    control_label: Optional[str] = None,
    look_id: Optional[str] = None,
    group_col: str = "experience_variant_label",
) -> ContinuousMetricResult:
    """
    The delta-method test of equal ratios of totals from each arm's sufficient sums.

    Gives the same result as run_comparison_suite per transaction with a unit column on the
    rows those sums came from, without the rows. Two arms: a Wald z test of the difference
    in ratios; with control_label, mean_comparisons holds the difference and Fieller's
    interval for the ratio of the two ratios (relative_interval_unbounded when it is the
    whole line). Three or more arms need control_label: each arm is tested against the
    control, Bonferroni-adjusted, and the global p-value is the smallest adjusted one.

    analysis_settings echoes alpha and look_id; its input_hash covers the sums, one row per
    arm in the order given (labels excluded). summary_stats are keyed by ``group_col``.

    Raises:
        ValueError: Fewer than 2 arms, duplicate labels, an unknown control_label, or 3+
            arms without one.
    """
    sums = list(sums)
    _check_arms(sums, control_label)
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")
    fields = ("units", "sum_numerator", "sum_denominator", "sum_numerator_sq",
              "sum_denominator_sq", "sum_cross")
    hashed = input_hash(
        [numeric(f, [getattr(s, f) for s in sums]) for f in fields], sort_rows=False
    )
    settings = echo(
        hashed, look_id=look_id, alpha=alpha, alpha_per_comparison=alpha,
        correction=Correction.NONE, unit=AnalysisUnit.PER_TRANSACTION,
    )
    return ratio_result(
        sums, kpi, alpha, control_label, settings, group_col,
        extra_flags=peeking_flags(look_id),
    )
