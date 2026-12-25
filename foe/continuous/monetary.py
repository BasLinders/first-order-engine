"""Business case: user-level monetary projection for continuous KPIs."""

import math

from foe.core.models import (
    AlternativeHypothesis,
    AnalysisUnit,
)
from foe.frequentist import compute_interval_difference


def estimate_monetary_impact_per_variant(
    mean_ctrl: float,
    std_ctrl: float,
    n_ctrl: int,
    mean_chal: float,
    std_chal: float,
    n_chal: int,
    unit: AnalysisUnit,
    daily_visitors: float,
    visitors_ctrl: int | None = None,
    visitors_chal: int | None = None,
    alpha: float = 0.05,
    alternative: AlternativeHypothesis = AlternativeHypothesis.TWO_SIDED,
    projection_period: int = 183,
) -> dict:
    """
    Projects the monetary impact of a continuous, user-level KPI (revenue,
    profit, ...) between a control and a challenger variant over a future
    period, via the same delta-method construction as
    ``FrequentistEngine.estimate_monetary_impact_per_variant`` -- the KPI
    mean here plays the role AOV plays there, and an order rate plays the
    role conversion rate plays there.

    unit = PER_VISITOR: the group means already average over every visitor
        (non-buyers included as 0), so they *are* value-per-visitor; the
        order rate is fixed at 1 for both arms.
    unit = PER_TRANSACTION: the group means are value-per-order (positive
        rows only); ``visitors_ctrl``/``visitors_chal`` (total per-variant
        visitor counts) are required so each arm's order rate (n / visitors)
        can be derived and folded into the projection -- without it, a
        per-order lift can't be translated into a per-visitor (and
        therefore daily-traffic-scaled) monetary impact.
    """
    if unit == AnalysisUnit.PER_VISITOR:
        rate_ctrl = rate_chal = 1.0
        se_rate_ctrl = se_rate_chal = 0.0
    else:
        if not visitors_ctrl or not visitors_chal:
            raise ValueError(
                "visitors_ctrl and visitors_chal (total per-variant visitor "
                "counts) are required to project a per-transaction business "
                "case; they are needed to derive each variant's order rate."
            )
        rate_ctrl = n_ctrl / visitors_ctrl
        rate_chal = n_chal / visitors_chal
        se_rate_ctrl = (
            math.sqrt(rate_ctrl * (1.0 - rate_ctrl) / visitors_ctrl)
            if 0.0 < rate_ctrl < 1.0 else 0.0
        )
        se_rate_chal = (
            math.sqrt(rate_chal * (1.0 - rate_chal) / visitors_chal)
            if 0.0 < rate_chal < 1.0 else 0.0
        )

    se_mean_ctrl = (std_ctrl / math.sqrt(n_ctrl)) if n_ctrl > 0 else 0.0
    se_mean_chal = (std_chal / math.sqrt(n_chal)) if n_chal > 0 else 0.0

    diff_value = (rate_chal * mean_chal) - (rate_ctrl * mean_ctrl)
    var_chal = (mean_chal ** 2) * (se_rate_chal ** 2) + \
                (rate_chal ** 2) * (se_mean_chal ** 2)
    var_ctrl = (mean_ctrl ** 2) * (se_rate_ctrl ** 2) + \
                (rate_ctrl ** 2) * (se_mean_ctrl ** 2)
    se_diff_value = math.sqrt(var_chal + var_ctrl)

    ci_diff_value = compute_interval_difference(
        diff_value, se_diff_value, alpha=alpha, alternative=alternative
    )

    def revenue(x: float) -> float:
        return x * daily_visitors * projection_period

    return {
        "point_estimate": revenue(diff_value),
        "ci_low": revenue(ci_diff_value[0]),
        "ci_high": revenue(ci_diff_value[1]),
        "daily_visitors": daily_visitors,
        "mean_ctrl": mean_ctrl,
        "mean_chal": mean_chal,
        "rate_ctrl": rate_ctrl,
        "rate_chal": rate_chal,
        "projection_period": projection_period,
        "unit": unit.value,
    }


def generate_monetary_conclusion(
    variant_name: str,
    monetary_result: dict,
    is_significant: bool,
) -> str:
    """UI-agnostic narrative summary of estimate_monetary_impact_per_variant's output."""
    point = monetary_result["point_estimate"]
    low, high = monetary_result["ci_low"], monetary_result["ci_high"]
    period = monetary_result["projection_period"]

    direction = "gain" if point >= 0 else "loss"
    if not is_significant:
        qualifier = " (not statistically significant -- treat as directional)"
    elif low <= 0.0 <= high:
        # The test behind is_significant and this delta-method interval use
        # different variance models, so they can disagree near the boundary.
        # Never call an effect significant while its own range includes zero.
        qualifier = (
            " (the significance test is significant, but this range includes "
            "zero -- treat as directional)"
        )
    else:
        qualifier = ""

    return (
        f"Over the next {period} days, '{variant_name}' is projected to produce a "
        f"{direction} of {abs(point):,.0f} versus the control, with a plausible range of "
        f"{low:,.0f} to {high:,.0f}{qualifier}."
    )


def run_business_case(
    group_stats: dict,
    control_label: str,
    unit: AnalysisUnit,
    daily_visitors: float,
    visitor_counts: dict | None = None,
    alpha: float = 0.05,
    alternative: AlternativeHypothesis = AlternativeHypothesis.TWO_SIDED,
    projection_period: int = 183,
    significance_by_variant: dict | None = None,
    mean_comparisons: list | None = None,
) -> list[dict]:
    """
    Runs estimate_monetary_impact_per_variant for every non-control variant
    against the control, using per-variant {"mean", "std", "count"} stats
    (the same shape run_comparison_suite's summary_stats already produces).

    ``significance_by_variant`` ({label: bool}) should come from a test of
    *means* -- the result's ``is_significant`` (2 groups) or its post-hoc
    ``is_significant`` per variant, never ``distribution_is_significant``
    (the Gamma LRT, or the rank test on the heuristic route), which is also
    true when only the shape of the distribution differs.

    ``mean_comparisons`` (the result's ``mean_comparisons``, from the
    lognormal test of means) replaces the delta-method interval of each
    variant it covers by the test's own interval for the difference of the
    means, so the range agrees with the test. It needs unit per_visitor (a
    per-transaction interval cannot be combined with the order rates), a
    two-sided alternative, and rows at confidence 1 - alpha against this
    control; otherwise ValueError.
    """
    ctrl = group_stats[control_label]
    visitor_counts = visitor_counts or {}
    significance_by_variant = significance_by_variant or {}

    by_variant = _comparisons_by_variant(
        mean_comparisons, control_label, unit, alpha, alternative
    )

    results = []
    for label, stats_ in group_stats.items():
        if label == control_label:
            continue
        monetary = estimate_monetary_impact_per_variant(
            mean_ctrl=ctrl["mean"], std_ctrl=ctrl["std"], n_ctrl=int(ctrl["count"]),
            mean_chal=stats_["mean"], std_chal=stats_[
                "std"], n_chal=int(stats_["count"]),
            unit=unit,
            daily_visitors=daily_visitors,
            visitors_ctrl=visitor_counts.get(control_label),
            visitors_chal=visitor_counts.get(label),
            alpha=alpha,
            alternative=alternative,
            projection_period=projection_period,
        )
        row = by_variant.get(str(label))
        if row is not None:
            scale = daily_visitors * projection_period
            monetary.update(
                point_estimate=row.mean_diff * scale,
                ci_low=row.ci_low * scale,
                ci_high=row.ci_high * scale,
                mean_ctrl=row.mean_control,
                mean_chal=row.mean_variant,
                interval_method=row.method,
            )
        else:
            monetary["interval_method"] = "delta"
        conclusion = generate_monetary_conclusion(
            label, monetary, significance_by_variant.get(label, False),
        )
        results.append({"variant": label, "conclusion": conclusion, **monetary})

    return results


def _comparisons_by_variant(rows, control_label, unit, alpha, alternative) -> dict:
    if not rows:
        return {}
    if unit != AnalysisUnit.PER_VISITOR:
        raise ValueError(
            "mean_comparisons can only replace the interval per visitor; per "
            "transaction the projection also needs each variant's order rate."
        )
    if alternative != AlternativeHypothesis.TWO_SIDED:
        raise ValueError(
            "mean_comparisons hold two-sided intervals; use alternative two_sided.")
    out = {}
    for row in rows:
        if str(row.control) != str(control_label):
            raise ValueError(
                f"mean_comparisons compare against '{row.control}', not '{control_label}'."
            )
        if not math.isclose(row.confidence_level, 1.0 - alpha, abs_tol=1e-12):
            raise ValueError(
                f"mean_comparisons are at confidence {row.confidence_level}, not 1 - alpha."
            )
        out[str(row.variant)] = row
    return out
