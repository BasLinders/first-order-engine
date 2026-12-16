"""
Monetary impact (deterministic).

Unlike the Bayesian engine's run_monetary_projection, this does not
simulate a posterior: a frequentist result has no distribution over
the true rate, only a point estimate and a confidence interval. These
helpers translate that point estimate and CI directly into a revenue
range via simple arithmetic, so the claim never exceeds what the CI
actually licenses ("with X% confidence, between low and high").
"""

import math
from typing import Dict, Any, Tuple

from foe.core.models import AlternativeHypothesis
from foe.frequentist.confidence import compute_interval_difference


def estimate_monetary_impact(
    diff: float,
    ci_diff: Tuple[float, float],
    daily_visitors: float,
    aov: float,
    projection_period: int = 183,
) -> Dict[str, Any]:
    """
    Deterministically scales an absolute conversion-rate difference (and
    its confidence interval) into a monetary range over projection_period
    days, given expected daily traffic and Average Order Value.

    revenue(d) = d * daily_visitors * aov * projection_period

    A one-sided test's infinite CI bound (see FrequentistResult.ci_diff)
    propagates as +/-inf rather than being silently clipped; render it as
    "unbounded" rather than a literal number (see generate_monetary_conclusion).
    """
    def revenue(rate_diff: float) -> float:
        return rate_diff * daily_visitors * aov * projection_period

    return {
        "point_estimate": revenue(diff),
        "ci_low": revenue(ci_diff[0]),
        "ci_high": revenue(ci_diff[1]),
        "daily_visitors": daily_visitors,
        "aov": aov,
        "projection_period": projection_period,
    }


def estimate_monetary_impact_per_variant(
    p_ctrl: float,
    se_ctrl: float,
    aov_ctrl: float,
    p_chal: float,
    se_chal: float,
    aov_chal: float,
    daily_visitors: float,
    alpha: float = 0.05,
    alternative: AlternativeHypothesis = AlternativeHypothesis.TWO_SIDED,
    projection_period: int = 183,
    se_aov_ctrl: float = 0.0,
    se_aov_chal: float = 0.0,
) -> Dict[str, Any]:
    r"""
    Like estimate_monetary_impact, but allows Control and Challenger to
    carry different Average Order Values -- e.g. a pricing or
    merchandising test where AOV itself may differ by variant, not just
    the conversion rate.

    estimate_monetary_impact scales a single rate-difference CI by one
    shared AOV; that is only valid when AOV is identical across variants,
    since \(\text{revenue}(d) = d \cdot \mathrm{AOV}\) is not equal to
    \(p_{\text{chal}} \mathrm{AOV}_{\text{chal}}
    - p_{\text{ctrl}} \mathrm{AOV}_{\text{ctrl}}\) when
    \(\mathrm{AOV}_{\text{chal}} \ne \mathrm{AOV}_{\text{ctrl}}\). This
    method instead builds the value-weighted difference directly:

    \[
    X = p_{\text{chal}} \mathrm{AOV}_{\text{chal}}
        - p_{\text{ctrl}} \mathrm{AOV}_{\text{ctrl}}
    \]

    By default (se_aov_ctrl = se_aov_chal = 0.0) AOV is treated as a fixed
    known constant, and only conversion-rate uncertainty is propagated:

    \[
    \mathrm{SE}(X) = \sqrt{
        \mathrm{AOV}_{\text{chal}}^2 \mathrm{SE}_{\text{chal}}^2
        + \mathrm{AOV}_{\text{ctrl}}^2 \mathrm{SE}_{\text{ctrl}}^2
    }
    \]

    This understates uncertainty whenever AOV itself is an ESTIMATE (e.g.
    the mean of a finite sample of order values) rather than a truly known
    constant: a "guaranteed" AOV gap can make X look confidently positive
    even when the underlying conversion-rate difference alone is nowhere
    near significant. Passing se_aov_ctrl/se_aov_chal (e.g.
    sample_std_of_order_value / sqrt(n_orders)) propagates that estimation
    uncertainty too, via the standard delta-method variance of a product
    of two independent random variables (dropping the second-order
    \(\operatorname{Var}(p)\operatorname{Var}(\mathrm{AOV})\) cross term):

    \[
    \begin{aligned}
    \operatorname{Var}(p \cdot \mathrm{AOV})
        &\approx \mathrm{AOV}^2 \operatorname{Var}(p)
        + p^2 \operatorname{Var}(\mathrm{AOV}) \\
    \mathrm{SE}(X) &= \sqrt{
        \mathrm{AOV}_{\text{chal}}^2 \mathrm{SE}_{\text{chal}}^2
        + p_{\text{chal}}^2 \mathrm{SE}_{\mathrm{AOV},\text{chal}}^2
        + \mathrm{AOV}_{\text{ctrl}}^2 \mathrm{SE}_{\text{ctrl}}^2
        + p_{\text{ctrl}}^2 \mathrm{SE}_{\mathrm{AOV},\text{ctrl}}^2
    }
    \end{aligned}
    \]

    assuming p_ctrl and p_chal are independent, and AOV and conversion
    status are independent within a variant. The CI for X reuses
    compute_interval_difference, so a one-sided alternative still
    produces a +/-inf bound rather than being silently clipped.

    Reduces to estimate_monetary_impact's result when aov_ctrl == aov_chal
    and se_aov_ctrl == se_aov_chal == 0.0
    (\(X = \mathrm{AOV} \cdot d\), \(\mathrm{SE}(X) = \mathrm{AOV} \cdot \mathrm{SE}_d\)).
    """
    diff_value = (p_chal * aov_chal) - (p_ctrl * aov_ctrl)
    var_chal = (aov_chal ** 2) * (se_chal ** 2) + (p_chal ** 2) * (se_aov_chal ** 2)
    var_ctrl = (aov_ctrl ** 2) * (se_ctrl ** 2) + (p_ctrl ** 2) * (se_aov_ctrl ** 2)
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
        "aov_ctrl": aov_ctrl,
        "aov_chal": aov_chal,
        "projection_period": projection_period,
    }


def generate_monetary_conclusion(
    variant_name: str,
    monetary_result: Dict[str, Any],
    is_significant: bool,
    alternative: AlternativeHypothesis = AlternativeHypothesis.TWO_SIDED,
) -> str:
    """
    UI-agnostic narrative summary of estimate_monetary_impact's (or
    estimate_monetary_impact_per_variant's) output.

    `alternative` must match the one that produced the CI behind this
    monetary_result: the alternative of the ci_diff passed to
    estimate_monetary_impact, or the one passed to
    estimate_monetary_impact_per_variant (and so to
    compute_interval_difference). See compute_interval_difference's
    docstring for the underlying convention:

        GREATER   -> lower bound only: (diff - z*se, +inf)
        LESS      -> upper bound only: (-inf, diff + z*se)
        TWO_SIDED -> symmetric:        (diff - z*se, diff + z*se)

    Concretely: for a one-sided test, one side of monetary_result's CI is
    always +/-inf by construction -- that is not a missing value, a fallback,
    or a sign of low confidence, it's the definition of "one-sided." This
    function therefore branches on `alternative` for the significant case, so
    a significant GREATER result reads as an open-ended "at least X" claim
    rather than pairing a real number with "unbounded" as if they formed a
    comparable range. If `alternative` doesn't match what actually produced
    monetary_result, the wording here will misrepresent the interval, since
    this function has no independent way to detect that mismatch.
    """

    def fmt(x: float) -> str:
        return "unbounded" if math.isinf(x) else f"{x:,.0f}"

    point = monetary_result["point_estimate"]
    ci_low = monetary_result["ci_low"]
    ci_high = monetary_result["ci_high"]
    period = monetary_result["projection_period"]
    range_str = f"{fmt(ci_low)} to {fmt(ci_high)}"

    if not is_significant:
        return (
            f"'{variant_name}' is not statistically significant, so this monetary "
            f"range ({range_str} over {period} days) reflects the full uncertainty "
            "in the observed effect; the test does not show a gain or a loss."
        )

    if ci_low <= 0.0 <= ci_high:
        # The test behind is_significant and this interval can use different
        # variance models, so they can disagree near the boundary. Never call
        # an effect significant while its own range includes zero.
        return (
            f"'{variant_name}' is projected to produce a "
            f"{'gain' if point >= 0 else 'loss'} of {fmt(abs(point))} over the next "
            f"{period} days relative to control, with {range_str} as the confidence "
            "range. The significance test is significant, but this range includes "
            "zero -- treat it as directional."
        )

    if alternative == AlternativeHypothesis.GREATER:
        return (
            f"'{variant_name}' is projected to generate a monetary uplift of "
            f"at least {fmt(ci_low)} over the next {period} days. This is a "
            "one-sided estimate, so no statistical upper bound is calculated -- "
            f"the point estimate ({fmt(point)}) is your best single guess for "
            "the actual size, not the ceiling."
        )

    if alternative == AlternativeHypothesis.LESS:
        # One-sided interval (-inf, ci_high), significant: ci_high < 0, so the
        # loss is at least |ci_high|. The point estimate is a larger loss.
        return (
            f"'{variant_name}' is projected to cost at least {fmt(abs(ci_high))} "
            f"over the next {period} days relative to control. This is a "
            "one-sided estimate, so no statistical limit on the size of the loss "
            f"is calculated -- the point estimate (a loss of {fmt(abs(point))}) is "
            "the best single guess for the actual size, not the ceiling."
        )

    if point >= 0:
        return (
            f"'{variant_name}' is projected to generate a monetary uplift of "
            f"{fmt(point)} over the next {period} days, with {range_str} as the "
            "confidence range around that estimate."
        )
    return (
        f"'{variant_name}' is projected to cost {fmt(abs(point))} over the next "
        f"{period} days relative to control, with {range_str} as the confidence "
        "range around that estimate."
    )
