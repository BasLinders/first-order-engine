from foe.stats.distributions import norm
from foe.stats.proportions import newcombe_diff_interval
from foe.stats.ratio import fieller_interval, mover_log_ratio_interval
from foe.stats.score import score_interval_difference, score_interval_ratio
from foe.stats.regression_score import (
    lin_score_interval_difference,
    lin_score_interval_ratio,
)
from foe.stats import exact_unconditional
from typing import Tuple, Dict, Any, Optional
from foe.core.models import AlternativeHypothesis

RELATIVE_CI_FIELLER = "fieller"
RELATIVE_CI_MOVER = "mover_wilson_log"
RELATIVE_CI_SCAS = "scas"
RELATIVE_CI_EXACT = "exact_unconditional_score"

_EXACT_ALTERNATIVE = {
    AlternativeHypothesis.TWO_SIDED: "two-sided",
    AlternativeHypothesis.GREATER: "greater",
    AlternativeHypothesis.LESS: "less",
}


def compute_exact_intervals(
    ctrl_conv: int,
    ctrl_n: int,
    chal_conv: int,
    chal_n: int,
    alpha: float = 0.05,
    alternative: AlternativeHypothesis = AlternativeHypothesis.TWO_SIDED,
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    r"""
    Exact unconditional score intervals (tail method; Chan & Zhang 1999, as
    given by Agresti & Min 2001) for \(p_{\text{chal}} - p_{\text{ctrl}}\)
    and the relative lift \(p_{\text{chal}} / p_{\text{ctrl}} - 1\). Returns
    (ci_diff, ci_relative).

    Two-sided: each limit inverts a one-sided exact test at alpha / 2, so each
    tail misses with probability at most alpha / 2 at every pair of rates,
    up to accepted islands narrower than the limit search's scan step
    (foe.stats.exact_unconditional; worst measured 2.52% against 2.5%).
    One-sided alternatives give one bound at level \(1 - \alpha\), the
    other side at +/-inf. Both intervals are defined with zero counts: with no
    challenger conversions the relative lower limit is -100%, with none in the
    control the relative upper limit is +inf. No reduction_factor.
    Derivation: docs/dev/derivations/boschloo-intervals.md.
    """
    alt = _EXACT_ALTERNATIVE[alternative]
    low, high = exact_unconditional.interval(
        chal_conv, chal_n, ctrl_conv, ctrl_n, exact_unconditional.DIFFERENCE, alpha, alt
    )
    r_low, r_high = exact_unconditional.interval(
        chal_conv, chal_n, ctrl_conv, ctrl_n, exact_unconditional.RATIO, alpha, alt
    )
    ci_diff = _one_sided(float(low), float(high), alternative)
    ci_rel = _one_sided(float(r_low - 1.0), float(r_high - 1.0), alternative)
    return ci_diff, ci_rel


def compute_score_intervals(
    ctrl_conv: float,
    ctrl_n: float,
    chal_conv: float,
    chal_n: float,
    alpha: float = 0.05,
    alternative: AlternativeHypothesis = AlternativeHypothesis.TWO_SIDED,
    reduction_factor: float = 1.0,
) -> Tuple[Tuple[float, float], Optional[Tuple[float, float]]]:
    r"""
    Skewness-corrected score intervals (Laud 2017, Appendix A.1 and A.2) for
    the difference \(p_{\text{chal}} - p_{\text{ctrl}}\) and the relative lift
    \(p_{\text{chal}} / p_{\text{ctrl}} - 1\). Returns (ci_diff, ci_relative).

    They invert run_synthesis's score test at the same alpha and direction,
    so each excludes 0 exactly when the test rejects. One-sided alternatives
    give one bound at level \(1 - \alpha\), the other side at +/-inf.
    reduction_factor scales the variance by \(\varphi\) and keeps the
    standardized skewness (docs/dev/derivations/fixed-horizon-score.md).

    ci_relative is None when the control has no conversions (relative lift
    undefined); with no challenger conversions its lower limit is -100%.
    """
    two_sided = alternative == AlternativeHypothesis.TWO_SIDED
    z = norm.ppf(1 - alpha / 2) if two_sided else norm.ppf(1 - alpha)
    phi = reduction_factor
    low, high = score_interval_difference(chal_conv, chal_n, ctrl_conv, ctrl_n, z, phi)
    ci_diff = _one_sided(float(low), float(high), alternative)
    if ctrl_conv == 0:
        return ci_diff, None
    r_low, r_high = score_interval_ratio(chal_conv, chal_n, ctrl_conv, ctrl_n, z, phi)
    ci_rel = _one_sided(float(r_low - 1.0), float(r_high - 1.0), alternative)
    return ci_diff, ci_rel


def compute_lin_score_intervals(
    arm_chal,
    arm_ctrl,
    spread: float,
    alpha: float = 0.05,
    alternative: AlternativeHypothesis = AlternativeHypothesis.TWO_SIDED,
) -> Tuple[Tuple[float, float], Optional[Tuple[float, float]]]:
    r"""
    Intervals that invert the skewness-corrected score of Lin's regression
    on a binary outcome (foe.stats.regression_score; derivation in
    docs/dev/derivations/lin-unequal-arms.md): ci for the difference of the
    fitted means and ci_relative for their ratio minus 1. arm_chal and
    arm_ctrl are BinaryArm fits; spread scales the covariate mean's
    variance term. Returns (ci, ci_relative).

    Each excludes 0 exactly when the score test at the same alpha and
    direction rejects. One-sided alternatives give one bound at level
    \(1 - \alpha\), the other side at +/-inf. ci_relative is None when the
    control's fitted mean is not positive.
    """
    two_sided = alternative == AlternativeHypothesis.TWO_SIDED
    z = norm.ppf(1 - alpha / 2) if two_sided else norm.ppf(1 - alpha)
    low, high = lin_score_interval_difference(arm_chal, arm_ctrl, z, spread)
    ci = _one_sided(float(low), float(high), alternative)
    if not arm_ctrl.m > 0:
        return ci, None
    r_low, r_high = lin_score_interval_ratio(arm_chal, arm_ctrl, z, spread)
    return ci, _one_sided(float(r_low - 1.0), float(r_high - 1.0), alternative)


def compute_interval_difference(
    diff_cr: float,
    se_diff: float,
    alpha: float = 0.05,
    alternative: AlternativeHypothesis = AlternativeHypothesis.TWO_SIDED,
) -> Tuple[float, float]:
    r"""
    Computes the \((1 - \alpha)\) confidence interval for the difference between
    Variant and Control conversion rates.

    The interval is directional: one-sided tests return a bound at +/-inf on
    the unconstrained side, which correctly reflects the hypothesis being tested.
    Two-sided tests return a symmetric interval around the observed difference.

    Args:
        diff_cr:     Absolute difference in conversion rates
                     (\(p_{\text{chal}} - p_{\text{ctrl}}\)).
        se_diff:     Standard error of the difference (unpooled,
                     \(\varphi\)-adjusted).
        alpha:       Significance level (e.g. 0.05 for a 95% CI). Must match
                     the alpha used in run_synthesis (1 - confidence_level,
                     Šidák-adjusted for A/B/n).
        alternative: Direction of the hypothesis test. Controls whether the
                     interval is one- or two-sided.
                     GREATER: lower bound only,
                     \((d - z\,\mathrm{SE},\ +\infty)\).
                     LESS: upper bound only,
                     \((-\infty,\ d + z\,\mathrm{SE})\).
                     TWO_SIDED: symmetric,
                     \((d - z\,\mathrm{SE},\ d + z\,\mathrm{SE})\).

    A non-positive SE carries no usable uncertainty information (e.g. both
    arms at 0% or 100%), so the interval is returned fully unbounded rather
    than as a zero-width point that would imply certainty. Callers with the
    raw counts should use compute_newcombe_interval instead.
    """
    if se_diff <= 0:
        return (float("-inf"), float("inf"))

    if alternative == AlternativeHypothesis.GREATER:
        z = norm.ppf(1 - alpha)
        return (float(diff_cr - z * se_diff), float("inf"))

    elif alternative == AlternativeHypothesis.LESS:
        z = norm.ppf(1 - alpha)
        return (float("-inf"), float(diff_cr + z * se_diff))

    else:  # TWO_SIDED
        z = norm.ppf(1 - alpha / 2)
        moe = z * se_diff
        return (float(diff_cr - moe), float(diff_cr + moe))


def compute_newcombe_interval(
    ctrl_conv: int,
    ctrl_n: int,
    chal_conv: int,
    chal_n: int,
    alpha: float = 0.05,
    alternative: AlternativeHypothesis = AlternativeHypothesis.TWO_SIDED,
) -> Tuple[float, float]:
    r"""
    Newcombe hybrid score interval for \(p_{\text{chal}} - p_{\text{ctrl}}\),
    computed from counts. Well defined with zero counts and bounded to
    \([-1, 1]\), unlike the Wald interval. Does not apply a reduction_factor
    (\(\varphi\)).

    One-sided alternatives return a single bound at level \(1 - \alpha\) with the
    other side unbounded, matching compute_interval_difference.
    """
    level_alpha = alpha if alternative == AlternativeHypothesis.TWO_SIDED else 2 * alpha
    low, high = newcombe_diff_interval(chal_conv, chal_n, ctrl_conv, ctrl_n, level_alpha)
    low, high = float(max(low, -1.0)), float(min(high, 1.0))
    if alternative == AlternativeHypothesis.GREATER:
        return (low, float("inf"))
    if alternative == AlternativeHypothesis.LESS:
        return (float("-inf"), high)
    return (low, high)


def _one_sided(
    low: float, high: float, alternative: AlternativeHypothesis
) -> Tuple[float, float]:
    if alternative == AlternativeHypothesis.GREATER:
        return (low, float("inf"))
    if alternative == AlternativeHypothesis.LESS:
        return (float("-inf"), high)
    return (low, high)


def compute_relative_interval(
    mean_chal: float,
    mean_ctrl: float,
    var_chal: float,
    var_ctrl: float,
    cov: float = 0.0,
    alpha: float = 0.05,
    alternative: AlternativeHypothesis = AlternativeHypothesis.TWO_SIDED,
) -> Optional[Tuple[float, float]]:
    r"""
    Fieller confidence interval for the relative lift
    \(\mu_{\text{chal}} / \mu_{\text{ctrl}} - 1\) (Fieller 1954; derivation in
    docs/dev/derivations/relative-lift-intervals.md).

    Args:
        mean_chal:  Estimated challenger mean (a conversion rate, per-visitor
                    mean, or covariate-adjusted mean).
        mean_ctrl:  Estimated control mean, on the same scale.
        var_chal:   Variance of mean_chal (already scaled by \(\varphi\) when a
                    reduction_factor applies).
        var_ctrl:   Variance of mean_ctrl, scaled the same way.
        cov:        Covariance of the two estimates; 0 for independent arms,
                    nonzero for regression-adjusted means.
        alpha:      Significance level, the same (Šidák-adjusted) alpha the
                    test uses.
        alternative: GREATER returns (lower, inf), LESS (-inf, upper), each at
                    level \(1 - \alpha\); TWO_SIDED a two-sided interval.

    With independent arms the interval excludes 0 exactly when the unpooled
    z-test on the difference rejects at the same alpha, so it never
    contradicts `is_significant`.

    Returns:
        None when the relative lift is undefined (control mean 0) or the set
        degenerates to a single point (challenger mean 0 with zero variance,
        e.g. no conversions). (-inf, inf) when the control mean is not
        significantly different from 0, where Fieller's set is unbounded.
    """
    if mean_ctrl == 0:
        return None
    if mean_chal == 0 and var_chal == 0:
        return None
    two_sided = alternative == AlternativeHypothesis.TWO_SIDED
    z = float(norm.ppf(1 - alpha / 2)) if two_sided else float(norm.ppf(1 - alpha))
    ratio = fieller_interval(mean_chal, mean_ctrl, var_chal, var_ctrl, cov, z)
    if not ratio.bounded:
        return (float("-inf"), float("inf"))
    return _one_sided(ratio.low - 1.0, ratio.high - 1.0, alternative)


def compute_mover_relative_interval(
    ctrl_conv: int,
    ctrl_n: int,
    chal_conv: int,
    chal_n: int,
    alpha: float = 0.05,
    alternative: AlternativeHypothesis = AlternativeHypothesis.TWO_SIDED,
) -> Optional[Tuple[float, float]]:
    r"""
    Relative-lift interval \(p_{\text{chal}} / p_{\text{ctrl}} - 1\) from counts:
    MOVER on the log scale with each arm's Wilson limits (Zou & Donner 2008,
    section 3.1). Suited to small samples, and the relative counterpart of
    compute_newcombe_interval. Does not apply a reduction_factor
    (\(\varphi\)).

    One-sided alternatives return a single bound at level \(1 - \alpha\) with
    the other side unbounded, matching compute_newcombe_interval.

    Returns None when either arm has no conversions, where the construction
    is undefined.
    """
    two_sided = alternative == AlternativeHypothesis.TWO_SIDED
    level_alpha = alpha if two_sided else 2 * alpha
    ratio = mover_log_ratio_interval(chal_conv, chal_n, ctrl_conv, ctrl_n, level_alpha)
    if ratio is None:
        return None
    return _one_sided(ratio.low - 1.0, ratio.high - 1.0, alternative)


def _generate_ni_conclusion(
    is_non_inferior: bool,
    margin: float,
    lower_bound_diff: float,
    alpha: float,
) -> str:
    """
    Generates a stakeholder-friendly NI conclusion string.

    Args:
        is_non_inferior:  Whether the NI test passed.
        margin:           Non-inferiority margin as a proportion (e.g. 0.01).
        lower_bound_diff: One-sided lower bound of the difference.
        alpha:            Significance level used (e.g. 0.05).
    """
    confidence_pct = (1 - alpha) * 100

    if is_non_inferior:
        return (
            f"Non-inferiority established: We are {confidence_pct:.0f}% confident that the "
            f"challenger is not worse than the control by more than our accepted margin of "
            f"{margin:.2%}. The worst-case scenario is a difference of "
            f"{lower_bound_diff:+.2%}, allowing for a safe rollout."
        )
    return (
        f"Inconclusive / Too Risky: We cannot confidently guarantee that the challenger "
        f"performs within the acceptable margin of {margin:.2%}. The worst-case performance "
        f"could drop to {lower_bound_diff:+.2%}, which violates our safety threshold."
    )


def compute_non_inferiority(
    p_ctrl: float,
    p_chal: float,
    se_diff: float,
    margin: float,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    r"""
    Calculates Non-Inferiority (NI). Determines whether a challenger is
    not significantly worse than the control by more than a predefined margin.

    Hypothesis:

    \[
    \begin{aligned}
    H_0&: p_{\text{chal}} - p_{\text{ctrl}} \le -\text{margin}
        &&\text{(challenger is inferior)} \\
    H_1&: p_{\text{chal}} - p_{\text{ctrl}} > -\text{margin}
        &&\text{(challenger is non-inferior)}
    \end{aligned}
    \]

    Rejecting H0 (p_value <= alpha) means we have sufficient evidence that
    the challenger is within the acceptable performance margin.

    Args:
        p_ctrl:  Baseline conversion rate.
        p_chal:  Challenger conversion rate.
        se_diff: Standard error of the difference (unpooled,
                 \(\varphi\)-adjusted). Must match the SE used in run_synthesis.
        margin:  Non-inferiority margin as a proportion between 0 and 1
                 (e.g. 0.01 for a 1% margin). Raises ValueError otherwise.
        alpha:   Significance level (e.g. 0.05 for 95% confidence). Must
                 match the alpha used in run_synthesis (1 - confidence_level,
                 Šidák-adjusted for A/B/n).
    """
    if not (0 < margin < 1):
        raise ValueError(
            f"margin must be a proportion between 0 and 1 "
            f"(e.g. 0.01 for 1%), got {margin}."
        )

    if se_diff <= 0:
        return {
            "p_value": 1.0,
            "alpha": float(alpha),
            "lower_bound_diff": float(p_chal - p_ctrl),
            "is_non_inferior": False,
            "margin_used": margin,
            "conclusion": "Invalid data: standard error is zero or negative.",
        }

    diff = p_chal - p_ctrl

    # Z-statistic: shift the observed difference by the margin so that
    # the null boundary sits at zero.
    z_stat_ni = (diff + margin) / se_diff

    # One-sided p-value: probability of observing this Z or larger under H0.
    p_value_ni = float(norm.sf(z_stat_ni))

    # One-sided lower bound: worst-case scenario for the difference.
    # If this stays above -margin, we can reject inferiority.
    z_crit_ni = norm.ppf(1 - alpha)
    lower_bound_diff = float(diff - z_crit_ni * se_diff)

    is_ni = bool(p_value_ni <= alpha)

    return {
        "p_value": p_value_ni,
        "alpha": float(alpha),
        "lower_bound_diff": lower_bound_diff,
        "is_non_inferior": is_ni,
        "margin_used": margin,
        "conclusion": _generate_ni_conclusion(is_ni, margin, lower_bound_diff, alpha),
    }
