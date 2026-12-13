"""
FrequentistEngine: the public facade over the frequentist modules, and
run_synthesis, the high-level entry point.
"""

from typing import List

from foe.core.models import ExperimentInput, FrequentistResult, RiskFlag
from foe.frequentist.confidence import (
    RELATIVE_CI_FIELLER,
    RELATIVE_CI_MOVER,
    compute_interval_difference,
    compute_mover_relative_interval,
    compute_newcombe_interval,
    compute_relative_interval,
)
from foe.frequentist.inference import apply_sidak, run_ztest
from foe.frequentist.flags import is_sparse, relative_interval_flags
from foe.core.settings_echo import experiment_settings, peeking_flags
from foe.frequentist.conclusions import generate_conclusion_statement
from foe.frequentist import adjustment as _adjustment
from foe.frequentist import conclusions as _conclusions
from foe.frequentist import decision_risk as _decision_risk
from foe.frequentist import inference as _inference
from foe.frequentist import monetary as _monetary
from foe.frequentist import power as _power


def run_synthesis(data: ExperimentInput) -> List[FrequentistResult]:
    r"""
    High-level entry point: takes a validated ExperimentInput and returns a
    FrequentistResult per challenger vs control.

    If a reduction_factor \(\varphi\) is set on ExperimentInput — from
    calculate_aggregate_variance_factor, a CUPED variance ratio, or
    elsewhere — it scales the variance of the (unpooled) difference before
    the square root:

    \[
    \mathrm{SE} = \sqrt{\varphi \left(
        \frac{p_{\text{ctrl}}(1 - p_{\text{ctrl}})}{n_{\text{ctrl}}}
        + \frac{p_{\text{chal}}(1 - p_{\text{chal}})}{n_{\text{chal}}}
    \right)}
    \]

    so SE is multiplied by \(\sqrt{\varphi}\), not \(\varphi\) directly.

    ci_relative is Fieller's interval for the relative lift (Fieller 1954),
    using the same φ-scaled arm variances and alpha, so it excludes 0 exactly
    when the result is significant.

    Edge cases:
      * Control rate 0: uplift and ci_relative are None (relative lift
        undefined); the conclusion's direction comes from the absolute
        difference.
      * Challenger rate 0 (control > 0): ci_relative is None, since Fieller's
        set collapses to a point at -100%.
      * Control rate too imprecise to bound a ratio: ci_relative is
        (-inf, inf). Neither case sets `warning`; risk_flags gets
        relative_interval_undefined or relative_interval_unbounded.
      * Both arms at 0% or 100% (unpooled SE = 0): the test falls back to
        the pooled SE (the textbook SE under H0, still φ-scaled) and the
        interval to Newcombe's score interval (no φ), and `warning` is set.
        Identical degenerate arms then give p = 1; opposite ones (0% vs
        100%) are correctly significant instead of reported as flat.
        ci_relative then uses MOVER with Wilson limits (no φ), the relative
        counterpart of Newcombe's interval. risk_flags gets
        insufficient_variance.
      * Fewer than 5 conversions or 5 non-conversions in either arm:
        risk_flags gets sparse_conversions (normal approximation suspect;
        BoschlooEngine is exact).
      * data.look_id set: risk_flags gets fixed_horizon_peeking (a
        fixed-horizon test analysed more than once).

    analysis_settings echoes alpha (before and after Šidák), the
    alternative, φ, input_hash and look_id.
    """
    labels = data.labels or [f"Variant {i}" for i in range(len(data.visitors))]
    c_ctrl = data.conversions[0]
    n_ctrl = data.visitors[0]
    p_ctrl = c_ctrl / n_ctrl
    alpha = apply_sidak(1.0 - data.confidence_level, len(data.visitors))
    phi = data.reduction_factor
    settings = experiment_settings(data, alpha, reduction_factor=phi)

    results = []
    for i in range(1, len(data.visitors)):
        c_chal = data.conversions[i]
        n_chal = data.visitors[i]
        p_chal = c_chal / n_chal
        diff = p_chal - p_ctrl
        uplift = diff / p_ctrl if p_ctrl != 0 else None

        se_diff = (
            p_ctrl * (1 - p_ctrl) * phi / n_ctrl
            + p_chal * (1 - p_chal) * phi / n_chal
        ) ** 0.5

        warning = None
        flags = []
        if is_sparse(c_ctrl, n_ctrl) or is_sparse(c_chal, n_chal):
            flags.append(RiskFlag.SPARSE_CONVERSIONS)
        if se_diff > 0:
            p_value = run_ztest(diff, se_diff, data.alternative)
            ci = compute_interval_difference(diff, se_diff, alpha, data.alternative)
            ci_rel = compute_relative_interval(
                p_chal,
                p_ctrl,
                p_chal * (1 - p_chal) * phi / n_chal,
                p_ctrl * (1 - p_ctrl) * phi / n_ctrl,
                alpha=alpha,
                alternative=data.alternative,
            )
            rel_method = RELATIVE_CI_FIELLER
        else:
            p_pool = (c_ctrl + c_chal) / (n_ctrl + n_chal)
            se_pooled = (
                p_pool * (1 - p_pool) * phi * (1 / n_ctrl + 1 / n_chal)
            ) ** 0.5
            p_value = run_ztest(diff, se_pooled, data.alternative)
            ci = compute_newcombe_interval(
                c_ctrl, n_ctrl, c_chal, n_chal, alpha, data.alternative
            )
            ci_rel = compute_mover_relative_interval(
                c_ctrl, n_ctrl, c_chal, n_chal, alpha, data.alternative
            )
            rel_method = RELATIVE_CI_MOVER
            warning = (
                "Both arms converted at 0% or 100%, so the unpooled standard "
                "error is zero. The p-value uses the pooled standard error and "
                "the interval is Newcombe's score interval. Counts this extreme "
                "are better analysed with an exact test (Boschloo)."
            )
            flags.append(RiskFlag.INSUFFICIENT_VARIANCE)
        flags += relative_interval_flags(uplift, ci_rel)
        flags += peeking_flags(data.look_id)

        is_sig = bool(p_value < alpha)
        conclusion = generate_conclusion_statement(
            labels[i], is_sig, uplift, absolute_diff=diff
        )

        results.append(
            FrequentistResult(
                variant_label=labels[i],
                control_label=labels[0],
                conversion_rate=p_chal,
                standard_error=se_diff,
                p_value=p_value,
                uplift=uplift,
                is_significant=is_sig,
                ci_diff=ci,
                ci_relative=ci_rel,
                ci_relative_method=rel_method if ci_rel is not None else None,
                conclusion=conclusion,
                warning=warning,
                risk_flags=flags,
                analysis_settings=settings,
            )
        )

    return results


class FrequentistEngine:
    """
    FOE Frequentist Engine: Variance Reduction (CUPED/Lin/Aggregate),
    Robust OLS Inference, High-Performance Bootstrapping, and Bayesian
    decision-risk (false-positive / false-negative) reporting.
    Stateless design optimized for Cloud Functions.
    """

    # ------------------------------------------------------------------ #
    #  Conclusions
    # ------------------------------------------------------------------ #

    generate_conclusion_statement = staticmethod(_conclusions.generate_conclusion_statement)

    # ------------------------------------------------------------------ #
    #  Variance reduction: user-level (CUPED / Lin) and aggregate (φ)
    # ------------------------------------------------------------------ #

    apply_cuped = staticmethod(_adjustment.apply_cuped)
    run_lin_adjustment = staticmethod(_adjustment.run_lin_adjustment)
    calculate_aggregate_variance_factor = staticmethod(_adjustment.calculate_aggregate_variance_factor)

    # ------------------------------------------------------------------ #
    #  Inference primitives
    # ------------------------------------------------------------------ #

    run_ztest = staticmethod(_inference.run_ztest)

    # ------------------------------------------------------------------ #
    #  Power at a pre-specified effect (MDE)
    # ------------------------------------------------------------------ #

    _alternative_rate = staticmethod(_power._alternative_rate)
    calculate_analytical_power = staticmethod(_power.calculate_analytical_power)
    run_vectorized_bootstrap_power = staticmethod(_power.run_vectorized_bootstrap_power)

    # ------------------------------------------------------------------ #
    #  Decision risk: false-positive / false-negative
    # ------------------------------------------------------------------ #

    resolve_prior_probability = staticmethod(_decision_risk.resolve_prior_probability)
    calculate_false_positive_risk = staticmethod(_decision_risk.calculate_false_positive_risk)
    calculate_false_negative_discovery_rate = staticmethod(_decision_risk.calculate_false_negative_discovery_rate)
    assess_decision_risk = staticmethod(_decision_risk.assess_decision_risk)
    assess_result_risk = staticmethod(_decision_risk.assess_result_risk)

    # ------------------------------------------------------------------ #
    #  Monetary impact (deterministic)
    # ------------------------------------------------------------------ #

    estimate_monetary_impact = staticmethod(_monetary.estimate_monetary_impact)
    estimate_monetary_impact_per_variant = staticmethod(_monetary.estimate_monetary_impact_per_variant)
    generate_monetary_conclusion = staticmethod(_monetary.generate_monetary_conclusion)

    # ------------------------------------------------------------------ #
    #  Orchestration
    # ------------------------------------------------------------------ #

    run_synthesis = staticmethod(run_synthesis)
