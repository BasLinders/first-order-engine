"""
FrequentistEngine: the public facade over the frequentist modules, and
run_synthesis, the high-level entry point.
"""

from typing import List

from foe.core.models import ExperimentInput, FrequentistResult
from foe.frequentist.confidence import (
    compute_interval_difference,
    compute_newcombe_interval,
)
from foe.frequentist.inference import apply_sidak, run_ztest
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

    Edge cases:
      * Control rate 0: uplift is None (relative lift undefined); the
        conclusion's direction comes from the absolute difference.
      * Both arms at 0% or 100% (unpooled SE = 0): the test falls back to
        the pooled SE (the textbook SE under H0, still φ-scaled) and the
        interval to Newcombe's score interval (no φ), and `warning` is set.
        Identical degenerate arms then give p = 1; opposite ones (0% vs
        100%) are correctly significant instead of reported as flat.
    """
    labels = data.labels or [f"Variant {i}" for i in range(len(data.visitors))]
    c_ctrl = data.conversions[0]
    n_ctrl = data.visitors[0]
    p_ctrl = c_ctrl / n_ctrl
    alpha = apply_sidak(1.0 - data.confidence_level, len(data.visitors))
    phi = data.reduction_factor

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
        if se_diff > 0:
            p_value = run_ztest(diff, se_diff, data.alternative)
            ci = compute_interval_difference(diff, se_diff, alpha, data.alternative)
        else:
            p_pool = (c_ctrl + c_chal) / (n_ctrl + n_chal)
            se_pooled = (
                p_pool * (1 - p_pool) * phi * (1 / n_ctrl + 1 / n_chal)
            ) ** 0.5
            p_value = run_ztest(diff, se_pooled, data.alternative)
            ci = compute_newcombe_interval(
                c_ctrl, n_ctrl, c_chal, n_chal, alpha, data.alternative
            )
            warning = (
                "Both arms converted at 0% or 100%, so the unpooled standard "
                "error is zero. The p-value uses the pooled standard error and "
                "the interval is Newcombe's score interval. Counts this extreme "
                "are better analysed with an exact test (Boschloo)."
            )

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
                conclusion=conclusion,
                warning=warning,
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

    generate_conclusion_statement = staticmethod(
        _conclusions.generate_conclusion_statement)

    # ------------------------------------------------------------------ #
    #  Variance reduction: user-level (CUPED / Lin) and aggregate (φ)
    # ------------------------------------------------------------------ #

    apply_cuped = staticmethod(_adjustment.apply_cuped)
    run_lin_adjustment = staticmethod(_adjustment.run_lin_adjustment)
    calculate_aggregate_variance_factor = staticmethod(
        _adjustment.calculate_aggregate_variance_factor)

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
    calculate_false_positive_risk = staticmethod(
        _decision_risk.calculate_false_positive_risk)
    calculate_false_negative_discovery_rate = staticmethod(
        _decision_risk.calculate_false_negative_discovery_rate)
    assess_decision_risk = staticmethod(_decision_risk.assess_decision_risk)
    assess_result_risk = staticmethod(_decision_risk.assess_result_risk)

    # ------------------------------------------------------------------ #
    #  Monetary impact (deterministic)
    # ------------------------------------------------------------------ #

    estimate_monetary_impact = staticmethod(_monetary.estimate_monetary_impact)
    estimate_monetary_impact_per_variant = staticmethod(
        _monetary.estimate_monetary_impact_per_variant)
    generate_monetary_conclusion = staticmethod(_monetary.generate_monetary_conclusion)

    # ------------------------------------------------------------------ #
    #  Orchestration
    # ------------------------------------------------------------------ #

    run_synthesis = staticmethod(run_synthesis)
