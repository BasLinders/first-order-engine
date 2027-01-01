"""
FrequentistEngine: the public facade over the frequentist modules, and
run_synthesis, the high-level entry point.
"""

from typing import List

from foe.core.models import ExperimentInput, FrequentistResult, RiskFlag
from foe.frequentist.confidence import RELATIVE_CI_SCAS, compute_score_intervals
from foe.frequentist.inference import apply_dunnett, p_value_from_z
from foe.stats.score import two_sample_score_z
from foe.frequentist.flags import is_sparse, relative_interval_flags
from foe.core.settings_echo import experiment_settings, peeking_flags
from foe.frequentist.conclusions import generate_conclusion_statement
from foe.frequentist import adjustment as _adjustment
from foe.frequentist import conclusions as _conclusions
from foe.frequentist import decision_risk as _decision_risk
from foe.frequentist import inference as _inference
from foe.frequentist import ml_adjustment as _ml_adjustment
from foe.frequentist import monetary as _monetary
from foe.frequentist import power as _power


def run_synthesis(data: ExperimentInput) -> List[FrequentistResult]:
    r"""
    High-level entry point: takes a validated ExperimentInput and returns a
    FrequentistResult per challenger vs control.

    The test is the skewness-corrected score test of Laud (2017), eq. (3),
    on the difference of rates (foe.stats.score.two_sample_score_z; roadmap
    C1.10, derivation in docs/dev/derivations/fixed-horizon-score.md). It
    standardizes by the variance under the null (pooled rate, with Laud's
    N/(N - 1)) and corrects for the skewness that unequal arms give the
    difference, so both directions keep alpha with unequal arms.

    ci_diff and ci_relative are the intervals that invert the same statistic
    (Laud 2017, Appendix A.1 for the difference, A.2 for the ratio, minus 1
    for the relative lift), at the same alpha and direction. They exclude 0
    exactly when the result is significant.

    If a reduction_factor \(\varphi\) is set on ExperimentInput, for example
    from calculate_aggregate_variance_factor, the statistic's variance is
    multiplied by \(\varphi\) and its third moment by \(\varphi^{3/2}\),
    keeping the standardized skewness (FOE's choice; the source has no such
    factor). A \(\varphi\) below 1 is valid only when the variance of the
    tested difference of counts really is smaller. A CUPED variance ratio is
    not: the counts are not adjusted, so the test then exceeds alpha (16% at
    a nominal 5% with a pre-period correlation of 0.7;
    docs/dev/design/calibration-gate.md, section 9.3). Use
    run_lin_adjustment on user-level data to adjust for a pre-period
    covariate. standard_error is the unpooled
    standard error of the difference,

    \[
    \mathrm{SE} = \sqrt{\varphi \left(
        \frac{p_{\text{ctrl}}(1 - p_{\text{ctrl}})}{n_{\text{ctrl}}}
        + \frac{p_{\text{chal}}(1 - p_{\text{chal}})}{n_{\text{chal}}}
    \right)},
    \]

    reported as a description of the estimate; the test does not divide by it.

    Edge cases:
      * Control rate 0: uplift and ci_relative are None (relative lift
        undefined); the conclusion's direction comes from the absolute
        difference.
      * Challenger rate 0 (control > 0): ci_relative has the lower limit
        -100%.
      * Both arms at 0% or 100%: the pooled rate is 0 or 1, the score is 0
        and p = 1; opposite arms (0% vs 100%) are significant. The
        intervals stay defined. `warning` is set and risk_flags gets
        insufficient_variance.
      * Fewer than 5 conversions or 5 non-conversions in either arm:
        risk_flags gets sparse_conversions (the tails can swing around
        alpha; BoschlooEngine is exact).
      * data.look_id set: risk_flags gets fixed_horizon_peeking (a
        fixed-horizon test analysed more than once).

    analysis_settings echoes alpha (before and after Dunnett's correction), the
    alternative, φ, input_hash and look_id.
    """
    labels = data.labels or [f"Variant {i}" for i in range(len(data.visitors))]
    c_ctrl = data.conversions[0]
    n_ctrl = data.visitors[0]
    p_ctrl = c_ctrl / n_ctrl
    alpha = apply_dunnett(1.0 - data.confidence_level, data.visitors, data.alternative)
    phi = data.reduction_factor
    settings = experiment_settings(data, alpha, dunnett=True, reduction_factor=phi)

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
        z_score = float(two_sample_score_z(c_chal, n_chal, c_ctrl, n_ctrl, phi))
        p_value = p_value_from_z(z_score, data.alternative)
        ci, ci_rel = compute_score_intervals(
            c_ctrl, n_ctrl, c_chal, n_chal, alpha, data.alternative, phi
        )
        if se_diff == 0:
            warning = (
                "Both arms converted at 0% or 100%. The score test and its "
                "intervals still apply, but counts this extreme are better "
                "analysed with an exact test (Boschloo)."
            )
            flags.append(RiskFlag.INSUFFICIENT_VARIANCE)
        flags += relative_interval_flags(uplift, ci_rel)
        flags += peeking_flags(data.look_id)

        is_sig = bool(p_value < alpha)
        conclusion = generate_conclusion_statement(
            labels[i], is_sig, uplift, absolute_diff=diff, ci_diff=ci, alpha=alpha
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
                ci_relative_method=RELATIVE_CI_SCAS if ci_rel is not None else None,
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
    run_ml_adjustment = staticmethod(_ml_adjustment.run_ml_adjustment)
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
