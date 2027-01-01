"""Power for binomial, continuous and revenue-per-visitor KPIs."""

from typing import Dict, Any

from foe.core.models import AlternativeHypothesis, AnalysisUnit, Correction, VarianceScaling
from foe.pretest.conclusions import generate_power_conclusion
from foe.pretest.core import (
    compound_per_visitor_moments,
    get_z_alpha,
    _power_two_sample,
)


def calculate_power_binomial(
    baseline_cr: float,
    expected_lift: float,
    n_per_variant: int,
    num_variants: int,
    alpha: float = 0.05,
    target_power: float = 0.80,
    alternative: AlternativeHypothesis = AlternativeHypothesis.TWO_SIDED,
) -> Dict[str, Any]:
    r"""Probability of detecting a relative `expected_lift` for a binomial KPI.

    Targets the unpooled Wald z-test, a normal approximation of
    ``FrequentistEngine.run_synthesis``'s score test (roadmap C1.10):
    the rejection threshold is \(z_\alpha \sqrt{(p_1 q_1 + p_2 q_2) / n}\),
    so the critical value uses the H1 summed variance, not \(2 p_1 q_1\).
    A baseline of 1 or more leaves no room for a lift: invalid, power 0.
    """
    if baseline_cr <= 0 or baseline_cr >= 1 or expected_lift <= 0 or n_per_variant <= 0:
        return {"power": 0.0, "conclusion": "Invalid inputs."}

    p1 = baseline_cr
    p2 = min(baseline_cr * (1 + expected_lift), 1.0)
    z_alpha = get_z_alpha(num_variants, alpha, alternative)
    var_sum = p1 * (1 - p1) + p2 * (1 - p2)

    power = _power_two_sample(
        delta=p2 - p1,
        var_null_sum=var_sum,
        var_alt_sum=var_sum,
        n_per_variant=n_per_variant,
        z_alpha=z_alpha,
        alternative=alternative,
    )
    power = float(min(max(power, 0.0), 1.0))

    return {
        "power": power,
        "target_power": target_power,
        "is_powered": bool(power >= target_power),
        "conclusion": generate_power_conclusion(
            power, target_power, expected_lift, "conversion rate"
        ),
    }


def calculate_power_continuous(
    mean: float,
    variance: float,
    expected_lift: float,
    n_per_variant: int,
    num_variants: int,
    alpha: float = 0.05,
    target_power: float = 0.80,
    alternative: AlternativeHypothesis = AlternativeHypothesis.TWO_SIDED,
    variance_scaling: VarianceScaling = VarianceScaling.EQUAL,
    unit: AnalysisUnit = AnalysisUnit.PER_TRANSACTION,
) -> Dict[str, Any]:
    """Probability of detecting a relative `expected_lift` for a continuous KPI.

    Targets an unpooled z-test of means: both
    the critical value and the spread of the statistic use the summed
    variance ``variance + var_treat``, so CV-constant scaling (larger
    treatment variance) raises the threshold too. Exact inverse of
    ``calculate_fixed_sample_size_continuous``.
    """
    if mean <= 0 or variance <= 0 or expected_lift <= 0 or n_per_variant <= 0:
        return {"power": 0.0, "conclusion": "Invalid inputs."}

    delta = mean * expected_lift
    if variance_scaling == VarianceScaling.CV_CONSTANT:
        var_treat = variance * (1 + expected_lift) ** 2
    else:
        var_treat = variance

    # The continuous engine compares means at Bonferroni's level (multiplicity.md, section 4).
    z_alpha = get_z_alpha(num_variants, alpha, alternative,
                          correction=Correction.BONFERRONI)
    power = _power_two_sample(
        delta=delta,
        var_null_sum=variance + var_treat,
        var_alt_sum=variance + var_treat,
        n_per_variant=n_per_variant,
        z_alpha=z_alpha,
        alternative=alternative,
    )
    power = float(min(max(power, 0.0), 1.0))

    unit_noun = "revenue per visitor" if unit == AnalysisUnit.PER_VISITOR else "order value"
    return {
        "power": power,
        "target_power": target_power,
        "is_powered": bool(power >= target_power),
        "unit": unit.value,
        "variance_scaling": variance_scaling.value,
        "conclusion": generate_power_conclusion(
            power, target_power, expected_lift, unit_noun
        ),
    }


def calculate_power_rpv(
    conversion_rate: float,
    txn_mean: float,
    txn_variance: float,
    expected_lift: float,
    n_per_variant: int,
    num_variants: int,
    alpha: float = 0.05,
    target_power: float = 0.80,
    alternative: AlternativeHypothesis = AlternativeHypothesis.TWO_SIDED,
    variance_scaling: VarianceScaling = VarianceScaling.EQUAL,
) -> Dict[str, Any]:
    """Probability of detecting a relative `expected_lift` in RPV.

    `expected_lift` applies to RPV itself (mean = conversion_rate *
    txn_mean), not to conversion rate or transaction value individually.
    See ``calculate_mde_table_rpv`` for why the compound moments matter.
    """
    if (
        not (0 < conversion_rate <= 1)
        or txn_mean <= 0
        or txn_variance <= 0
        or expected_lift <= 0
        or n_per_variant <= 0
    ):
        return {"power": 0.0, "conclusion": "Invalid inputs."}

    mean, variance = compound_per_visitor_moments(
        txn_mean, txn_variance, conversion_rate)
    return calculate_power_continuous(
        mean=mean,
        variance=variance,
        expected_lift=expected_lift,
        n_per_variant=n_per_variant,
        num_variants=num_variants,
        alpha=alpha,
        target_power=target_power,
        alternative=alternative,
        variance_scaling=variance_scaling,
        unit=AnalysisUnit.PER_VISITOR,
    )
