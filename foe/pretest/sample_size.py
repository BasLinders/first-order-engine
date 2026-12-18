"""Fixed-horizon sample size for binomial, continuous and revenue-per-visitor KPIs."""

from typing import Dict, Any

from foe.stats.distributions import norm
from foe.core.models import AlternativeHypothesis, AnalysisUnit, VarianceScaling
from foe.pretest.conclusions import generate_sample_size_conclusion
from foe.pretest.core import (
    compound_per_visitor_moments,
    get_z_alpha,
    _sample_size_per_variant,
)


def _invalid_levels() -> Dict[str, Any]:
    """Result for alpha or power outside (0, 1): no finite sample size reaches them."""
    return {"n_per_variant": 0, "total_n": 0,
            "conclusion": "Invalid inputs: alpha and power must lie strictly between 0 and 1."}


def calculate_fixed_sample_size(
    baseline_cr: float,
    mde_relative: float,
    num_variants: int,
    alpha: float = 0.05,
    power: float = 0.80,
    alternative: AlternativeHypothesis = AlternativeHypothesis.TWO_SIDED,
) -> Dict[str, Any]:
    """Required sample size per variant for a binomial KPI.

    Sized for the unpooled Wald z-test (a normal approximation of
    ``FrequentistEngine.run_synthesis``'s score test, roadmap C1.10),
    whose critical value sits on the unpooled SE, so both the alpha and
    the power term use the H1 summed variance ``p1*q1 + p2*q2``. Exact
    inverse of ``calculate_power_binomial`` for the same inputs.

    Invalid inputs (the result has n_per_variant 0 and says so): a baseline
    or MDE not above 0, a target rate baseline_cr * (1 + mde_relative)
    above 1, or alpha or power outside (0, 1).
    """
    if baseline_cr <= 0 or mde_relative <= 0:
        return {"n_per_variant": 0, "total_n": 0, "conclusion": "Invalid inputs."}
    if baseline_cr * (1 + mde_relative) > 1:
        return {"n_per_variant": 0, "total_n": 0, "conclusion": (
            "Invalid inputs: the target rate baseline_cr * (1 + mde_relative) is above 1."
        )}
    if not (0 < alpha < 1 and 0 < power < 1):
        return _invalid_levels()

    p1 = baseline_cr
    p2 = baseline_cr * (1 + mde_relative)
    var_sum = p1 * (1 - p1) + p2 * (1 - p2)

    z_alpha = get_z_alpha(num_variants, alpha, alternative)
    z_beta = norm.ppf(power)

    n_per_variant = _sample_size_per_variant(
        mde_absolute=p2 - p1,
        var_null_sum=var_sum,
        var_alt_sum=var_sum,
        z_alpha=z_alpha,
        z_power=z_beta,
    )

    return {
        "n_per_variant": n_per_variant,
        "total_n": n_per_variant * num_variants,
        "mde_relative_used": mde_relative,
        "power_used": power,
        "alpha_used": alpha,
        "conclusion": generate_sample_size_conclusion(
            n_per_variant=n_per_variant,
            num_variants=num_variants,
            mde_relative=mde_relative,
            power=power,
            alpha=alpha,
        ),
    }


def calculate_fixed_sample_size_continuous(
    mean: float,
    variance: float,
    mde_relative: float,
    num_variants: int,
    alpha: float = 0.05,
    power: float = 0.80,
    alternative: AlternativeHypothesis = AlternativeHypothesis.TWO_SIDED,
    variance_scaling: VarianceScaling = VarianceScaling.EQUAL,
    unit: AnalysisUnit = AnalysisUnit.PER_TRANSACTION,
) -> Dict[str, Any]:
    r"""Required sample size per variant for a continuous KPI.

    Under CV-constant scaling the treatment variance grows as
    \(\sigma^2 (1 + m)^2\), with \(\sigma^2\) = `variance` and
    \(m\) = `mde_relative`; under equal variance both groups share
    `variance`. Sized for an unpooled z-test of means, so the critical value uses the same summed variance
    ``variance + var_treat`` as the power term. This method is the exact
    inverse of ``calculate_power_continuous`` for the same inputs.
    """
    if mean <= 0 or variance <= 0 or mde_relative <= 0:
        return {"n_per_variant": 0, "total_n": 0, "conclusion": "Invalid inputs."}
    if not (0 < alpha < 1 and 0 < power < 1):
        return _invalid_levels()

    mde_absolute = mean * mde_relative
    if variance_scaling == VarianceScaling.CV_CONSTANT:
        var_treat = variance * (1 + mde_relative) ** 2
    else:
        var_treat = variance

    z_alpha = get_z_alpha(num_variants, alpha, alternative)
    z_beta = norm.ppf(power)

    n_per_variant = _sample_size_per_variant(
        mde_absolute=mde_absolute,
        var_null_sum=variance + var_treat,
        var_alt_sum=variance + var_treat,
        z_alpha=z_alpha,
        z_power=z_beta,
    )

    unit_noun = "visitors" if unit == AnalysisUnit.PER_VISITOR else "transactions"
    return {
        "n_per_variant": n_per_variant,
        "total_n": n_per_variant * num_variants,
        "mde_relative_used": mde_relative,
        "power_used": power,
        "alpha_used": alpha,
        "unit": unit.value,
        "variance_scaling": variance_scaling.value,
        "conclusion": generate_sample_size_conclusion(
            n_per_variant=n_per_variant,
            num_variants=num_variants,
            mde_relative=mde_relative,
            power=power,
            alpha=alpha,
            unit_noun=unit_noun,
        ),
    }


def calculate_fixed_sample_size_rpv(
    conversion_rate: float,
    txn_mean: float,
    txn_variance: float,
    mde_relative: float,
    num_variants: int,
    alpha: float = 0.05,
    power: float = 0.80,
    alternative: AlternativeHypothesis = AlternativeHypothesis.TWO_SIDED,
    variance_scaling: VarianceScaling = VarianceScaling.EQUAL,
) -> Dict[str, Any]:
    """Required sample size per variant (in visitors) for revenue-per-visitor (RPV).

    See ``calculate_mde_table_rpv`` for why RPV needs the compound
    (Bernoulli x spend) moments rather than the buyer-only spend
    mean/variance. `mde_relative` is the relative lift in RPV itself
    (mean = conversion_rate * txn_mean), not in the underlying spend or
    conversion rate individually.
    """
    if (
        not (0 < conversion_rate <= 1)
        or txn_mean <= 0
        or txn_variance <= 0
        or mde_relative <= 0
    ):
        return {
            "n_per_variant": 0,
            "total_n": 0,
            "conclusion": (
                "Invalid inputs (need 0 < conversion rate <= 1, "
                "transaction mean/variance > 0, mde_relative > 0)."
            ),
        }

    mean, variance = compound_per_visitor_moments(txn_mean, txn_variance, conversion_rate)
    return calculate_fixed_sample_size_continuous(
        mean=mean,
        variance=variance,
        mde_relative=mde_relative,
        num_variants=num_variants,
        alpha=alpha,
        power=power,
        alternative=alternative,
        variance_scaling=variance_scaling,
        unit=AnalysisUnit.PER_VISITOR,
    )
