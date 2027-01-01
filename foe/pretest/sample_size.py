"""Fixed-horizon sample size for binomial, continuous and revenue-per-visitor KPIs."""

import math
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

from foe.stats.distributions import norm
from foe.core.models import AlternativeHypothesis, AnalysisUnit, Correction, VarianceScaling
from foe.pretest.conclusions import (
    generate_allocated_sample_size_conclusion,
    generate_sample_size_conclusion,
    generate_tail_sample_size_conclusion,
)
from foe.pretest.core import (
    compound_per_visitor_moments,
    get_z_alpha,
    skewness_growth_ratio,
    sample_skewness,
    _sample_size_per_variant,
)

_INVALID_ALLOCATION = (
    "Invalid inputs: allocation must be one positive, finite ratio "
    "(challenger : control) or one per challenger."
)


def _challenger_size(ratio: float, n_control: int) -> int:
    """Challenger units for a control size: ratio * n_control rounded up, without
    a spurious extra unit from floating-point noise (0.3 * 10 is not 3 in float64)."""
    return int(math.ceil(round(ratio * n_control, 9)))


def _allocation_ratios(
    allocation: Union[float, Sequence[float]], num_variants: int
) -> Optional[List[float]]:
    """Challenger : control ratios, one per challenger, or None if invalid."""
    challengers = num_variants - 1
    if challengers < 1:
        return None
    try:
        values = np.atleast_1d(np.asarray(allocation, dtype=float))
    except (TypeError, ValueError):
        return None
    if values.ndim != 1 or values.size not in (1, challengers):
        return None
    if not np.all(np.isfinite(values)) or np.any(values <= 0):
        return None
    if values.size == 1:
        values = np.repeat(values, challengers)
    return [float(v) for v in values]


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
    allocation: Union[float, Sequence[float]] = 1.0,
) -> Dict[str, Any]:
    r"""Required sample size per variant for a continuous KPI.

    Under CV-constant scaling the treatment variance grows as
    \(\sigma^2 (1 + m)^2\), with \(\sigma^2\) = `variance` and
    \(m\) = `mde_relative`; under equal variance both groups share
    `variance`. Sized for an unpooled z-test of means, so the critical value uses the same summed variance
    ``variance + var_treat`` as the power term. With equal arms this method is the exact
    inverse of ``calculate_power_continuous`` for the same inputs.

    `allocation` is each challenger's size relative to the control
    (challenger : control units): one value for every challenger, or one per
    challenger. With a ratio \(k_j\) the summed variance is
    \(\sigma^2 + \sigma_t^2 / k_j\) per control unit, the control size is the
    largest over the challengers and challenger j gets \(\lceil k_j n_x \rceil\).
    The default 1 gives the equal-arm result unchanged. `n_per_variant` is the
    control's size; `n_control` and `n_per_challenger` give every arm.
    """
    if mean <= 0 or variance <= 0 or mde_relative <= 0:
        return {"n_per_variant": 0, "total_n": 0, "conclusion": "Invalid inputs."}
    if not (0 < alpha < 1 and 0 < power < 1):
        return _invalid_levels()
    ratios = _allocation_ratios(allocation, num_variants)
    if ratios is None:
        return {"n_per_variant": 0, "total_n": 0, "conclusion": _INVALID_ALLOCATION}

    mde_absolute = mean * mde_relative
    if variance_scaling == VarianceScaling.CV_CONSTANT:
        var_treat = variance * (1 + mde_relative) ** 2
    else:
        var_treat = variance

    # The continuous engine compares means at Bonferroni's level (multiplicity.md, section 4).
    z_alpha = get_z_alpha(num_variants, alpha, alternative,
                          correction=Correction.BONFERRONI)
    z_beta = norm.ppf(power)

    n_control = max(
        _sample_size_per_variant(
            mde_absolute=mde_absolute,
            var_null_sum=variance + var_treat / k,
            var_alt_sum=variance + var_treat / k,
            z_alpha=z_alpha,
            z_power=z_beta,
        )
        for k in ratios
    )
    n_challengers = [_challenger_size(k, n_control) for k in ratios]
    total_n = n_control + sum(n_challengers)

    unit_noun = "visitors" if unit == AnalysisUnit.PER_VISITOR else "transactions"
    if all(k == 1.0 for k in ratios):
        conclusion = generate_sample_size_conclusion(
            n_per_variant=n_control,
            num_variants=num_variants,
            mde_relative=mde_relative,
            power=power,
            alpha=alpha,
            unit_noun=unit_noun,
        )
    else:
        conclusion = generate_allocated_sample_size_conclusion(
            n_control=n_control,
            n_per_challenger=n_challengers,
            mde_relative=mde_relative,
            power=power,
            alpha=alpha,
            unit_noun=unit_noun,
        )
    return {
        "n_per_variant": n_control,
        "n_control": n_control,
        "n_per_challenger": n_challengers,
        "allocation": ratios,
        "total_n": total_n,
        "mde_relative_used": mde_relative,
        "power_used": power,
        "alpha_used": alpha,
        "unit": unit.value,
        "variance_scaling": variance_scaling.value,
        "conclusion": conclusion,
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

    mean, variance = compound_per_visitor_moments(
        txn_mean, txn_variance, conversion_rate)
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


def calculate_tail_sample_size(
    num_variants: int,
    allocation: Union[float, Sequence[float]],
    skewness: Optional[float] = None,
    history: Optional[Sequence[float]] = None,
    alpha: float = 0.05,
    alternative: AlternativeHypothesis = AlternativeHypothesis.TWO_SIDED,
    tail_tolerance: float = 0.2,
    unit: AnalysisUnit = AnalysisUnit.PER_TRANSACTION,
    power_plan: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    r"""Smallest sample at which each tail of Welch's test of means stays near its level.

    For a skewed metric the null distribution of Welch's statistic is skewed
    when the arms differ in size, so one tail rejects too often and the other
    too rarely. To first order in the Edgeworth expansion each tail moves by
    \(a_1/\sqrt{N}\), with \(N\) the units in the comparison. With the same
    distribution in both arms (the null this planner sizes for), skewness
    \(\gamma\) and a challenger : control ratio \(k\),

    \[
    a_1 = c(z)\,\gamma\,\frac{1 - k}{\sqrt{k}}, \qquad
    c(z) = \frac{(2z^2 + 1)\,\phi(z)}{6}, \qquad
    N_{\min} = \left(\frac{a_1}{\varepsilon}\right)^2,
    \]

    the first-order size of Gong et al. (2025), Theorem 3, where \(z\) is the
    per-comparison critical value of ``get_z_alpha`` and \(\varepsilon\) is
    `tail_tolerance` times that comparison's nominal tail. One-sided tests use
    \(|a_1|\) whichever way they point. The control gets the largest
    \(N_{\min}/(1 + k_j)\) over the challengers. With equal arms the term
    vanishes and the result is 0: the power calculation governs.

    The size is first order and not conservative: on lognormal, Gamma and
    zero-inflated lognormal data at splits 1:4 and 1:9, tolerances of 0.01 and
    0.005 on a 0.025 tail, the measured tail error at the planned size reached
    up to 1.3 times the tolerance in the calibration cells and 1.4 times in
    the derivation note's runs (``tail-sample-size``, §5.3 and its status).

    Pass exactly one of `skewness` (computed elsewhere, for example by SQL over
    a long history) and `history` (raw values in the unit the test uses: per
    visitor with the zeros, or per transaction; in time order). From a history
    the planner uses the sample skewness, which for a heavy-tailed metric
    understates the true value until the history has drawn the tail, so the
    size is then a lower bound. `growth_ratio` is the size from the whole
    history over the size from its first tenth, for information: well above 1
    means the estimate is still growing.

    `power_plan`, a result of ``calculate_fixed_sample_size_continuous`` with
    the same allocation, adds the larger of the two sizes and which one binds.

    Invalid inputs return None sizes and a conclusion that says why.
    """
    def invalid(reason: str) -> Dict[str, Any]:
        return {"n_control": None, "n_per_challenger": None, "total_n": None,
                "conclusion": f"Invalid inputs: {reason}"}

    if not 0 < alpha < 1:
        return invalid("alpha must lie strictly between 0 and 1.")
    if not (math.isfinite(tail_tolerance) and 0 < tail_tolerance < 1):
        return invalid("tail_tolerance must lie strictly between 0 and 1.")
    ratios = _allocation_ratios(allocation, num_variants)
    if ratios is None:
        return invalid(_INVALID_ALLOCATION.removeprefix("Invalid inputs: "))
    if (skewness is None) == (history is None):
        return invalid("pass exactly one of skewness and history.")

    growth = None
    history_size = None
    if history is not None:
        try:
            gamma = sample_skewness(history)
        except ValueError as exc:
            return invalid(str(exc))
        growth = skewness_growth_ratio(history)
        history_size = int(np.asarray(history).size)
        source = "history"
    else:
        try:
            gamma = float(skewness)
        except (TypeError, ValueError):
            return invalid("skewness must be a number.")
        if not math.isfinite(gamma):
            return invalid("skewness must be finite.")
        source = "supplied"

    z = get_z_alpha(num_variants, alpha, alternative, correction=Correction.BONFERRONI)
    nominal_tail = float(norm.sf(z))
    epsilon = tail_tolerance * nominal_tail
    c = (2 * z**2 + 1) * float(norm.pdf(z)) / 6
    control_need = 0.0
    for k in ratios:
        a1 = c * gamma * (1 - k) / math.sqrt(k)
        control_need = max(control_need, (a1 / epsilon) ** 2 / (1 + k))
    n_control = int(math.ceil(round(control_need, 9)))
    n_challengers = [_challenger_size(k, n_control) for k in ratios]
    total_n = n_control + sum(n_challengers)

    result: Dict[str, Any] = {
        "n_control": n_control,
        "n_per_challenger": n_challengers,
        "total_n": total_n,
        "allocation": ratios,
        "skewness_used": gamma,
        "skewness_source": source,
        "growth_ratio": growth,
        "tail_tolerance": tail_tolerance,
        "nominal_tail": nominal_tail,
        "alpha_used": alpha,
        "unit": unit.value,
    }
    binding = None
    if power_plan is not None:
        n_power = power_plan.get("n_control", power_plan.get("n_per_variant"))
        if not isinstance(n_power, (int, np.integer)) or power_plan.get(
            "allocation", [1.0] * len(ratios)
        ) != ratios:
            return invalid("power_plan must be a valid result of "
                           "calculate_fixed_sample_size_continuous with the same allocation.")
        binding = "tail" if n_control > n_power else "power"
        planned = max(n_control, int(n_power))
        result["binding"] = binding
        result["n_control_planned"] = planned
        result["n_per_challenger_planned"] = [
            _challenger_size(k, planned) for k in ratios]
        result["total_n_planned"] = planned + sum(result["n_per_challenger_planned"])

    unit_noun = "visitors" if unit == AnalysisUnit.PER_VISITOR else "transactions"
    result["conclusion"] = generate_tail_sample_size_conclusion(
        n_control=n_control,
        n_per_challenger=n_challengers,
        skewness=gamma,
        source=source,
        history_size=history_size,
        growth_ratio=growth,
        tail_tolerance=tail_tolerance,
        nominal_tail=nominal_tail,
        unit_noun=unit_noun,
        binding=binding,
        n_control_planned=result.get("n_control_planned"),
    )
    return result
