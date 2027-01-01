"""MDE tables, and the seasonal MDE that consumes TrafficForecastingEngine output."""

from typing import List, Dict, Any, Optional

import numpy as np

from foe.stats.distributions import norm
from foe.core.models import AlternativeHypothesis, AnalysisUnit, Correction, VarianceScaling
from foe.pretest.conclusions import generate_mde_table_conclusion
from foe.pretest.core import (
    compound_per_visitor_moments,
    get_z_alpha,
    relative_mde,
    _relative_mde_binomial,
)


def calculate_mde_table(
    num_variants: int,
    baseline_visitors: int,
    baseline_conversions: int,
    risk_pct: float,
    trust_pct: float,
    alternative: AlternativeHypothesis = AlternativeHypothesis.TWO_SIDED,
) -> Dict[str, Any]:
    """Calculates a 6-week MDE projection for a binomial KPI (static traffic).

    `baseline_visitors` is total weekly traffic across all variants. Each
    week's MDE is the exact inverse of ``calculate_fixed_sample_size``
    (unpooled variance, the Wald approximation of ``run_synthesis``); see
    ``_relative_mde_binomial``.
    """
    if baseline_visitors <= 0 or baseline_conversions < 0:
        return {"table": [], "conclusion": "Invalid baseline data."}

    baseline_rate = baseline_conversions / baseline_visitors
    if baseline_rate == 0:
        return {"table": [], "conclusion": "Baseline conversion rate cannot be zero."}

    alpha = 1 - (risk_pct / 100)
    power = trust_pct / 100
    z_power = norm.ppf(power)
    z_alpha = get_z_alpha(num_variants, alpha, alternative)

    weekly_per_variant = int(np.ceil(baseline_visitors / num_variants))

    results = []
    for week in range(1, 7):
        n = weekly_per_variant * week
        mde_rel = _relative_mde_binomial(baseline_rate, n, z_alpha, z_power)
        results.append(
            {"Week": int(week), "Visitors_Per_Variant": int(n), "MDE": float(mde_rel)}
        )

    return {"table": results, "conclusion": generate_mde_table_conclusion(results)}


def calculate_mde_table_continuous(
    num_variants: int,
    weekly_units: int,
    mean: float,
    variance: float,
    risk_pct: float,
    trust_pct: float,
    alternative: AlternativeHypothesis = AlternativeHypothesis.TWO_SIDED,
    unit: AnalysisUnit = AnalysisUnit.PER_TRANSACTION,
    variance_scaling: VarianceScaling = VarianceScaling.EQUAL,
) -> Dict[str, Any]:
    """Calculates a 6-week MDE projection for a continuous KPI (static volume).

    `weekly_units` is total weekly volume across all variants, counted in the
    analysis unit (visitors for per-visitor, transactions for per-transaction).
    `mean`/`variance` are the per-unit moments (for per-visitor, use
    ``compound_per_visitor_moments``). Each week's MDE is the exact inverse
    of ``calculate_fixed_sample_size_continuous`` with the same
    `variance_scaling`; under CV_CONSTANT a week with too little volume for
    any lift to reach the target power gets ``MDE: None``.
    """
    if weekly_units <= 0 or mean <= 0 or variance <= 0:
        return {"table": [], "conclusion": "Invalid baseline data (need volume, mean, variance > 0)."}

    alpha = 1 - (risk_pct / 100)
    power = trust_pct / 100
    z_power = norm.ppf(power)
    # The continuous engine compares means at Bonferroni's level (multiplicity.md, section 4).
    z_alpha = get_z_alpha(num_variants, alpha, alternative,
                          correction=Correction.BONFERRONI)

    weekly_per_variant = int(np.ceil(weekly_units / num_variants))

    results = []
    for week in range(1, 7):
        n = weekly_per_variant * week
        mde_rel = relative_mde(mean, variance, n, z_alpha, z_power, variance_scaling)
        results.append({"Week": int(week), "Units_Per_Variant": int(n), "MDE": mde_rel})

    return {
        "table": results,
        "unit": unit.value,
        "variance_scaling": variance_scaling.value,
        "conclusion": generate_mde_table_conclusion(results),
    }


def calculate_mde_table_rpv(
    num_variants: int,
    weekly_visitors: int,
    conversion_rate: float,
    txn_mean: float,
    txn_variance: float,
    risk_pct: float,
    trust_pct: float,
    alternative: AlternativeHypothesis = AlternativeHypothesis.TWO_SIDED,
    variance_scaling: VarianceScaling = VarianceScaling.EQUAL,
) -> Dict[str, Any]:
    """Calculates a 6-week MDE projection for revenue-per-visitor (RPV).

    RPV is a zero-inflated compound metric (Bernoulli(convert) x spend),
    not a plain continuous one - non-buyers contribute a real 0 to the
    per-visitor distribution, which inflates its variance beyond what the
    buyer-only spend variance would suggest. Feeding a buyer-only
    mean/variance straight into ``calculate_mde_table_continuous`` skips
    that inflation and understates the true per-visitor variance, making
    the MDE look more optimistic than it is.

    `weekly_visitors` is total weekly traffic across all variants.
    `txn_mean` and `txn_variance` describe the per-transaction (buyer-only)
    distribution - e.g. from a raw sample of order values/counts, or from a
    Gamma/Negative-Binomial fit over that sample - and `conversion_rate` is
    the share of visitors who transact. This method converts them to per-visitor moments via
    ``compound_per_visitor_moments`` before delegating to
    ``calculate_mde_table_continuous``.
    """
    if (
        weekly_visitors <= 0
        or not (0 < conversion_rate <= 1)
        or txn_mean <= 0
        or txn_variance <= 0
    ):
        return {
            "table": [],
            "conclusion": (
                "Invalid baseline data (need visitors > 0, "
                "0 < conversion rate <= 1, transaction mean/variance > 0)."
            ),
        }

    mean, variance = compound_per_visitor_moments(
        txn_mean, txn_variance, conversion_rate)
    return calculate_mde_table_continuous(
        num_variants=num_variants,
        weekly_units=weekly_visitors,
        mean=mean,
        variance=variance,
        risk_pct=risk_pct,
        trust_pct=trust_pct,
        alternative=alternative,
        unit=AnalysisUnit.PER_VISITOR,
        variance_scaling=variance_scaling,
    )


def calculate_mde_from_forecast(
    forecast_records: List[Dict[str, Any]],
    num_variants: int,
    risk_pct: float,
    trust_pct: float,
    alternative: AlternativeHypothesis = AlternativeHypothesis.TWO_SIDED,
    kpi_cv: Optional[float] = None,
    unit: AnalysisUnit = AnalysisUnit.PER_TRANSACTION,
    variance_scaling: VarianceScaling = VarianceScaling.EQUAL,
) -> Dict[str, Any]:
    r"""Seasonal 6-week MDE from forecast records (see TrafficForecastingEngine).

    Each record must carry ``ds``, ``pred_count`` (forecasted unit count) and
    ``pred_value`` (forecasted sum-of-metric); records are sorted by ``ds``
    here. The per-unit
    mean for each cumulative week is ``sum(pred_value) / sum(pred_count)``.

    Pass ``kpi_cv`` for a continuous KPI (variance
    \(\sigma^2 = (\mathrm{CV} \cdot \mu)^2\)); leave it as None for a
    binomial KPI, whose MDE then uses the unpooled Wald variance
    (see ``_relative_mde_binomial``), so it is the inverse
    of ``calculate_fixed_sample_size``. `variance_scaling` applies to the
    continuous KPI only (see ``relative_mde``); a week too short for any
    lift to reach the target power under CV_CONSTANT gets ``MDE: None``.
    """
    if not forecast_records:
        return {"table": [], "conclusion": "No forecast data provided."}
    if kpi_cv is not None and kpi_cv <= 0:
        return {"table": [], "conclusion": "Coefficient of variation must be > 0."}

    records = sorted(forecast_records, key=lambda r: r["ds"])

    alpha = 1 - (risk_pct / 100)
    power = trust_pct / 100
    z_power = norm.ppf(power)
    # A binomial KPI is analysed by the score test (Dunnett across challengers), a continuous
    # one by the continuous engine (Bonferroni); multiplicity.md, section 4.
    z_alpha = get_z_alpha(
        num_variants, alpha, alternative,
        correction=Correction.DUNNETT if kpi_cv is None else Correction.BONFERRONI,
    )

    results = []
    for week in range(1, 7):
        window = records[: week * 7]
        total_count = float(sum(r["pred_count"] for r in window))
        total_value = float(sum(r["pred_value"] for r in window))

        if total_count <= 0:
            results.append(
                {"Week": int(week), "Units_Per_Variant": 0, "Mean": None, "MDE": None}
            )
            continue

        mean = total_value / total_count
        if kpi_cv is None:
            mean = float(np.clip(mean, 1e-4, 1 - 1e-4))
            variance = mean * (1 - mean)
        else:
            variance = (kpi_cv * mean) ** 2

        n_per_variant = total_count / num_variants
        if mean <= 0:
            results.append(
                {"Week": int(week), "Units_Per_Variant": int(n_per_variant),
                 "Mean": float(mean), "MDE": None}
            )
            continue

        if kpi_cv is None:
            mde_rel = _relative_mde_binomial(mean, n_per_variant, z_alpha, z_power)
        else:
            mde_rel = relative_mde(
                mean, variance, n_per_variant, z_alpha, z_power, variance_scaling
            )
        results.append(
            {
                "Week": int(week),
                "Units_Per_Variant": int(n_per_variant),
                "Mean": float(mean),
                "MDE": mde_rel,
            }
        )

    clean = [r for r in results if r["MDE"] is not None]
    conclusion = (
        generate_mde_table_conclusion(clean)
        if len(clean) >= 6
        else "Seasonal MDE projection (some weeks unavailable; see table)."
    )
    return {"table": results, "unit": unit.value, "conclusion": conclusion}
