"""
ContinuousMetricEngine: the public facade over the continuous metric
modules, plus the main decision engine (run_comparison_suite) and its
conclusion text.
"""

import pandas as pd

from foe.core.models import (
    AnalysisUnit,
    ContinuousApproach,
    ContinuousMetricConfig,
    ContinuousMetricResult,
)
from foe.core.validators import validate_continuous_data
from foe.continuous._types import _finite_or_none
from foe.continuous.paths import _run_gamma_path, _run_heuristic_path
from foe.continuous import gamma as _gamma
from foe.continuous import monetary as _monetary
from foe.continuous import negbin as _negbin
from foe.continuous import outliers as _outliers
from foe.continuous import paths as _paths
from foe.continuous import posthoc as _posthoc


def generate_continuous_conclusion(
    kpi: str,
    is_significant: bool,
    test_used: str,
    p_value: float,
    unit: AnalysisUnit = AnalysisUnit.PER_TRANSACTION,
) -> str:
    """Generates a definitive, UI-agnostic summary for continuous evaluation."""
    unit_phrase = (
        "per visitor" if unit == AnalysisUnit.PER_VISITOR else "per transaction"
    )
    if not is_significant:
        return (
            f"No Significant Difference: Based on the {test_used} (p={p_value:.3f}), "
            f"there is no statistically significant difference in {kpi} "
            f"{unit_phrase} across the variants. The metric performs similarly "
            "across all groups."
        )

    return (
        f"Significant Variance Detected: The {test_used} (p={p_value:.3f}) detected a "
        f"statistically significant difference in {kpi} {unit_phrase} between the "
        "variants. Review the summary statistics to identify the winning group."
    )


def run_comparison_suite(
    df: pd.DataFrame, config: ContinuousMetricConfig
) -> ContinuousMetricResult:
    """
    Core engine: validate, apply unit-driven zero handling, then run the
    requested analysis path and return a typed result.

    Outlier handling is the caller's responsibility; pass an already
    winsorized / outlier-removed frame if desired (see ``detect_outliers``
    and ``winsorize_series``). The unit zero-filter composes on top of
    whatever frame is supplied.
    """
    kpi = config.kpi
    group_col = config.group_col
    unit = config.unit
    approach = config.approach
    alpha = config.alpha

    # 1. Validate (raises ValueError -> 422 upstream).
    validate_continuous_data(
        df, kpi, group_col, approach=approach.value, unit=unit.value
    )

    warnings: list[str] = []

    # 2. Coerce / clean, then apply unit-driven zero handling.
    work = df[[group_col, kpi]].copy()
    work[kpi] = pd.to_numeric(work[kpi], errors="coerce")
    work = work.dropna(subset=[kpi])

    n_zeros = int((work[kpi] == 0).sum())
    if unit == AnalysisUnit.PER_TRANSACTION:
        if n_zeros > 0:
            work = work[work[kpi] != 0]
            warnings.append(
                f"Per-transaction analysis excluded {n_zeros} zero-value "
                "(non-order) row(s)."
            )
    else:  # per_visitor
        if n_zeros == 0:
            warnings.append(
                "No zero-value rows found; per-visitor and per-transaction "
                "analysis are equivalent for this data."
            )

    grouped = list(work.groupby(group_col, observed=True))
    labels = [str(name) for name, _ in grouped]
    groups = [g[kpi].to_numpy() for _, g in grouped]
    num_groups = len(groups)

    # Summary statistics (computed on the analysis population).
    summary_df = work.groupby(group_col, observed=True)[kpi].agg(
        ["mean", "std", "count"]
    )
    summary_stats = summary_df.reset_index().to_dict(orient="records")

    # 3. Branch once on the approach.
    if approach == ContinuousApproach.GAMMA_GLM:
        outcome = _run_gamma_path(
            work, kpi, group_col, groups, num_groups, unit, alpha,
            config.control_label,
        )
    else:
        outcome = _run_heuristic_path(
            work, kpi, group_col, labels, groups, num_groups, alpha,
            config.control_label,
            count_max_unique=config.count_max_unique,
            count_max_unique_ratio=config.count_max_unique_ratio,
        )
    warnings.extend(outcome.extra_warnings)

    p_value = float(min(max(outcome.p_value, 0.0), 1.0))
    is_significant = bool(p_value < alpha)

    conclusion = generate_continuous_conclusion(
        kpi=kpi,
        is_significant=is_significant,
        test_used=outcome.test_name,
        p_value=p_value,
        unit=unit,
    )

    return ContinuousMetricResult(
        kpi=kpi,
        approach_used=approach,
        unit=unit,
        test_name=outcome.test_name,
        p_value=p_value,
        is_significant=is_significant,
        test_statistic=_finite_or_none(outcome.test_statistic),
        test_statistic_name=outcome.test_statistic_name,
        effect_size=_finite_or_none(outcome.effect_size),
        effect_size_name=outcome.effect_size_name,
        is_normal=outcome.is_normal,
        is_homogeneous=outcome.is_homogeneous,
        normality_stat=_finite_or_none(outcome.normality_stat),
        normality_p=_finite_or_none(outcome.normality_p),
        levene_stat=_finite_or_none(outcome.levene_stat),
        levene_p=_finite_or_none(outcome.levene_p),
        summary_stats=summary_stats,
        posthoc_results=outcome.posthoc,
        posthoc_test_name=outcome.posthoc_test_name if outcome.posthoc else None,
        conclusion=conclusion,
        warnings=warnings,
        dispersion_alpha=outcome.dispersion_alpha,
        variance_mean_ratio=_finite_or_none(outcome.variance_mean_ratio),
    )


class ContinuousMetricEngine:
    """
    Engine for analyzing continuous metrics (Revenue, Profit, Quantity).

    Two analysis paths:
      * Heuristic    -> a count-data gate runs first: discrete, non-negative
                        count KPIs (e.g. items/tickets per buyer) are routed to
                        Negative Binomial regression regardless of what a
                        normality test would report, since count data violates
                        the continuous-data assumptions those tests are built
                        on. Everything else falls through to the normality/
                        variance decision tree, each branch with its own
                        post-hoc for 3+ groups:
                          - normal, equal variance   -> ANOVA        -> Tukey HSD
                          - normal, unequal variance -> Welch ANOVA  -> Games-Howell
                          - non-normal, 3+ groups    -> Kruskal-Wallis -> Dunn
                          - non-normal, 2 groups     -> Mann-Whitney U
      * Gamma family -> likelihood-ratio test on fitted distributions. The
                        analysis unit selects the model:
                          - per_transaction: a two-parameter Gamma per variant.
                          - per_visitor:     a two-part hurdle model per variant
                                             (Bernoulli convert x Gamma spend),
                                             which keeps non-converting zeros.

    Welch's ANOVA and the Tukey / Games-Howell / Dunn post-hocs are
    implemented natively on numpy + foe.stats distributions (no pingouin /
    scikit-posthocs dependency).

    The row-level data is a ``pandas.DataFrame``; all settings arrive via a
    frozen ``ContinuousMetricConfig`` and the result is a frozen, JSON-
    serializable ``ContinuousMetricResult``.
    """

    # ------------------------------------------------------------------ #
    # Conclusion text
    # ------------------------------------------------------------------ #

    generate_continuous_conclusion = staticmethod(generate_continuous_conclusion)

    # ------------------------------------------------------------------ #
    # Outlier helpers (caller-orchestrated)
    # ------------------------------------------------------------------ #

    detect_outliers_ols = staticmethod(_outliers.detect_outliers_ols)
    detect_outliers = staticmethod(_outliers.detect_outliers)
    winsorize_series = staticmethod(_outliers.winsorize_series)

    # ------------------------------------------------------------------ #
    # Native one-way tests and post-hocs
    # ------------------------------------------------------------------ #

    welch_anova = staticmethod(_posthoc.welch_anova)
    eta_squared = staticmethod(_posthoc.eta_squared)
    _pairs = staticmethod(_posthoc._pairs)
    tukey_hsd = staticmethod(_posthoc.tukey_hsd)
    games_howell = staticmethod(_posthoc.games_howell)
    dunn_test = staticmethod(_posthoc.dunn_test)

    # ------------------------------------------------------------------ #
    # Gamma fitting
    # ------------------------------------------------------------------ #

    neg_log_likelihood = staticmethod(_gamma.neg_log_likelihood)
    fit_gamma = staticmethod(_gamma.fit_gamma)
    fit_unit_model = staticmethod(_gamma.fit_unit_model)
    _lrt_posthoc_result = staticmethod(_posthoc._lrt_posthoc_result)
    run_gamma_posthoc = staticmethod(_gamma.run_gamma_posthoc)

    # ------------------------------------------------------------------ #
    # Negative Binomial fitting (discrete count KPIs)
    # ------------------------------------------------------------------ #

    is_count_kpi = staticmethod(_negbin.is_count_kpi)
    fit_negbin = staticmethod(_negbin.fit_negbin)
    _run_negbin_lrt = staticmethod(_negbin._run_negbin_lrt)
    run_negbin_posthoc = staticmethod(_negbin.run_negbin_posthoc)

    # ------------------------------------------------------------------ #
    # Main decision engine
    # ------------------------------------------------------------------ #

    run_comparison_suite = staticmethod(run_comparison_suite)

    # ------------------------------------------------------------------ #
    # Path implementations
    # ------------------------------------------------------------------ #

    _run_gamma_path = staticmethod(_paths._run_gamma_path)
    _gamma_test_name = staticmethod(_paths._gamma_test_name)
    _run_heuristic_path = staticmethod(_paths._run_heuristic_path)
    _run_negbin_path = staticmethod(_paths._run_negbin_path)

    # ------------------------------------------------------------------ #
    # Business case (user-level monetary projection)
    # ------------------------------------------------------------------ #

    estimate_monetary_impact_per_variant = staticmethod(
        _monetary.estimate_monetary_impact_per_variant)
    generate_monetary_conclusion = staticmethod(_monetary.generate_monetary_conclusion)
    run_business_case = staticmethod(_monetary.run_business_case)
