"""
ContinuousMetricEngine: the public facade over the continuous metric
modules, plus the main decision engine (run_comparison_suite) and its
conclusion text.
"""

from typing import Optional

import pandas as pd

from foe.core.input_hash import coded, input_hash, numeric, text_labels
from foe.core.models import (
    AnalysisSettings,
    AnalysisUnit,
    ContinuousApproach,
    ContinuousMetricConfig,
    ContinuousMetricResult,
    Correction,
    RiskFlag,
)
from foe.core.models.settings import echo
from foe.core.settings_echo import peeking_flags
from foe.core.validators import validate_continuous_data, validate_unit_column
from foe.core.wording import fmt_p_value
from foe.continuous._types import _finite_or_none
from foe.continuous.paths import _run_gamma_path, _run_heuristic_path
from foe.continuous import gamma as _gamma
from foe.continuous import gamma_means as _gamma_means
from foe.continuous import mean_test as _mean_test
from foe.continuous import monetary as _monetary
from foe.continuous import negbin as _negbin
from foe.continuous import outliers as _outliers
from foe.continuous import paths as _paths
from foe.continuous import posthoc as _posthoc
from foe.continuous import ratio as _ratio
from foe.continuous import two_part as _two_part


_fmt_p = fmt_p_value


def generate_continuous_conclusion(
    kpi: str,
    is_significant: bool,
    test_used: str,
    p_value: float,
    unit: AnalysisUnit = AnalysisUnit.PER_TRANSACTION,
    highest_mean_label: str | None = None,
    distribution_test: str | None = None,
    distribution_p_value: float | None = None,
    alpha: float = 0.05,
    distribution_difference: str = "differ in shape or spread",
) -> str:
    """
    Generates a definitive, UI-agnostic summary for continuous evaluation.

    ``highest_mean_label`` names the group with the highest mean when a test
    of means is significant. ``distribution_test`` / ``distribution_p_value``
    add the secondary distribution test's result (the Gamma LRT, or a rank
    test on the heuristic route), described as "the <kpi> distributions
    <distribution_difference>"; it never names a winner.
    """
    unit_phrase = (
        "per visitor" if unit == AnalysisUnit.PER_VISITOR else "per transaction"
    )
    if is_significant:
        text = (
            f"Significant difference: the {test_used} ({_fmt_p(p_value)}) finds a "
            f"statistically significant difference in mean {kpi} {unit_phrase} between "
            "the variants. "
        )
        if highest_mean_label is not None:
            text += (
                f"'{highest_mean_label}' has the highest observed mean {kpi} "
                f"{unit_phrase}."
            )
        else:
            text += "The test does not say which variants differ."
        return text

    text = (
        f"Inconclusive: the {test_used} ({_fmt_p(p_value)}) finds no statistically "
        f"significant difference in mean {kpi} {unit_phrase} between the variants."
    )
    if distribution_p_value is not None and distribution_p_value < alpha:
        return text + (
            f" The {distribution_test} ({_fmt_p(distribution_p_value)}) does find "
            f"that the {kpi} distributions {distribution_difference}, but that "
            f"does not show that any variant yields more {kpi} {unit_phrase}, so "
            "no winner can be named."
        )
    return text + " That does not show that the variants have the same mean."


def _settings(
    df: pd.DataFrame, config: ContinuousMetricConfig, look_id: Optional[str]
) -> AnalysisSettings:
    arms = text_labels(df[config.group_col])
    order = sorted({a for a in arms if a is not None})
    control = config.control_label
    if control is not None and str(control) in order:
        order.remove(str(control))
        order.insert(0, str(control))
    columns = [coded("arm", arms, order), numeric("outcome", df[config.kpi])]
    if config.unit_col is not None:
        units = text_labels(df[config.unit_col])
        columns.append(coded("unit", units, sorted(
            {u for u in units if u is not None})))
    return echo(
        input_hash(columns, sort_rows=True),
        look_id=look_id,
        alpha=config.alpha,
        alpha_per_comparison=config.alpha,
        correction=Correction.NONE,
        approach=config.approach,
        unit=config.unit,
        unit_col=config.unit_col,
        count_max_unique=config.count_max_unique,
        count_max_unique_ratio=config.count_max_unique_ratio,
        zero_inflation_threshold=config.zero_inflation_threshold,
    )


def _sum_per_unit(
    df: pd.DataFrame, group_col: str, kpi: str, unit_col: str
) -> tuple[pd.DataFrame, int]:
    """One row per unit: the KPI summed (missing or non-numeric as 0), and the rows combined."""
    work = df[[group_col, unit_col]].copy()
    work[kpi] = pd.to_numeric(df[kpi], errors="coerce").fillna(0.0)
    out = work.groupby([group_col, unit_col], observed=True, as_index=False)[kpi].sum()
    return out, int(len(df) - len(out))


def _unclustered(config: ContinuousMetricConfig) -> list[RiskFlag]:
    if config.unit_col is None and config.unit == AnalysisUnit.PER_TRANSACTION:
        return [RiskFlag.ORDERS_NOT_CLUSTERED]
    return []


def _ratio_suite(
    work: pd.DataFrame,
    config: ContinuousMetricConfig,
    settings: AnalysisSettings,
    warnings: list[str],
    look_id: Optional[str],
) -> ContinuousMetricResult:
    """Per transaction with a unit column: the delta-method test of the ratio of totals."""
    sums = _ratio.unit_sums(work, config.group_col, config.kpi, config.unit_col)
    return _ratio.ratio_result(
        sums, config.kpi, config.alpha, config.control_label, settings,
        config.group_col, approach=config.approach, warnings=warnings,
        extra_flags=peeking_flags(look_id),
    )


def run_comparison_suite(
    df: pd.DataFrame,
    config: ContinuousMetricConfig,
    look_id: Optional[str] = None,
) -> ContinuousMetricResult:
    """
    Core engine: validate, apply unit-driven zero handling, then run the
    requested analysis path and return a typed result.

    look_id is your identifier for this look at the data; set it only when
    the data are analysed more than once (risk_flags then gets
    fixed_horizon_peeking). analysis_settings echoes alpha, the approach,
    unit and routing thresholds, and look_id. Its input_hash covers the
    group column (as arm index: control_label first, then the other labels
    in sorted order) and the KPI as received, rows sorted; labels and column
    names are excluded. correction is "none": it describes the global test,
    and each post-hoc row records its own adjustment.

    Outlier handling is the caller's responsibility; pass an already
    winsorized / outlier-removed frame if desired (see ``detect_outliers``
    and ``winsorize_series``). The unit zero-filter composes on top of
    whatever frame is supplied.

    With ``config.unit_col`` (the randomisation unit, e.g. the user id), the
    unit ids are refused when missing or shared by two variants, and enter the
    input_hash. Per transaction, the test is then the delta-method test of the
    ratio of totals per variant (sum of the KPI over the number of orders, with
    a unit's orders correlated); it replaces both routes. Per visitor, the rows
    are first summed per unit (a missing KPI counts as 0), and the requested
    route runs on one row per unit. Without it, per transaction, every order
    is taken as independent and risk_flags carries orders_not_clustered.
    """
    kpi = config.kpi
    group_col = config.group_col
    unit = config.unit
    approach = config.approach
    alpha = config.alpha

    unit_col = config.unit_col
    if unit_col is not None:
        validate_unit_column(df, group_col, unit_col, kpi)

    warnings: list[str] = []
    settings = None
    if unit_col is not None and unit == AnalysisUnit.PER_VISITOR:
        settings = _settings(df, config, look_id)
        df, n_combined = _sum_per_unit(df, group_col, kpi, unit_col)
        if n_combined:
            warnings.append(
                f"Per-visitor analysis summed {n_combined} row(s) into the row of "
                f"their unit in '{unit_col}'."
            )

    # 1. Validate (raises ValueError -> 422 upstream).
    validate_continuous_data(
        df, kpi, group_col, approach=approach.value, unit=unit.value
    )
    if settings is None:
        settings = _settings(df, config, look_id)

    # 2. Coerce / clean, then apply unit-driven zero handling.
    work = df[[group_col, kpi] + ([unit_col] if unit_col else [])].copy()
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

    if unit == AnalysisUnit.PER_TRANSACTION:
        if unit_col is not None:
            return _ratio_suite(work, config, settings, warnings, look_id)

    grouped = list(work.groupby(group_col, observed=True))
    labels = [str(name) for name, _ in grouped]
    groups = [g[kpi].to_numpy() for _, g in grouped]
    num_groups = len(groups)

    # Summary statistics (computed on the analysis population).
    summary_df = work.groupby(group_col, observed=True)[kpi].agg(
        ["mean", "std", "count"]
    )
    summary_stats = summary_df.reset_index().to_dict(orient="records")

    # Mostly zeros per visitor (non-buyers): add the two-part breakdown.
    zero_inflated = bool(
        unit == AnalysisUnit.PER_VISITOR
        and _two_part.zero_share(groups) >= config.zero_inflation_threshold
    )

    # 3. Branch once on the approach.
    if approach == ContinuousApproach.GAMMA_GLM:
        outcome = _run_gamma_path(
            work, kpi, group_col, labels, groups, num_groups, unit, alpha,
            config.control_label, zero_inflated=zero_inflated,
        )
    else:
        outcome = _run_heuristic_path(
            work, kpi, group_col, labels, groups, num_groups, alpha,
            config.control_label,
            count_max_unique=config.count_max_unique,
            count_max_unique_ratio=config.count_max_unique_ratio,
            zero_inflated=zero_inflated,
            unit=unit,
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
        highest_mean_label=outcome.highest_mean_label,
        distribution_test=outcome.distribution_test_name,
        distribution_p_value=outcome.distribution_p_value,
        alpha=alpha,
        distribution_difference=outcome.distribution_difference,
    )
    if outcome.two_part is not None:
        conclusion += " " + _two_part.two_part_sentence(kpi, outcome.two_part)

    dist_p = outcome.distribution_p_value
    if dist_p is not None:
        dist_p = float(min(max(dist_p, 0.0), 1.0))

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
        risk_flags=outcome.flags + _unclustered(config) + peeking_flags(look_id),
        analysis_settings=settings,
        dispersion_alpha=outcome.dispersion_alpha,
        variance_mean_ratio=_finite_or_none(outcome.variance_mean_ratio),
        distribution_test_name=outcome.distribution_test_name,
        distribution_test_statistic=_finite_or_none(
            outcome.distribution_test_statistic
        ),
        distribution_p_value=dist_p,
        distribution_is_significant=(
            None if dist_p is None else bool(dist_p < alpha)
        ),
        distribution_effect_size=_finite_or_none(outcome.distribution_effect_size),
        distribution_effect_size_name=outcome.distribution_effect_size_name,
        gof_p_values=outcome.gof_p_values,
        two_part=outcome.two_part,
        mean_comparisons=outcome.mean_comparisons,
    )


class ContinuousMetricEngine:
    """
    Engine for analyzing continuous metrics (Revenue, Profit, Quantity).

    Two analysis paths:
      * Heuristic    -> a count-data gate runs first: discrete, non-negative
                        count KPIs (e.g. items/tickets per buyer) get Welch's
                        test on the counts (Welch t pairs vs the control),
                        regardless of what a normality test would report,
                        since count data violates the continuous-data
                        assumptions those tests are built on; a Negative
                        Binomial fit reports the dispersion only. Everything
                        else falls through to the normality/variance decision
                        tree, each branch with its own post-hoc for 3+ groups:
                          - normal, equal variance   -> ANOVA        -> Tukey HSD
                          - normal, unequal variance -> Welch ANOVA  -> Games-Howell
                          - non-normal, positive values lognormal in every
                            variant (D'Agostino on their logs, at a
                            Sidak level: 5% over all variants)
                                                     -> lognormal test of means
                                                        -> pairs vs the control
                            (Krishnamoorthy-Mathew generalized variable, with
                            intervals for the difference and ratio of means)
                          - non-normal otherwise     -> Welch ANOVA  -> Games-Howell
                            (both tests of means; Mann-Whitney U for 2 groups /
                            Kruskal-Wallis for 3+ is reported alongside as
                            the distribution test and never names a winner)
                          - fallback only: fewer than 20 rows, or Welch
                            not computable           -> Mann-Whitney U /
                                                        Kruskal-Wallis -> Dunn
      * Gamma family -> Welch test of equal means on the log scale of a
                        Gamma GLM (log link, a Pearson dispersion per
                        variant), with Welch t post-hocs vs the control.
                        The analysis unit selects the mean:
                          - per_transaction: the Gamma mean per variant.
                          - per_visitor:     the two-part hurdle mean per
                                             variant (Bernoulli convert x Gamma
                                             spend), which keeps non-converting
                                             zeros.
                        Reported alongside, never used to name a winner: the
                        distribution test, a likelihood-ratio test in which
                        each variant gets its own shape and scale (and
                        conversion), plus a Kolmogorov-Smirnov goodness-of-fit
                        check of the Gamma per variant.

    Per visitor, when at least ``zero_inflation_threshold`` of the rows are
    zero, either route also reports a two-part breakdown (``two_part``):
    Pearson's chi-squared test of conversion and a test of mean spend per
    buyer (Welch on the heuristic route, the Gamma Welch test of means on the
    Gamma route).
    The heuristic route then does not report the rank test as the
    distribution test, since on mostly-zero data it mainly compares
    conversion. Count KPIs on the count route are left as they are.

    Known limit: tests of means on heavy-tailed data whose variants differ in
    size or shape reject too often at small samples, and no test that uses
    the sample alone can avoid it; the lognormal test covers data that look
    lognormal. Measured rates (equal means, nominal 5%): heuristic route up
    to 7.1% on lognormal data, Gamma route up to 31% with 12-row variants
    (12.7% per visitor at 2,000 and 500 visitors, 5.9% at 160,000 and
    40,000), up to 16.5% on Pareto-tailed (Lomax) data; see
    docs/risk-flags.md.

    Welch's ANOVA and the Tukey / Games-Howell / Dunn post-hocs are
    implemented natively on numpy + foe.stats distributions.

    The row-level data is a ``pandas.DataFrame``; all settings arrive via a
    frozen ``ContinuousMetricConfig`` and the result is a frozen, JSON-
    serializable ``ContinuousMetricResult``.

    ``risk_flags`` on the result: primary_test_failed (the global test could
    not be computed and was treated as non-significant),
    secondary_test_failed (distribution test, two-part spend test or a
    post-hoc), rank_test_fallback (a rank test replaced the test of means),
    poor_distribution_fit (Gamma route), posthoc_not_run (3+ groups,
    significant, no control_label) and orders_not_clustered (per transaction
    without unit_col). Notices about dropped or missing zero rows stay in
    ``warnings`` only.

    Ratio metrics: per transaction with ``unit_col`` (the randomisation
    unit), both routes are replaced by the delta-method test of the ratio of
    totals per variant (``ratio_test_from_sums`` gives it from six sums per
    variant); it can add insufficient_variance and relative_interval_unbounded.

    ``mean_test_from_sums`` tests a mean per visitor (revenue per visitor) from sums per variant,
    without the rows: the lognormal test of means when the lognormality check passes, Welch's
    test otherwise. It returns one ``MeanTestResult`` per challenger.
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
    fit_gamma_means = staticmethod(_gamma_means.fit_gamma_means)
    gamma_means_test = staticmethod(_gamma_means.gamma_means_test)
    gamma_means_posthoc = staticmethod(_gamma_means.gamma_means_posthoc)
    gamma_goodness_of_fit = staticmethod(_gamma_means.gamma_goodness_of_fit)

    # ------------------------------------------------------------------ #
    # Negative Binomial fitting (discrete count KPIs)
    # ------------------------------------------------------------------ #

    is_count_kpi = staticmethod(_negbin.is_count_kpi)
    fit_negbin = staticmethod(_negbin.fit_negbin)
    _run_negbin_lrt = staticmethod(_negbin._run_negbin_lrt)
    run_negbin_posthoc = staticmethod(_negbin.run_negbin_posthoc)

    # ------------------------------------------------------------------ #
    # Two-part breakdown (zero-inflated per-visitor KPIs)
    # ------------------------------------------------------------------ #

    zero_share = staticmethod(_two_part.zero_share)
    conversion_test = staticmethod(_two_part.conversion_test)
    two_part_breakdown = staticmethod(_two_part.two_part_breakdown)

    # ------------------------------------------------------------------ #
    # Main decision engine
    # ------------------------------------------------------------------ #

    run_comparison_suite = staticmethod(run_comparison_suite)
    ratio_test_from_sums = staticmethod(_ratio.ratio_test_from_sums)
    mean_test_from_sums = staticmethod(_mean_test.mean_test_from_sums)

    # ------------------------------------------------------------------ #
    # Path implementations
    # ------------------------------------------------------------------ #

    _run_gamma_path = staticmethod(_paths._run_gamma_path)
    _gamma_test_name = staticmethod(_paths._gamma_test_name)
    _gamma_distribution_test_name = staticmethod(_paths._gamma_distribution_test_name)
    _run_heuristic_path = staticmethod(_paths._run_heuristic_path)
    _run_negbin_path = staticmethod(_paths._run_negbin_path)

    # ------------------------------------------------------------------ #
    # Business case (user-level monetary projection)
    # ------------------------------------------------------------------ #

    estimate_monetary_impact_per_variant = staticmethod(
        _monetary.estimate_monetary_impact_per_variant)
    generate_monetary_conclusion = staticmethod(_monetary.generate_monetary_conclusion)
    run_business_case = staticmethod(_monetary.run_business_case)
