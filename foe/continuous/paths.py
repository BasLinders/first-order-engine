"""
Analysis path implementations behind run_comparison_suite: Gamma family,
heuristic decision tree, and Negative Binomial.
"""

import numpy as np
from scipy.stats import normaltest, levene, kruskal, mannwhitneyu

from foe.stats import distributions as dist
from foe.stats import oneway
from foe.core.models import AnalysisUnit, RiskFlag
from foe.continuous._types import _PathOutcome
from foe.continuous.comparisons import (
    gamma_mean_comparisons,
    pooled_mean_comparisons,
    unbounded_flags,
    welch_mean_comparisons,
)
from foe.continuous.posthoc import (
    dunn_test,
    eta_squared,
    games_howell,
    tukey_hsd,
    welch_anova,
    welch_vs_control,
)
from foe.continuous.gamma import fit_unit_model
from foe.continuous.gamma_means import (
    gamma_goodness_of_fit,
    gamma_means_posthoc,
    gamma_means_test,
)
from foe.continuous.lognormal import (
    CHECK_MIN_N as LOGNORMAL_CHECK_MIN_N,
    TEST_NAME as LOGNORMAL_TEST_NAME,
    check_level,
    lognormal_mean_comparisons,
    lognormal_means_test,
    lognormal_vs_control,
)
from foe.continuous.negbin import is_count_kpi, _run_negbin_lrt
from foe.continuous.two_part import two_part_breakdown


def _run_gamma_path(
    work, kpi, group_col, labels, groups, num_groups, unit, alpha,
    control_label, zero_inflated: bool = False,
) -> _PathOutcome:
    """
    Gamma route. The primary result (p_value) is the Welch test of equal
    means on the log scale, each group with its own dispersion, from
    foe.continuous.gamma_means; the likelihood-ratio test on the
    whole fitted distributions (shape and scale, plus conversion per visitor)
    is reported alongside as the distribution test. Post-hocs follow the
    means test. ``zero_inflated`` (per visitor, mostly zeros) adds the
    two-part breakdown, with the Gamma GLM test of means on spend per buyer.
    """
    outcome = _PathOutcome(
        test_name=_gamma_test_name(unit), p_value=1.0,
        test_statistic_name="F",
    )

    # 1. Means test (primary).
    try:
        means = gamma_means_test(labels, groups, unit)
    except ValueError as exc:
        means = None
        outcome.flags.append(RiskFlag.PRIMARY_TEST_FAILED)
        outcome.extra_warnings.append(
            f"The Gamma test of means could not be computed ({exc}); the "
            "global test was treated as non-significant."
        )
    if means is not None:
        outcome.p_value = means.p_value
        outcome.test_statistic = means.statistic
        if means.p_value < alpha:
            top = int(np.argmax(means.fit.means))
            outcome.highest_mean_label = means.fit.labels[top]
        if control_label:
            outcome.mean_comparisons = gamma_mean_comparisons(
                means.fit, control_label, alpha)

    # 2. Distribution test (secondary): LRT, each group its own model.
    outcome.distribution_test_name = _gamma_distribution_test_name(unit)
    ll_null, n_params = fit_unit_model(work[kpi], unit)
    ll_alt = sum(fit_unit_model(grp, unit)[0] for grp in groups)
    if np.isnan(ll_null) or np.isnan(ll_alt):
        outcome.flags.append(RiskFlag.SECONDARY_TEST_FAILED)
        outcome.extra_warnings.append(
            "The likelihood model could not be fit on all groups; the "
            "distribution test was not computed."
        )
    else:
        lr_stat = max(2.0 * (ll_alt - ll_null), 0.0)
        outcome.distribution_test_statistic = lr_stat
        outcome.distribution_p_value = float(
            dist.chi2.sf(lr_stat, df=n_params * (num_groups - 1))
        )

    # 3. Goodness of fit of the Gamma to each group's positive values.
    gof = gamma_goodness_of_fit(labels, groups)
    outcome.gof_p_values = gof or None
    poor = {lbl: p for lbl, p in gof.items() if p < 0.05}
    if poor:
        detail = ", ".join(f"'{lbl}' p={p:.3g}" for lbl, p in poor.items())
        outcome.flags.append(RiskFlag.POOR_DISTRIBUTION_FIT)
        outcome.extra_warnings.append(
            "The Gamma distribution fits the positive values poorly "
            f"(Kolmogorov-Smirnov: {detail}; zeros are not part of this "
            "check). The test of means stays valid "
            "(its dispersion is estimated from the data), but the "
            "distribution test is sensitive to this misfit."
        )

    if zero_inflated:
        outcome.two_part, tp_warnings = two_part_breakdown(
            labels, groups, alpha, spend_test="gamma"
        )
        outcome.extra_warnings.extend(tp_warnings)
        if tp_warnings:
            outcome.flags.append(RiskFlag.SECONDARY_TEST_FAILED)

    # 4. Post-hoc on the means test.
    if means is not None and means.p_value < alpha and num_groups > 2:
        if control_label:
            outcome.posthoc = gamma_means_posthoc(means.fit, control_label, alpha)
            outcome.posthoc_test_name = (
                "Two-part hurdle Welch test of means vs control (Bonferroni)"
                if unit == AnalysisUnit.PER_VISITOR
                else "Gamma GLM Welch test of means vs control (Bonferroni)"
            )
        else:
            outcome.flags.append(RiskFlag.POSTHOC_NOT_RUN)
            outcome.extra_warnings.append(
                "Global Gamma test is significant with 3+ groups, but no "
                "control_label was provided for post-hoc comparisons."
            )

    return outcome


def _gamma_test_name(unit: AnalysisUnit) -> str:
    return (
        "Two-Part Hurdle (Welch test of means)"
        if unit == AnalysisUnit.PER_VISITOR
        else "Gamma GLM (Welch test of means)"
    )


def _gamma_distribution_test_name(unit: AnalysisUnit) -> str:
    return (
        "Two-Part Hurdle distribution test (LRT on conversion, shape and scale)"
        if unit == AnalysisUnit.PER_VISITOR
        else "Gamma distribution test (LRT on shape and scale)"
    )


def _run_heuristic_path(
    work, kpi, group_col, labels, groups, num_groups, alpha,
    control_label,
    count_max_unique: int = 50,
    count_max_unique_ratio: float = 0.05,
    zero_inflated: bool = False,
    unit: AnalysisUnit = AnalysisUnit.PER_TRANSACTION,
) -> _PathOutcome:
    """
    Heuristic route: count gate, then the normality/variance decision tree.
    Non-normal data whose positive values look lognormal (``looks_lognormal``)
    get the lognormal test of means; other non-normal data get Welch's ANOVA.
    ``zero_inflated`` (per visitor, mostly zeros; ignored for count KPIs)
    adds the two-part breakdown and keeps the rank test from being reported
    as the distribution test.
    """
    # Count-data gate runs first: a discrete, non-negative count KPI
    # (e.g. items/tickets per buyer) violates the continuous-data
    # assumptions the normality/variance tree below is built on, no
    # matter what a normality test reports on a large sample.
    if is_count_kpi(
        work[kpi],
        max_unique_for_check=count_max_unique,
        max_unique_ratio=count_max_unique_ratio,
    ):
        return _run_negbin_path(
            work, kpi, group_col, num_groups, alpha, control_label,
        )

    # Normality of residuals via D'Agostino's K^2 omnibus test (skewness +
    # kurtosis): reliable for large samples and no N > 5000 warning, so the
    # full residual vector is used. The kurtosis component needs N >= 20;
    # below that, fall back to non-parametric handling.
    resid = oneway.residuals(work[kpi], work[group_col])
    resid = resid[~np.isnan(resid)]
    normality_stat = normality_p = None
    if len(resid) >= 20:
        normality_stat, normality_p = (float(x) for x in normaltest(resid))
        is_normal = bool(normality_p >= 0.05)
    else:
        is_normal = False

    # Homogeneity of variance.
    levene_stat, levene_p = (float(x) for x in levene(*groups))
    is_homogeneous = bool(levene_p >= 0.05)

    outcome = _PathOutcome(
        test_name="", p_value=1.0,
        is_normal=is_normal, is_homogeneous=is_homogeneous,
        normality_stat=normality_stat, normality_p=normality_p,
        levene_stat=levene_stat, levene_p=levene_p,
    )
    posthoc_fn = posthoc_name = None
    lognormal = None

    if zero_inflated:
        outcome.two_part, tp_warnings = two_part_breakdown(
            labels, groups, alpha, spend_test="welch"
        )
        outcome.extra_warnings.extend(tp_warnings)
        if tp_warnings:
            outcome.flags.append(RiskFlag.SECONDARY_TEST_FAILED)

    if is_normal and is_homogeneous:
        aov = oneway.anova(groups)
        outcome.test_name = "Standard ANOVA"
        outcome.p_value = aov.p_value
        outcome.test_statistic = aov.f_stat
        outcome.test_statistic_name = "F"
        outcome.effect_size = aov.ss_between / (aov.ss_between + aov.ss_within)
        outcome.effect_size_name = "eta_squared"
        posthoc_fn, posthoc_name = tukey_hsd, "Tukey HSD"

    elif is_normal:
        f_stat, _, _, p = welch_anova(groups)
        outcome.test_name = "Welch's ANOVA"
        outcome.p_value = p
        outcome.test_statistic = f_stat
        outcome.test_statistic_name = "F"
        outcome.effect_size = eta_squared(groups)
        outcome.effect_size_name = "partial_eta_squared"
        posthoc_fn, posthoc_name = games_howell, "Games-Howell"

    else:
        # Non-normal. Revenue-like KPIs almost always land here once the
        # sample is large enough for the normality test to have power.
        rank = _rank_test(groups, num_groups)
        welch = lognormal = None
        if normality_p is None:
            outcome.flags.append(RiskFlag.RANK_TEST_FALLBACK)
            outcome.extra_warnings.append(
                "Too few rows to test normality, so a rank test "
                f"({rank['name']}) was used. It compares typical values, "
                "not means, and cannot name the variant with the highest "
                "average."
            )
        elif looks_lognormal(groups):
            # A model of the tail: Welch's normal approximation for the
            # group means fails on heavy tails at these sizes (C1.11).
            try:
                lognormal = lognormal_means_test(labels, groups, unit)
            except ValueError as exc:
                outcome.extra_warnings.append(
                    f"The lognormal test of means could not be computed ({exc}); "
                    "Welch's ANOVA was used."
                )
        if normality_p is not None and lognormal is None:
            # Welch's ANOVA needs approximately normal *group means*. On
            # heavy-tailed data that are not lognormal it can exceed alpha
            # when the variants differ in size or spread, and no test that
            # uses the sample alone can avoid that (C1.11).
            try:
                welch = welch_anova(groups)
            except ValueError as exc:
                outcome.flags.append(RiskFlag.RANK_TEST_FALLBACK)
                outcome.extra_warnings.append(
                    f"Welch's ANOVA could not be computed ({exc}), so a rank "
                    f"test ({rank['name']}) was used. It compares typical "
                    "values, not means, and cannot name the variant with "
                    "the highest average."
                )

        if lognormal is not None:
            outcome.test_name = LOGNORMAL_TEST_NAME
            outcome.p_value = lognormal.p_value
            outcome.test_statistic = lognormal.statistic
            outcome.test_statistic_name = "D2"
            outcome.effect_size = eta_squared(groups)
            outcome.effect_size_name = "partial_eta_squared"
            if lognormal.p_value < alpha:
                outcome.highest_mean_label = labels[int(np.argmax(lognormal.means))]
            if control_label:
                outcome.mean_comparisons = lognormal_mean_comparisons(
                    lognormal, control_label, alpha
                )
        elif welch is None:
            outcome.test_name = rank["name"]
            outcome.p_value = rank["p_value"]
            outcome.test_statistic = rank["statistic"]
            outcome.test_statistic_name = rank["statistic_name"]
            outcome.effect_size = rank["effect_size"]
            outcome.effect_size_name = rank["effect_size_name"]
            if num_groups > 2:
                posthoc_fn, posthoc_name = dunn_test, "Dunn (Bonferroni)"
        else:
            f_stat, _, _, p = welch
            outcome.test_name = "Welch's ANOVA"
            outcome.p_value = p
            outcome.test_statistic = f_stat
            outcome.test_statistic_name = "F"
            outcome.effect_size = eta_squared(groups)
            outcome.effect_size_name = "partial_eta_squared"
            posthoc_fn, posthoc_name = games_howell, "Games-Howell"
        if (welch is not None or lognormal is not None) and zero_inflated:
            # On mostly-zero data the rank test mainly compares how many
            # zeros each variant has; the two-part breakdown tests that
            # directly, so the rank test is not reported.
            outcome.extra_warnings.append(
                f"{outcome.two_part.zero_share:.0%} of the rows are zero, so "
                f"the rank test ({rank['name']}) is not reported as the "
                "distribution test: on mostly-zero data it mainly compares "
                "conversion. See two_part for separate tests of conversion "
                "and of spend per buyer."
            )
        elif welch is not None or lognormal is not None:
            outcome.distribution_test_name = rank["name"]
            outcome.distribution_p_value = rank["p_value"]
            outcome.distribution_test_statistic = rank["statistic"]
            outcome.distribution_effect_size = rank["effect_size"]
            outcome.distribution_effect_size_name = rank["effect_size_name"]
            outcome.distribution_difference = (
                "differ (values in some variants tend to be larger than in "
                "others)"
            )

    if outcome.test_name in ("Standard ANOVA", "Welch's ANOVA") and outcome.p_value < alpha:
        means = [float(np.mean(g)) for g in groups]
        outcome.highest_mean_label = labels[int(np.argmax(means))]

    if control_label and outcome.test_name in ("Standard ANOVA", "Welch's ANOVA"):
        compare = (pooled_mean_comparisons if outcome.test_name == "Standard ANOVA"
                   else welch_mean_comparisons)
        outcome.mean_comparisons = compare(labels, groups, control_label, alpha)
        outcome.flags.extend(unbounded_flags(outcome.mean_comparisons))

    if lognormal is not None and outcome.p_value < alpha and num_groups > 2:
        if control_label:
            outcome.posthoc = lognormal_vs_control(lognormal, control_label, alpha)
            outcome.posthoc_test_name = "Lognormal test of means vs control (Bonferroni)"
        else:
            outcome.flags.append(RiskFlag.POSTHOC_NOT_RUN)
            outcome.extra_warnings.append(
                "Global lognormal test of means is significant with 3+ groups, "
                "but no control_label was provided for post-hoc comparisons."
            )

    if posthoc_fn is not None and outcome.p_value < alpha and num_groups > 2:
        try:
            outcome.posthoc = posthoc_fn(labels, groups, alpha)
            outcome.posthoc_test_name = posthoc_name
        except Exception as exc:  # keep the global result usable
            outcome.flags.append(RiskFlag.SECONDARY_TEST_FAILED)
            outcome.extra_warnings.append(
                f"The {posthoc_name} post-hoc could not be computed: {exc}"
            )

    return outcome


def looks_lognormal(groups) -> bool:
    """
    Whether the lognormal test of means applies: no negative values, at least
    LOGNORMAL_CHECK_MIN_N positive values in every group, and D'Agostino's
    test on the log of each group's positive values does not reject at the
    per-group level ``check_level(len(groups))`` (Sidak: 5% over all groups).
    """
    level = check_level(len(groups))
    for g in groups:
        x = np.asarray(g, dtype=float)
        x = x[~np.isnan(x)]
        if np.any(x < 0):
            return False
        pos = x[x > 0]
        if pos.size < LOGNORMAL_CHECK_MIN_N:
            return False
        logs = np.log(pos)
        if not np.ptp(logs) > 0:
            return False
        if normaltest(logs).pvalue < level:
            return False
    return True


def _rank_test(groups, num_groups) -> dict:
    """Kruskal-Wallis (3+ groups) or Mann-Whitney U (2 groups) with effect size."""
    if num_groups > 2:
        h_stat, p = kruskal(*groups)
        n_total = sum(len(g) for g in groups)
        eff = None
        if n_total > num_groups:
            # Clamped to [0, 1]: the raw formula dips below 0 when
            # H < k - 1 (no effect at all).
            eta_h = (h_stat - num_groups + 1) / (n_total - num_groups)
            eff = float(min(max(eta_h, 0.0), 1.0))
        return dict(
            name="Kruskal-Wallis", p_value=float(p),
            statistic=float(h_stat), statistic_name="H",
            effect_size=eff, effect_size_name="eta_squared_h" if eff is not None else None,
        )
    u_stat, p = mannwhitneyu(groups[0], groups[1], alternative="two-sided")
    return dict(
        name="Mann-Whitney U", p_value=float(p),
        statistic=float(u_stat), statistic_name="U",
        effect_size=1.0 - 2.0 * u_stat / (len(groups[0]) * len(groups[1])),
        effect_size_name="rank_biserial",
    )


def _run_negbin_path(
    work, kpi, group_col, num_groups, alpha, control_label,
) -> _PathOutcome:
    """
    Count KPIs. The test of means is Welch's on the counts (Welch's ANOVA, a
    t-test for two variants), each variant with its own variance: an NB2
    likelihood ratio with one dispersion shared by all variants rejects far
    too often when the variants' dispersions differ, by an amount that does
    not shrink with the sample (roadmap C1.11). The NB2 fit with a shared
    dispersion is still reported as ``dispersion_alpha``.
    """
    test_name = "Welch test on counts"
    grouped = list(work.groupby(group_col, observed=True))
    labels = [str(name) for name, _ in grouped]
    groups = [g[kpi].to_numpy(dtype=float) for _, g in grouped]
    mean_val = float(work[kpi].mean())
    var_mean_ratio = float(work[kpi].var()) / mean_val if mean_val > 0 else None
    try:
        _, _, dispersion_alpha = _run_negbin_lrt(work, kpi, group_col)
    except Exception:
        dispersion_alpha = None
    try:
        f_stat, _, _, p_value = welch_anova(groups)
    except ValueError as exc:
        return _PathOutcome(
            test_name=test_name, p_value=1.0,
            dispersion_alpha=dispersion_alpha,
            variance_mean_ratio=var_mean_ratio,
            extra_warnings=[
                f"The Welch test on counts could not be computed ({exc}); "
                "the global test was treated as non-significant."
            ],
            flags=[RiskFlag.PRIMARY_TEST_FAILED],
        )

    outcome = _PathOutcome(
        test_name=test_name, p_value=p_value,
        test_statistic=f_stat, test_statistic_name="F",
        dispersion_alpha=dispersion_alpha,
        variance_mean_ratio=var_mean_ratio,
    )
    if control_label:
        outcome.mean_comparisons = welch_mean_comparisons(
            labels, groups, control_label, alpha)
        outcome.flags.extend(unbounded_flags(outcome.mean_comparisons))
    if p_value < alpha:
        means = [float(g.mean()) for g in groups]
        outcome.highest_mean_label = labels[int(np.argmax(means))]
    if p_value < alpha and num_groups > 2:
        if control_label:
            outcome.posthoc = welch_vs_control(labels, groups, control_label, alpha)
            outcome.posthoc_test_name = "Welch t-test on counts vs control (Bonferroni)"
        else:
            outcome.flags.append(RiskFlag.POSTHOC_NOT_RUN)
            outcome.extra_warnings.append(
                "Global Welch test on counts is significant with 3+ groups, "
                "but no control_label was provided for post-hoc comparisons."
            )

    return outcome
