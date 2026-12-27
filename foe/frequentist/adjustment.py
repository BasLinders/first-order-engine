"""Variance reduction: user-level (CUPED / Lin) and aggregate overdispersion (φ)."""

import math
from typing import List, Dict, Any, Optional

import numpy as np
import pandas as pd

from foe.core.input_hash import coded, input_hash, numeric
from foe.core.models import AlternativeHypothesis, RiskFlag
from foe.core.models.rows import LinAdjustmentRow
from foe.core.models.settings import echo
from foe.core.validators import check_float_range
from foe.core.settings_echo import correction_for, peeking_flags
from foe.stats.regression import ols_hc3
from foe.stats.regression_score import binary_arm, lin_score_z
from foe.frequentist.confidence import (
    RELATIVE_CI_FIELLER,
    RELATIVE_CI_SCAS,
    compute_interval_difference,
    compute_lin_score_intervals,
    compute_relative_interval,
)
from foe.frequentist.flags import relative_interval_flags
from foe.frequentist.inference import apply_dunnett, p_value_from_z, run_ztest


def apply_cuped(
    df: pd.DataFrame, target_kpi: str, pre_period_kpi: str
) -> pd.DataFrame:
    r"""
    Standard CUPED adjustment.

    \[
    Y_{\text{cuped}} = Y - \theta \left(X_{\text{pre}} - \bar{X}_{\text{pre}}\right),
    \qquad
    \theta = \frac{\operatorname{Cov}(Y, X_{\text{pre}})}{\operatorname{Var}(X_{\text{pre}})}
    \]

    Requires user-level data with a pre-experiment covariate column.
    The adjusted column is written back as '{target_kpi}_cuped'.

    The ratio Var(Y_cuped) / Var(Y) is not a reduction_factor for
    run_synthesis: that test uses the unadjusted counts, whose variance the
    adjustment does not change, so a factor below 1 makes it exceed alpha
    (docs/dev/design/calibration-gate.md, section 9.3). run_lin_adjustment
    tests the covariate-adjusted effect directly.
    """
    cov = float(df[[target_kpi, pre_period_kpi]].cov().to_numpy()[0, 1])
    var_pre = float(df[pre_period_kpi].var())

    theta = cov / var_pre if var_pre != 0 else 0.0
    mean_pre = float(df[pre_period_kpi].mean())

    df[f"{target_kpi}_cuped"] = df[target_kpi] - theta * (
        df[pre_period_kpi] - mean_pre
    )
    return df


def run_lin_adjustment(
    df: pd.DataFrame,
    target_kpi: str,
    pre_period_kpi: str,
    variant_col: str = "variant",
    alpha: float = 0.05,
    control_label: Optional[str] = None,
    alternative: AlternativeHypothesis = AlternativeHypothesis.TWO_SIDED,
    look_id: Optional[str] = None,
) -> List[LinAdjustmentRow]:
    """
    Lin's Adjustment (2013). More robust than CUPED for heterogeneous effects.
    Regression: Y ~ Treatment * (Covariate - mean(Covariate)), each
    challenger's coefficient its effect at the covariate mean. The estimand
    is the effect in the population the rows were drawn from
    (docs/dev/derivations/lin-unequal-arms.md).

    std_err is the HC3 standard error plus the variance of the covariate
    mean, (b_chal - b_ctrl)^2 sum (x - xbar)^2 / N^2 with b the arms'
    slopes (Ye, Shao, Yi & Zhao 2023, section 3.4); the sandwich alone
    holds the sample's covariate mean fixed.

    Binary outcomes (every value 0 or 1): the p-value comes from a
    skewness-corrected score (Laud 2017, eq. (3)) with the binomial
    variance and third moment at the regression fitted under the null
    (least squares, closed form), and ci and ci_relative are the sets of
    values that score does not reject (root search); ci_relative_method is
    "scas". With a constant covariate the test is the two-sample score
    test of run_synthesis at 0. Other outcomes: a z-test on std_err, the
    Wald interval and Fieller's ci_relative ("fieller"), with the
    covariate mean's term in the arms' variances and covariance.

    Dunnett's level for 3+ variants; one-sided alternatives give one
    bound, the other side unbounded. Inference is normal-based (z, not t).

    Args:
        df:              User-level DataFrame.
        target_kpi:      Outcome column (e.g. 'converted').
        pre_period_kpi:  Pre-experiment covariate column.
        variant_col:     Variant assignment column.
        alpha:           Family-wise significance level (1 - confidence_level),
                         before Dunnett's correction across challengers.
        control_label:   Value of `variant_col` that is the control. Strongly
                         recommended: when omitted, the alphabetically first
                         label is used, which silently picks the wrong
                         baseline for labels like 'Alt' vs 'control'.
        alternative:     Direction of the test (challenger vs control).
        look_id:         Your identifier for this look at the data; set it
                         only when the data are analysed more than once.

    Returns one LinAdjustmentRow per challenger. Its alpha is the adjusted
    threshold actually applied. relative_lift is None when the fitted
    control mean is 0.

    ci_relative is the interval for relative_lift of the arm means at the
    covariate mean (control = intercept, challenger = intercept + effect).
    It excludes 0 exactly when is_significant. None when relative_lift is
    None or the standard error is nan. Fieller's interval is (-inf, inf)
    when the control mean is too imprecise to bound a ratio; the score's
    lower limit is -100% when no ratio above 0 is rejected.

    risk_flags (see foe.core.models.RiskFlag):
    control_inferred when control_label is omitted;
    relative_interval_undefined / relative_interval_unbounded as for
    run_synthesis; fixed_horizon_peeking when look_id is set.

    analysis_settings (AnalysisSettings) echoes alpha
    before and after Dunnett's correction, the alternative and look_id. Its input_hash
    covers the variant (as arm index, control first), outcome and covariate
    columns, rows sorted; labels and column names are excluded.

    The covariate is centered on its mean over all rows with a covariate
    value; the fit then uses the rows complete in outcome, covariate and
    variant. Both match the earlier formula-based version.

    Known issues (calibration suite, docs/dev/design/calibration-gate.md,
    section 9). On heavy-tailed outcomes (lognormal, shape 1.5) with
    unequal arms the test reaches 7.7% at a nominal 5% and shrinks slowly,
    as every test of means does. Binary outcomes keep alpha on the grid
    (at most 5.3%), and each interval tail misses at most 3.1% at a
    nominal 2.5%, with about 3 expected conversions in the smaller arm.

    Point of interest (C1.13): before, every outcome used the HC3 z-test
    alone. With unequal arms it was skewed on binary outcomes (up to 19.6%
    at a nominal 5% with 0.5 expected conversions in the smaller arm), and
    when the challenger changed the covariate's slope ci undercovered the
    population effect.

    Point of interest (fixed in the native rewrite, dependency-reduction
    step 3): the earlier version built a model formula from the column
    names and labels, so it failed for column names with spaces or other
    non-identifier characters, for labels containing quotes, and when
    the variant column had missing values. The design matrix is now
    built directly; keep it that way if this is changed.

    Point of interest (same step): a variant whose rows are fit exactly
    (e.g. a stray label with 2 users, which has its own intercept and
    slope) now gets nan std_err, p_value and ci bounds, and is_significant
    False. The earlier version reported a finite standard error there
    that was round-off noise. Other variants' results are unaffected.
    """
    check_float_range(pd.to_numeric(df[target_kpi], errors="coerce"), target_kpi)
    check_float_range(pd.to_numeric(df[pre_period_kpi], errors="coerce"), pre_period_kpi)
    df = df.copy()
    df["cov_centered"] = df[pre_period_kpi] - df[pre_period_kpi].mean()

    variants = sorted(df[variant_col].dropna().unique())
    if control_label is None:
        baseline = variants[0]
    elif control_label not in variants:
        raise ValueError(
            f"control_label '{control_label}' not found in '{variant_col}'; "
            f"available: {variants}."
        )
    else:
        baseline = control_label
    challengers = [v for v in variants if v != baseline]
    # Rows the fit uses: complete in outcome, covariate and variant. Dunnett's correlation comes
    # from each arm's number of them (multiplicity.md, decision 2).
    fit_rows = df[[target_kpi, "cov_centered", variant_col]].notna().all(axis=1)
    d = df.loc[fit_rows]
    arm_sizes = d[variant_col].value_counts()
    adj_alpha = apply_dunnett(
        alpha, [int(arm_sizes.get(v, 0)) for v in [baseline] + challengers], alternative
    )
    settings = echo(
        input_hash(
            [
                coded("arm", df[variant_col], [baseline] + challengers),
                numeric("outcome", df[target_kpi]),
                numeric("covariate", df[pre_period_kpi]),
            ],
            sort_rows=True,
        ),
        look_id=look_id,
        alpha=float(alpha),
        alpha_per_comparison=float(adj_alpha),
        correction=correction_for(len(variants), dunnett=True),
        alternative=AlternativeHypothesis(alternative),
    )

    # Design: [1, D_c..., x, D_c * x...] with D_c the challenger dummies
    # (treatment coding against the baseline) and x the centered covariate.
    # D_c's coefficient is challenger c's effect at the covariate mean.
    x = d["cov_centered"].to_numpy(dtype=float)
    dummies = np.column_stack(
        [(d[variant_col] == c).to_numpy(dtype=float) for c in challengers]
    ) if challengers else np.empty((len(d), 0))
    X = np.column_stack([np.ones(len(d)), dummies, x, dummies * x[:, None]])
    y = d[target_kpi].to_numpy(dtype=float)
    binary = bool(len(d)) and bool(np.isin(y, (0.0, 1.0)).all())
    # A continuous outcome is fit around its mean, so that an offset (values near 1e12) keeps
    # the effect at the inputs' precision (C1.4, property-tests.md section 4.1); only the
    # intercept moves, and it is shifted back.
    shift = float(y.mean()) if len(d) and not binary else 0.0
    model = ols_hc3(X, y - shift)
    control_mean = float(model.params[0]) + shift
    k = len(challengers)
    # Variance of the covariate mean: Var(m_a) gains b_a**2 * spread
    # (Ye, Shao, Yi & Zhao 2023, section 3.4).
    spread = float(((x - x.mean()) ** 2).sum() / len(d) ** 2) if len(d) else 0.0
    slope_ctrl = float(model.params[1 + k]) if len(d) else 0.0
    arm_ids = d[variant_col].to_numpy()
    arm_ctrl = None

    results = []
    for j, challenger in enumerate(challengers, start=1):
        ate = float(model.params[j])
        slope_chal = slope_ctrl + float(model.params[1 + k + j])
        # Arm means at the covariate mean: control b = beta_0, challenger
        # a = beta_0 + beta_j. Var(a), Var(b), Cov(a, b) from the HC3 matrix
        # plus the covariate mean's term.
        cov = model.cov
        var_ctrl = float(cov[0, 0]) + slope_ctrl**2 * spread
        var_chal = max(float(cov[0, 0] + 2 * cov[0, j] + cov[j, j]), 0.0)
        var_chal += slope_chal**2 * spread
        cov_arms = float(cov[0, 0] + cov[0, j]) + slope_chal * slope_ctrl * spread
        se = math.sqrt(max(float(cov[j, j]), 0.0)
                       + (slope_chal - slope_ctrl) ** 2 * spread)
        if not math.isfinite(float(model.bse[j])):
            se = float("nan")
        finite = all(map(math.isfinite, (se, var_ctrl, var_chal, cov_arms)))
        rel_method = RELATIVE_CI_FIELLER
        # nan SE: the variant is fit exactly (e.g. 2 users for its own
        # intercept and slope), so its uncertainty is undefined. Report
        # that as nan rather than letting it read as p = 1.
        if not math.isfinite(se):
            p_val = float("nan")
            ci = compute_interval_difference(ate, se, adj_alpha, alternative)
            ci_rel = None
        elif binary and finite:
            # Binary outcome: skewness-corrected score (lin-unequal-arms.md).
            if arm_ctrl is None:
                arm_ctrl = binary_arm(x[arm_ids == baseline], y[arm_ids == baseline])
            arm_chal = binary_arm(x[arm_ids == challenger], y[arm_ids == challenger])
            z_stat = lin_score_z(arm_chal, arm_ctrl, 0.0, 1.0, spread)
            p_val = p_value_from_z(z_stat, alternative)
            ci, ci_rel = compute_lin_score_intervals(
                arm_chal, arm_ctrl, spread, adj_alpha, alternative
            )
            rel_method = RELATIVE_CI_SCAS
        else:
            p_val = run_ztest(ate, se, alternative)
            ci = compute_interval_difference(ate, se, adj_alpha, alternative)
            ci_rel = compute_relative_interval(
                control_mean + ate, control_mean, var_chal, var_ctrl,
                cov_arms, adj_alpha, alternative,
            ) if finite else None
        relative_lift = ate / control_mean if control_mean != 0 else None
        if relative_lift is None:
            ci_rel = None
        flags = relative_interval_flags(relative_lift, ci_rel)
        if control_label is None:
            flags.append(RiskFlag.CONTROL_INFERRED)
        flags += peeking_flags(look_id)

        results.append(
            LinAdjustmentRow(
                variant=challenger,
                control=baseline,
                p_value=float(p_val),
                alpha=float(adj_alpha),
                is_significant=bool(p_val < adj_alpha),
                absolute_lift=ate,
                relative_lift=relative_lift,
                ci=list(ci),
                std_err=se,
                ci_relative=list(ci_rel) if ci_rel is not None else None,
                ci_relative_method=rel_method if ci_rel is not None else None,
                risk_flags=flags,
                analysis_settings=settings,
            )
        )

    return results


def calculate_aggregate_variance_factor(
    df: pd.DataFrame,
    visitors_col: str = "visitors",
    conversions_col: str = "conversions",
    min_periods: int = 14,
    date_col: Optional[str] = None,
    phi_upper: float = 5.0,
) -> Dict[str, Any]:
    r"""
    Estimates a variance scaling factor (\(\varphi\)) from aggregate historical
    daily data, without user-level observations.

    Compares the observed day-to-day variance of the conversion rate against
    what pure binomial sampling would predict for the same traffic volumes.
    The ratio

    \[
    \varphi = \frac{\text{observed variance}}{\text{expected variance}}
    \]

    scales standard errors in run_synthesis via
    ExperimentInput.reduction_factor (\(\varphi\) scales variance, so
    \(\mathrm{SE} \propto \sqrt{\varphi}\)).

    - \(\varphi < 1\): rate more stable than binomial theory predicts;
      reported, but the applied factor is floored at 1.0 (SE unchanged).
    - \(\varphi \approx 1\): rate behaves as binomial; no meaningful
      adjustment.
    - \(\varphi > 1\): overdispersion (campaign bursts, seasonality); SE
      inflates.

    The floor makes φ a one-way safety net. Binomial variance is the floor
    for independent visitors, so a daily rate that looks steadier than that
    points to the data (deduplicated or bot traffic, smoothed exports, a
    short window), not to a more precise experiment. Shrinking the SE on
    that basis would be anti-conservative. Also, in a concurrent A/B test
    day-to-day swings shared by both arms largely cancel out of the
    difference, so an inflating φ already errs on the wide side.

    Both variances are visitor-weighted so low-traffic days don't distort the
    estimate. Two refinements over a naive ratio:

    1. Degrees-of-freedom correction. The centring baseline is estimated from
       the same rows whose residuals we measure, biasing the observed variance
       DOWNWARD (the anti-conservative direction). With visitor weights the
       expectation under a binomial null is exactly \((n - k)/n\) times the
       expected binomial variance, for \(n\) periods and \(k\) fitted
       baselines, so we scale by \(n/(n - k)\) and \(\varphi \to 1\) under a
       true binomial null even on short windows. This uses the raw period
       count, not Kish's effective sample size: Kish's n_eff over-corrects
       when daily traffic is uneven (campaign spikes), inflating φ (about
       1.5 with one 40x spike day).
       n_effective is still reported as a traffic-concentration diagnostic.

    2. Optional day-of-week control. If `date_col` is supplied, the centring
       baseline is the per-weekday rate rather than a single global mean, so
       recurring weekly seasonality is not mistaken for overdispersion.

    Returns a dict: reduction_factor (φ clipped to [1.0, phi_upper]), phi
    (raw), regime ('stable'|'neutral'|'noisy'|'high_noise', from raw φ),
    n_periods, n_effective, dow_controlled, clipped (raw φ outside the
    plausible range [0.10, phi_upper], a data-quality flag), floored (raw
    φ below 1.0, so the floor was applied).
    """
    n_periods = len(df)
    if n_periods < min_periods:
        raise ValueError(
            f"At least {min_periods} daily rows are required for a reliable "
            f"dispersion estimate; got {n_periods}."
        )

    visitors = df[visitors_col].astype(float).to_numpy()
    conversions = df[conversions_col].astype(float).to_numpy()

    if (visitors <= 0).any():
        raise ValueError(f"'{visitors_col}' contains zero or negative values.")
    if (conversions < 0).any():
        raise ValueError(f"'{conversions_col}' contains negative values.")
    if (conversions > visitors).any():
        raise ValueError(
            f"'{conversions_col}' exceeds '{visitors_col}' on one or more rows — "
            "check your column mapping."
        )

    rates = conversions / visitors
    weights = visitors / visitors.sum()

    # --- Centring baseline + parameter count -------------------------
    dow_controlled = False
    if date_col is not None:
        dow = pd.to_datetime(df[date_col]).dt.day_of_week.to_numpy()
        grp = pd.DataFrame({"dow": dow, "v": visitors, "c": conversions})
        agg = grp.groupby("dow").agg(v=("v", "sum"), c=("c", "sum"))
        agg["base"] = agg["c"] / agg["v"]
        expected = agg["base"].reindex(dow).to_numpy()
        n_params = int(np.unique(dow).size)
        dow_controlled = True
    else:
        expected = (rates * weights).sum()  # global weighted mean
        n_params = 1

    observed_var = float((weights * (rates - expected) ** 2).sum())
    expected_binomial_var = float((weights * rates * (1 - rates) / visitors).sum())

    # --- Degrees-of-freedom correction: n / (n - k) in periods ---------
    n_effective = 1.0 / float(np.square(weights).sum())
    dof = n_periods - n_params
    if dof > 0:
        observed_var *= n_periods / dof

    if expected_binomial_var == 0:
        return {
            "reduction_factor": 1.0,
            "phi": 1.0,
            "regime": "neutral",
            "n_periods": n_periods,
            "n_effective": n_effective,
            "dow_controlled": dow_controlled,
            "clipped": False,
            "floored": False,
        }

    phi = observed_var / expected_binomial_var
    reduction_factor = float(np.clip(phi, 1.0, phi_upper))
    clipped = bool(phi > phi_upper or phi < 0.10)
    floored = bool(phi < 1.0)

    if phi < 0.80:
        regime = "stable"
    elif phi < 1.05:
        regime = "neutral"
    elif phi < 1.50:
        regime = "noisy"
    else:
        regime = "high_noise"

    return {
        "reduction_factor": reduction_factor,
        "phi": float(phi),
        "regime": regime,
        "n_periods": n_periods,
        "n_effective": n_effective,
        "dow_controlled": dow_controlled,
        "clipped": clipped,
        "floored": floored,
    }
