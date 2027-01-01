"""Variance reduction: user-level (CUPED / Lin) and aggregate overdispersion (φ)."""

import math
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from foe.core.input_hash import coded, input_hash, numeric
from foe.core.models import AlternativeHypothesis, RiskFlag
from foe.core.models.flags import ordered_flags
from foe.core.models.rows import LinAdjustmentRow
from foe.core.models.settings import echo
from foe.core.validators import check_float_range
from foe.core.settings_echo import correction_for, peeking_flags
from foe.stats.regression import ols_hc3
from foe.stats.regression_score import binary_arm, lin_score_variance, lin_score_z
from foe.frequentist.confidence import (
    RELATIVE_CI_FIELLER,
    RELATIVE_CI_SCAS,
    compute_interval_difference,
    compute_lin_score_intervals,
    compute_relative_interval,
)
from foe.frequentist.covariates import covariate_columns, covariate_flags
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
    pre_period_kpi: Union[str, Sequence[str]],
    variant_col: str = "variant",
    alpha: float = 0.05,
    control_label: Optional[str] = None,
    alternative: AlternativeHypothesis = AlternativeHypothesis.TWO_SIDED,
    look_id: Optional[str] = None,
    missing: str = "indicator",
) -> List[LinAdjustmentRow]:
    """
    Lin's Adjustment (2013). More robust than CUPED for heterogeneous effects.
    Regression: Y ~ Treatment * (X - mean(X)) with X one or several
    pre-period covariates, each challenger's coefficient its effect at the
    covariates' means. The estimand is the effect in the population the rows
    were drawn from (docs/dev/derivations/lin-unequal-arms.md; several
    covariates: docs/dev/derivations/regression-adjustment.md).

    std_err is the HC3 standard error plus the variance of the covariate
    means, g' S g with g = b_chal - b_ctrl the difference of the arms'
    slopes and S = sum (x - xbar)(x - xbar)' / N^2 (Ye, Shao, Yi & Zhao 2023,
    section 3.4); the sandwich alone holds the sample's covariate means
    fixed. HC3 holds its level with many covariates where HC0 and HC2 do not
    (Lei & Ding 2021, section 4.3; regression-adjustment.md section 4.1).

    Binary outcomes (every value 0 or 1): the p-value comes from a
    skewness-corrected score (Laud 2017, eq. (3)) with the residual
    variance and third moment of 0/1 data at the regression fitted under
    the null (least squares, closed form; regression-adjustment.md
    section 5.5), and ci and ci_relative are the sets of
    values that score does not reject (root search); ci_relative_method is
    "scas". With a constant covariate the test is the two-sample score
    test of run_synthesis at 0. Other outcomes: a z-test on std_err, the
    Wald interval and Fieller's ci_relative ("fieller"), with the
    covariate means' term in the arms' variances and covariance.

    Dunnett's level for 3+ variants; one-sided alternatives give one
    bound, the other side unbounded. Inference is normal-based (z, not t).

    Args:
        df:              User-level DataFrame.
        target_kpi:      Outcome column (e.g. 'converted').
        pre_period_kpi:  Covariate column, or a list of them. Covariates must be
                         fixed before assignment: pre-period metrics, attributes
                         at entry, or a prediction from a model trained without
                         the experiment's outcomes (CUPAC).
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
        missing:         Rows with a missing covariate value. "indicator"
                         (default): the value is set to 0 and a "<column>
                         missing" indicator joins the covariates, so the rows
                         stay in (Zhao & Ding, the missingness-indicator
                         method; the result does not depend on the fill
                         value). "drop": the rows are left out, as before
                         FOE's C3.1; that changes the population unless
                         values are missing at random.

    Returns one LinAdjustmentRow per challenger. Its alpha is the adjusted
    threshold actually applied. relative_lift is None when the fitted
    control mean is 0. covariates lists the regression's covariates (with
    the indicators); variance_ratio compares the adjusted test's variance
    with the unadjusted one's; covariate_imbalance_p_value is the balance
    check's.

    ci_relative is the interval for relative_lift of the arm means at the
    covariate means (control = intercept, challenger = intercept + effect).
    It excludes 0 exactly when is_significant. None when relative_lift is
    None or the standard error is nan. Fieller's interval is (-inf, inf)
    when the control mean is too imprecise to bound a ratio; the score's
    lower limit is -100% when no ratio above 0 is rejected.

    risk_flags (see foe.core.models.RiskFlag):
    covariate_imbalance (gating) when the covariates' means differ across
    the arms (Mahalanobis distance with the covariance of all rows, p <
    0.001); covariate_leakage_suspected (gating) when a covariate equals the
    outcome on every row of an arm or the control's fit explains 99% of the
    outcome's variance; many_covariates when the covariates outnumber the
    square root of the smallest arm's rows minus 1; control_inferred when
    control_label is omitted; relative_interval_undefined /
    relative_interval_unbounded as for run_synthesis; fixed_horizon_peeking
    when look_id is set.

    analysis_settings (AnalysisSettings) echoes alpha
    before and after Dunnett's correction, the alternative and look_id. Its input_hash
    covers the variant (as arm index, control first), outcome and covariate
    columns, rows sorted; labels and column names are excluded.

    Rows used: complete in outcome and variant, and with missing="drop" in
    every covariate. A covariate column without missing values among them
    is centred on its mean over all rows with a value (as the one-covariate
    version did); filled columns and indicators on their mean over the rows
    used.

    Known issues (calibration suite, docs/dev/design/calibration-gate.md,
    section 9). On heavy-tailed outcomes (lognormal, shape 1.5) with
    unequal arms the test reaches 7.7% at a nominal 5% and shrinks slowly,
    as every test of means does. Binary outcomes keep alpha on the grid
    (at most 5.3%), and each interval tail misses at most 3.1% at a
    nominal 2.5%, with about 3 expected conversions in the smaller arm.
    In an arm of only a few rows with skewed covariates, ci can on rare
    occasions disagree with the p-value about 0.

    Point of interest (C3.1b): before, the binary score's variance took
    fitted rates below 0 as 0, which overstated it with covariates far
    from linear in the conversion rate: 1.5-2.4% false positives at a
    nominal 5%, and less power than no adjustment.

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
    names = [pre_period_kpi] if isinstance(
        pre_period_kpi, str) else list(pre_period_kpi)
    if not names:
        raise ValueError("pre_period_kpi names no covariate.")
    if len(set(names)) != len(names):
        raise ValueError(f"pre_period_kpi names a column twice: {names}.")
    if target_kpi in names:
        raise ValueError(f"the outcome '{target_kpi}' is also given as a covariate.")
    if missing not in ("indicator", "drop"):
        raise ValueError(f"missing must be 'indicator' or 'drop'; got {missing!r}.")
    check_float_range(pd.to_numeric(df[target_kpi], errors="coerce"), target_kpi)
    for name in names:
        check_float_range(pd.to_numeric(df[name], errors="coerce"), name)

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
    # Rows the fit uses: complete in outcome and variant, and with missing="drop" in every
    # covariate. Dunnett's correlation comes from each arm's number of them (multiplicity.md,
    # decision 2).
    needed = [target_kpi, variant_col] + (names if missing == "drop" else [])
    fit_rows = df[needed].notna().all(axis=1).to_numpy()
    d = df.loc[fit_rows]
    columns, labels = covariate_columns(df, d, names, fit_rows)
    arm_sizes = d[variant_col].value_counts()
    adj_alpha = apply_dunnett(
        alpha, [int(arm_sizes.get(v, 0)) for v in [baseline] + challengers], alternative
    )
    covariate_hash = (
        [numeric("covariate", df[names[0]])] if len(names) == 1
        else [numeric(f"covariate {j}", df[c]) for j, c in enumerate(names, start=1)]
    )
    settings = echo(
        input_hash(
            [
                coded("arm", df[variant_col], [baseline] + challengers),
                numeric("outcome", df[target_kpi]),
                *covariate_hash,
            ],
            sort_rows=True,
        ),
        look_id=look_id,
        alpha=float(alpha),
        alpha_per_comparison=float(adj_alpha),
        correction=correction_for(len(variants), dunnett=True),
        alternative=AlternativeHypothesis(alternative),
    )

    # Design: [1, D_c..., x..., D_c * x...] with D_c the challenger dummies
    # (treatment coding against the baseline) and x the centred covariates.
    # D_c's coefficient is challenger c's effect at the covariate means.
    x = columns
    p = x.shape[1]
    arm_ids = d[variant_col].to_numpy()
    dummies = np.column_stack(
        [(arm_ids == c).astype(float) for c in challengers]
    ) if challengers else np.empty((len(d), 0))
    interactions = (
        np.column_stack([dummies[:, [j]] * x for j in range(len(challengers))])
        if challengers else np.empty((len(d), 0))
    )
    X = np.column_stack([np.ones(len(d)), dummies, x, interactions])
    y = d[target_kpi].to_numpy(dtype=float)
    binary = bool(len(d)) and bool(np.isin(y, (0.0, 1.0)).all())
    # A continuous outcome is fit around its mean, so that an offset (values near 1e12) keeps
    # the effect at the inputs' precision (C1.4, property-tests.md section 4.1); only the
    # intercept moves, and it is shifted back.
    shift = float(y.mean()) if len(d) and not binary else 0.0
    model = ols_hc3(X, y - shift)
    control_mean = float(model.params[0]) + shift
    k = len(challengers)
    # Variance of the covariate means: Var(m_a) gains b_a' S b_a
    # (Ye, Shao, Yi & Zhao 2023, section 3.4).
    dev = x - x.mean(axis=0) if len(d) else x
    spread = dev.T @ dev / len(d) ** 2 if len(d) else np.zeros((p, p))
    slopes_ctrl = model.params[1 + k:1 + k + p] if len(d) else np.zeros(p)
    arm_ctrl = None

    flags_all = covariate_flags(
        x, y, arm_ids, baseline, challengers, names, d, target_kpi, model, k, p
    )
    imbalance_p = flags_all.pop("imbalance_p")
    smallest = min((int(arm_sizes.get(v, 0))
                   for v in [baseline] + challengers), default=0)
    many = p > math.sqrt(smallest) - 1

    results = []
    for j, challenger in enumerate(challengers, start=1):
        ate = float(model.params[j])
        slopes_chal = slopes_ctrl + \
            model.params[1 + k + p + (j - 1) * p:1 + k + p + j * p]
        # Arm means at the covariate means: control b = beta_0, challenger
        # a = beta_0 + beta_j. Var(a), Var(b), Cov(a, b) from the HC3 matrix
        # plus the covariate means' term.
        cov = model.cov
        g = slopes_chal - slopes_ctrl
        var_ctrl = float(cov[0, 0]) + _quad(slopes_ctrl, spread)
        var_chal = max(float(cov[0, 0] + 2 * cov[0, j] + cov[j, j]), 0.0)
        var_chal += _quad(slopes_chal, spread)
        cov_arms = float(cov[0, 0] + cov[0, j]) + \
                         float(slopes_chal @ spread @ slopes_ctrl)
        se = math.sqrt(max(float(cov[j, j]), 0.0) + _quad(g, spread))
        if not math.isfinite(float(model.bse[j])):
            se = float("nan")
        finite = all(map(math.isfinite, (se, var_ctrl, var_chal, cov_arms)))
        rel_method = RELATIVE_CI_FIELLER
        in_chal, in_ctrl = arm_ids == challenger, arm_ids == baseline
        ratio = None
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
                arm_ctrl = binary_arm(x[in_ctrl], y[in_ctrl])
            arm_chal = binary_arm(x[in_chal], y[in_chal])
            z_stat = lin_score_z(arm_chal, arm_ctrl, 0.0, 1.0, spread)
            p_val = p_value_from_z(z_stat, alternative)
            ci, ci_rel = compute_lin_score_intervals(
                arm_chal, arm_ctrl, spread, adj_alpha, alternative
            )
            rel_method = RELATIVE_CI_SCAS
            ratio = _ratio(lin_score_variance(arm_chal, arm_ctrl, 0.0, 1.0, spread),
                           _score_variance_unadjusted(y[in_chal], y[in_ctrl]))
        else:
            p_val = run_ztest(ate, se, alternative)
            ci = compute_interval_difference(ate, se, adj_alpha, alternative)
            ci_rel = compute_relative_interval(
                control_mean + ate, control_mean, var_chal, var_ctrl,
                cov_arms, adj_alpha, alternative,
            ) if finite else None
            ratio = _ratio(se * se, _welch_variance(y[in_chal], y[in_ctrl]))
        relative_lift = ate / control_mean if control_mean != 0 else None
        if relative_lift is None:
            ci_rel = None
        flags = relative_interval_flags(relative_lift, ci_rel)
        flags += [f for f, on in flags_all.items() if on]
        if many:
            flags.append(RiskFlag.MANY_COVARIATES)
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
                covariates=labels,
                variance_ratio=ratio,
                covariate_imbalance_p_value=imbalance_p,
                risk_flags=ordered_flags(flags),
                analysis_settings=settings,
            )
        )

    return results


def _quad(v: np.ndarray, s: np.ndarray) -> float:
    return float(v @ s @ v)


def _ratio(adjusted: float, unadjusted: float) -> Optional[float]:
    if not (math.isfinite(adjusted) and math.isfinite(unadjusted)) or unadjusted <= 0:
        return None
    return adjusted / unadjusted


def _welch_variance(y1: np.ndarray, y0: np.ndarray) -> float:
    if len(y1) < 2 or len(y0) < 2:
        return float("nan")
    return float(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0))


def _score_variance_unadjusted(y1: np.ndarray, y0: np.ndarray) -> float:
    """The two-sample score test's variance at no effect (foe.stats.score.two_sample_score_z):
    p (1 - p) (1/n1 + 1/n0) N / (N - 1), p the pooled rate."""
    n1, n0 = len(y1), len(y0)
    big_n = n1 + n0
    if n1 == 0 or n0 == 0 or big_n < 2:
        return float("nan")
    rate = (y1.sum() + y0.sum()) / big_n
    return float(rate * (1 - rate) * (1 / n1 + 1 / n0) * big_n / (big_n - 1))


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
