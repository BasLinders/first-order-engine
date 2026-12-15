"""Variance reduction: user-level (CUPED / Lin) and aggregate overdispersion (φ)."""

import math
from typing import List, Dict, Any, Optional

import numpy as np
import pandas as pd

from foe.core.input_hash import coded, input_hash, numeric
from foe.core.models import AlternativeHypothesis, RiskFlag
from foe.core.models.rows import LinAdjustmentRow
from foe.core.models.settings import echo
from foe.core.settings_echo import correction_for, peeking_flags
from foe.stats.regression import ols_hc3
from foe.frequentist.confidence import (
    RELATIVE_CI_FIELLER,
    compute_interval_difference,
    compute_relative_interval,
)
from foe.frequentist.flags import relative_interval_flags
from foe.frequentist.inference import apply_sidak, run_ztest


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
    Regression: Y ~ Treatment * (Covariate - mean(Covariate)). HC3 robust SEs.

    Inference follows run_synthesis: z-based p-value for `alternative`,
    Šidák-adjusted alpha for 3+ variants, and a matching (1 - alpha)
    interval from compute_interval_difference (one-sided -> one bound
    unbounded). HC3 inference is normal-based (z, not t).

    Args:
        df:              User-level DataFrame.
        target_kpi:      Outcome column (e.g. 'converted').
        pre_period_kpi:  Pre-experiment covariate column.
        variant_col:     Variant assignment column.
        alpha:           Family-wise significance level (1 - confidence_level),
                         before Šidák adjustment.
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

    ci_relative is Fieller's interval (Fieller 1954) for relative_lift,
    from the adjusted arm means at the covariate mean and their HC3
    covariance: control = intercept, challenger = intercept + effect. It
    excludes 0 exactly when is_significant. None when relative_lift is None
    or the standard error is nan; (-inf, inf) when the control mean is too
    imprecise to bound a ratio. ci_relative_method is "fieller" or None.

    risk_flags (see foe.core.models.RiskFlag):
    control_inferred when control_label is omitted;
    relative_interval_undefined / relative_interval_unbounded as for
    run_synthesis; fixed_horizon_peeking when look_id is set.

    analysis_settings (AnalysisSettings) echoes alpha
    before and after Šidák, the alternative and look_id. Its input_hash
    covers the variant (as arm index, control first), outcome and covariate
    columns, rows sorted; labels and column names are excluded.

    The covariate is centered on its mean over all rows with a covariate
    value; the fit then uses the rows complete in outcome, covariate and
    variant. Both match the earlier formula-based version.

    Known issues (calibration suite, docs/dev/design/calibration-gate.md,
    section 9; roadmap C1.13). With arms of equal size the test keeps
    alpha. With unequal arms the HC3 z-statistic is skewed: on binary
    outcomes it rejects too often in the direction "the smaller arm is
    lower", at a nominal 5% up to 19.6% with 0.5 expected conversions in
    the smaller arm, 12.3% with 2.5 and 7.6% with 12.5; ci and ci_relative
    miss on the same side. On heavy-tailed outcomes (lognormal, shape 1.5)
    it reaches 8.4% and shrinks slowly, as every test of means does. When
    the challenger changes the covariate's slope, the HC3 variance leaves
    out the variance of the covariate mean, so ci undercovers the effect in
    the population (each tail 3.2-4.1% at a nominal 2.5% with the slope
    doubled or removed); with a lift proportional to the outcome this term
    is small.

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
    adj_alpha = apply_sidak(alpha, len(variants))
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
        correction=correction_for(len(variants)),
        alternative=AlternativeHypothesis(alternative),
    )

    # Design: [1, D_c..., x, D_c * x...] with D_c the challenger dummies
    # (treatment coding against the baseline) and x the centered covariate.
    # D_c's coefficient is challenger c's effect at the covariate mean.
    fit_rows = df[[target_kpi, "cov_centered", variant_col]].notna().all(axis=1)
    d = df.loc[fit_rows]
    x = d["cov_centered"].to_numpy(dtype=float)
    dummies = np.column_stack(
        [(d[variant_col] == c).to_numpy(dtype=float) for c in challengers]
    ) if challengers else np.empty((len(d), 0))
    X = np.column_stack([np.ones(len(d)), dummies, x, dummies * x[:, None]])
    model = ols_hc3(X, d[target_kpi].to_numpy(dtype=float))
    control_mean = float(model.params[0])

    results = []
    for j, challenger in enumerate(challengers, start=1):
        ate = float(model.params[j])
        se = float(model.bse[j])
        # nan SE: the variant is fit exactly (e.g. 2 users for its own
        # intercept and slope), so its uncertainty is undefined. Report
        # that as nan rather than letting it read as p = 1.
        p_val = (
            run_ztest(ate, se, alternative)
            if math.isfinite(se) else float("nan")
        )
        # Arm means at the covariate mean: control b = beta_0, challenger
        # a = beta_0 + beta_j. Var(a), Var(b), Cov(a, b) from the HC3 matrix.
        cov = model.cov
        var_ctrl = float(cov[0, 0])
        var_chal = max(float(cov[0, 0] + 2 * cov[0, j] + cov[j, j]), 0.0)
        cov_arms = float(cov[0, 0] + cov[0, j])
        ci_rel = (
            compute_relative_interval(
                control_mean + ate, control_mean, var_chal, var_ctrl,
                cov_arms, adj_alpha, alternative,
            )
            if all(map(math.isfinite, (se, var_ctrl, var_chal, cov_arms)))
            else None
        )
        relative_lift = ate / control_mean if control_mean != 0 else None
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
                ci=list(compute_interval_difference(ate, se, adj_alpha, alternative)),
                std_err=se,
                ci_relative=list(ci_rel) if ci_rel is not None else None,
                ci_relative_method=RELATIVE_CI_FIELLER if ci_rel is not None else None,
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
