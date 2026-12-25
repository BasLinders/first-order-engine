import warnings
from typing import Dict, List, Any, Optional

import numpy as np
import pandas as pd

from foe.core.models import (
    AnalysisUnit,
    BayesianResult,
    BusinessCaseInput,
    ExperimentInput,
    MeanRoute,
    RiskFlag,
)
from foe.core.settings_echo import experiment_settings

from foe.bayesian.priors import (  # noqa: F401  (re-exported; the public names live here too)
    DEFAULT_LIFT_PRIOR,
    AnyLiftPrior,
    BetaPrior,
    History,
    LiftPrior,
    LiftPriorWidth,
    MixtureLiftPrior,
    NormalInverseGammaPrior,
    arm_priors,
    get_beta_prior,
    get_lift_prior,
    mc_margin,
    mc_standard_error,
    prior_prob_positive_lift,
    prior_settings,
)
from foe.bayesian.draws import (  # noqa: F401  (MC_SE_TARGET and MAX_DRAW_FACTOR read here too)
    AOV_STREAM,
    MAX_DRAW_FACTOR,
    MC_SE_TARGET,
    MIN_EFFECTIVE_SAMPLE_SIZE,
    arm_streams,
    credible_level,
    effective_sample_size,
    equal_tailed,
    joint_lift_weights,
    weighted_draws,
)
from foe.bayesian import mean_analysis as _mean_analysis


from foe.bayesian import conclusions as _conclusions
from foe.bayesian.conclusions import LOSER_THRESHOLD, STRONG_THRESHOLD  # noqa: F401


class BayesianEngine:
    """
    The FOE Bayesian Engine handles Beta-Binomial posterior updates,
    Monte Carlo simulations for Probability of Being Best, lift-prior
    importance weighting, and Decision Theory-based monetary risk projections
    with log-normal AOV sampling.

    Priors (docs/dev/derivations/bayesian-priors.md): every arm gets the
    same Beta prior (Beta(1, 1) by default) and every challenger a prior on
    its log lift, DEFAULT_LIFT_PRIOR N(0, 1) unless the caller passes one: a
    normal LiftPrior, or a MixtureLiftPrior fitted to past experiments by
    estimate_lift_prior (docs/dev/derivations/lift-prior-history.md).
    Independent Beta priors alone favour the smaller arm under the null (up to 8.4% "Likely better", P(beat control) >= 0.95, at a
    nominal 5%); with the default
    lift prior the rate is at most 5.25% on the calibration grid. History
    (``history=``) is split between the arms in proportion to their visitors,
    so a rate that has drifted since the history favours neither arm.

    Means (revenue per visitor or per order): run_mean_analysis and
    run_mean_analysis_from_sums, with a hurdle model on the logs when the
    values look lognormal and a normal model otherwise
    (docs/dev/derivations/sequential-means.md, section 6).

    Known issues (rates in docs/risk-flags.md): with three challengers one
    is called "Likely better" in 11-12% of experiments with no difference
    (no multiplicity correction); a beta_prior with many pseudo-observations
    given by hand is shared by the arms and still favours one of them when
    its mean is far from the true rate (pass history= instead).
    """

    def __init__(self, seed: Optional[int] = None):
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _call_seed(self, seed: Optional[int]) -> int:
        """The seed of one call: ``seed``, or one drawn from the engine's generator."""
        return int(self.rng.integers(0, 2**63 - 1)) if seed is None else int(seed)

    # The draw helpers live in foe.bayesian.draws; these names keep the engine's own.
    _compute_joint_lift_weights = staticmethod(joint_lift_weights)
    _effective_sample_size = staticmethod(effective_sample_size)

    def _sample_aov(
        self, mean_aov: float, cv: float, n_samples: int, rng: np.random.Generator
    ) -> np.ndarray:
        """
        Draws AOV samples from a log-normal distribution with mean mean_aov
        and coefficient of variation cv (sd = cv * mean_aov), parameterised so
        that E[AOV] = mean_aov exactly — variance is added without any bias.
        A non-positive mean_aov yields zeros instead of log(0) = -inf.
        """
        if mean_aov <= 0:
            return np.zeros(n_samples)
        sigma2 = np.log1p(cv ** 2)
        mu = np.log(mean_aov) - sigma2 / 2
        return rng.lognormal(mean=mu, sigma=np.sqrt(sigma2), size=n_samples)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    # The conclusion texts live in foe.bayesian.conclusions.
    _band = staticmethod(_conclusions.band)
    _multiplicity_note = staticmethod(_conclusions.multiplicity_note)
    generate_bayesian_conclusion = staticmethod(_conclusions.generate_bayesian_conclusion)
    _generate_probability_conclusion = staticmethod(_conclusions.probability_conclusion)

    def run_probability_analysis(
        self,
        data: ExperimentInput,
        beta_prior: Optional[BetaPrior] = None,
        lift_prior: Optional[AnyLiftPrior] = None,
        n_samples: int = 100_000,
        seed: Optional[int] = None,
        history: Optional[History] = None,
    ) -> List[BayesianResult]:
        """
        Calculates Probability of Being Best using vectorized Monte Carlo sampling.
        Returns one BayesianResult per challenger variant. The control's
        P(best) is 1 - sum of the challengers' prob_being_best.

        Priors: every arm gets beta_prior (Beta(1, 1) by default), plus with
        ``history`` its share of the history's pseudo-observations
        (arm_priors; reported in prior_alphas / prior_betas). Every challenger's
        log lift gets lift_prior, DEFAULT_LIFT_PRIOR N(0, 1) when None, applied
        as importance weights; a MixtureLiftPrior from estimate_lift_prior
        fits it to past experiments. Under a MixtureLiftPrior the draws come
        from a Laplace mixture centred on the posterior, mixed with the Beta
        posteriors and reweighted (foe.bayesian.conflict), so they hold when
        the data lie far outside the prior; the engine adds draws until
        prob_beat_control_mc_se is at most 0.005 (up to ten times n_samples;
        the result's n_samples is the number used). prob_beat_control_mc_se and
        prob_being_best_mc_se are the Monte Carlo standard errors of the
        weighted shares; mc_margin(se=...) turns one into a margin.
        ci_relative and ci_diff are equal-tailed posterior intervals of the
        lift and of the difference at credible_level, 0.95 ** (1 / k) for k
        challengers: the weighted quantiles of the draws.

        Every call draws from its own generators, one per arm, seeded with
        ``seed`` and the arm's visitors and conversions (``arm_streams``), so
        reordering or renaming arms changes no arm's draws (under a
        MixtureLiftPrior one generator draws all arms, the challengers in a
        canonical order, so the results do not change); without a seed,
        one is first drawn from the engine's generator (so an engine created
        with a seed stays deterministic over a sequence of calls).
        analysis_settings.seed holds the seed used: passing it back as
        ``seed=`` reproduces the result exactly, on any engine. It also echoes
        the priors, history, n_samples, input_hash and data.look_id (no flag:
        repeated Bayesian looks are roadmap item A6).
        """
        beta_prior = beta_prior or get_beta_prior()
        lift_prior = lift_prior or DEFAULT_LIFT_PRIOR
        seed = self._call_seed(seed)
        settings = experiment_settings(
            data,
            **self._prior_settings(beta_prior, lift_prior, history),
            n_samples=n_samples,
            seed=seed,
        )

        visitors = data.visitors
        conversions = data.conversions
        labels: List[str] = data.labels or [
            f"Variant {i}" for i in range(len(visitors))
        ]
        num_variants = len(visitors)

        priors = arm_priors(beta_prior, history, visitors)
        # (num_variants, draws)
        samples, weights = weighted_draws(
            visitors, conversions, priors, lift_prior, n_samples, seed
        )
        control_samples = samples[0]
        ess = self._effective_sample_size(weights)
        flags = [RiskFlag.LOW_EFFECTIVE_SAMPLE_SIZE] if ess < MIN_EFFECTIVE_SAMPLE_SIZE else []

        winner_indices = np.argmax(samples, axis=0)
        # Clipped: weights summing to 1 can round to 1 + 1e-15 when one arm wins every draw
        # (C1.4).
        prob_best_overall = np.clip(np.bincount(
            winner_indices, weights=weights, minlength=num_variants
        ), 0.0, 1.0)

        level = credible_level(num_variants - 1)
        results = []
        for i in range(1, num_variants):
            challenger_samples = samples[i]
            with np.errstate(divide="ignore", invalid="ignore"):
                lift = challenger_samples / control_samples - 1.0

            beats = (challenger_samples > control_samples).astype(float)
            prob_beat_control = float(np.average(beats, weights=weights))
            expected_uplift = float(
                np.average(np.maximum(challenger_samples - control_samples, 0), weights=weights)
            )
            expected_loss = float(
                np.average(np.maximum(control_samples - challenger_samples, 0), weights=weights)
            )
            prob_best = float(prob_best_overall[i])

            conclusion = self._generate_probability_conclusion(
                variant_name=labels[i],
                prob_beat_control=prob_beat_control,
                prob_being_best=prob_best,
                num_challengers=num_variants - 1,
            )

            results.append(
                BayesianResult(
                    variant_label=labels[i],
                    control_label=labels[0],
                    prob_being_best=prob_best,
                    prob_beat_control=prob_beat_control,
                    expected_uplift=expected_uplift,
                    expected_loss=expected_loss,
                    conclusion=conclusion,
                    effective_sample_size=ess,
                    prob_beat_control_mc_se=mc_standard_error(weights, beats),
                    prob_being_best_mc_se=mc_standard_error(
                        weights, (winner_indices == i).astype(float)
                    ),
                    n_samples=int(samples.shape[1]),
                    prior_alphas=priors[0].tolist(),
                    prior_betas=priors[1].tolist(),
                    ci_relative=equal_tailed(lift, weights, level),
                    ci_diff=equal_tailed(challenger_samples - control_samples, weights, level),
                    credible_level=level,
                    analysis_settings=settings,
                    risk_flags=flags,
                )
            )

        return results

    # The settings echo of the priors lives in foe.bayesian.priors.
    _prior_settings = staticmethod(prior_settings)

    def simulate_uplift_distributions(
        self,
        data: ExperimentInput,
        beta_prior: Optional[BetaPrior] = None,
        lift_prior: Optional[AnyLiftPrior] = None,
        n_samples: int = 20_000,
        history: Optional[History] = None,
    ) -> List[np.ndarray]:
        """
        Posterior draws of the relative conversion-rate uplift
        (cr_variant - cr_control) / cr_control, one array per challenger.

        Draws are resampled with the joint lift-prior weights (sampling-
        importance-resampling), so the arrays are unweighted and can be fed
        straight into a histogram. The same resampled indices are used for
        every challenger, keeping the arrays jointly consistent. Priors as in
        run_probability_analysis (lift_prior=None is DEFAULT_LIFT_PRIOR).
        """
        beta_prior = beta_prior or get_beta_prior()
        priors = arm_priors(beta_prior, history, data.visitors)
        samples, weights = weighted_draws(
            data.visitors, data.conversions, priors, lift_prior or DEFAULT_LIFT_PRIOR,
            n_samples, self._call_seed(None),
        )
        idx = self.rng.choice(samples.shape[1], size=n_samples, p=weights)

        control = samples[0]
        return [
            ((samples[i] - control) / control)[idx]
            for i in range(1, samples.shape[0])
        ]

    def run_monetary_projection(
        self,
        visitors: List[int],
        conversions: List[int],
        biz_case: BusinessCaseInput,
        prob_best_overall: Optional[List[float]] = None,
        variant_labels: Optional[List[str]] = None,
        beta_prior: Optional[BetaPrior] = None,
        lift_prior: Optional[AnyLiftPrior] = None,
        aov_cv: float = 0.5,
        n_simulations: int = 50_000,
        history: Optional[History] = None,
    ) -> List[Dict[str, Any]]:
        r"""
        Translates conversion rate posteriors into monetary risk and uplift
        projections. AOV is modelled as a log-normal variable to add realistic
        spread without biasing point estimates. Lift prior weights are applied
        to all monetary aggregations; lift_prior=None is DEFAULT_LIFT_PRIOR,
        N(0, 1) on log lift, as in run_probability_analysis. ``history`` is
        split between the arms in proportion to their visitors (arm_priors).

        Variants are compared on conversion *rate*, projected onto the same
        daily traffic per arm (mean visitors per arm / runtime_days). Comparing
        raw conversion volumes would let an uneven traffic split decide which
        arm is "better".

        Each draw's daily revenue difference is

        \[
        (\mathrm{cr}_{\text{variant}} \, \mathrm{aov}_{\text{variant}}
        - \mathrm{cr}_{\text{control}} \, \mathrm{aov}_{\text{control}})
        \times \text{traffic},
        \]

        so an AOV difference counts even at equal conversion rates.

        aov_variant and aov_control are draws of each arm's *mean* AOV: log-
        normal with mean biz_case.aovs[label] and sd
        \(\text{aov\_cv} \cdot \mathrm{AOV} / \sqrt{\text{orders}}\),
        where aov_cv is the order-to-order coefficient of variation of order
        values and orders is approximated by the arm's conversions. Pass the
        observed CV when it is known; aov_cv=0 treats the AOVs as exact.
        expected_uplift / expected_risk are the projection period times the
        weighted mean of its positive / negative part. prob_beat_control stays
        rate-based (it matches run_probability_analysis); prob_revenue_better
        is \(P(\text{revenue difference} > 0)\).

        beta_prior defaults to Beta(biz_case.alpha_prior, biz_case.beta_prior);
        an explicit beta_prior takes precedence. Each row carries
        prob_beat_control_mc_se and prob_best_overall_mc_se, the Monte Carlo
        standard errors of those weighted shares.

        prob_best_overall in the results is computed from this projection's
        own weighted draws (rate-based, like run_probability_analysis), so it
        is consistent with the other numbers in the same result. The
        prob_best_overall argument is deprecated and ignored.

        variant_labels is required; it defaults to None only so that the
        deprecated prob_best_overall before it can be optional.

        Raises:
            ValueError: If variant_labels is missing, its length differs from
                visitors, or biz_case.aovs has no AOV for one of the labels.
        """
        if prob_best_overall is not None:
            warnings.warn(
                "run_monetary_projection(prob_best_overall=...) is deprecated and "
                "ignored: prob_best_overall is now computed from the projection's "
                "own draws.",
                DeprecationWarning,
                stacklevel=2,
            )
        if variant_labels is None:
            raise ValueError("variant_labels is required.")

        beta_prior = beta_prior or BetaPrior(
            alpha=biz_case.alpha_prior, beta=biz_case.beta_prior
        )

        num_variants = len(visitors)

        if len(variant_labels) != num_variants:
            raise ValueError(
                f"variant_labels has {len(variant_labels)} entries but visitors has "
                f"{num_variants}. They must be the same length."
            )
        missing = [label for label in variant_labels if label not in biz_case.aovs]
        if missing:
            raise ValueError(
                f"biz_case.aovs has no AOV for {missing}. Give an AOV for every "
                "variant label."
            )

        # (num_variants, n_simulations)
        priors = arm_priors(beta_prior, history, visitors)
        seed = self._call_seed(None)
        samples, weights = weighted_draws(
            visitors, conversions, priors, lift_prior or DEFAULT_LIFT_PRIOR, n_simulations, seed
        )
        n_draws = int(samples.shape[1])
        ess = self._effective_sample_size(weights)
        winners = np.argmax(samples, axis=0)
        prob_best = np.clip(
            np.bincount(winners, weights=weights, minlength=num_variants), 0.0, 1.0
        )

        daily_visitors_per_arm = float(np.mean(visitors)) / biz_case.runtime_days

        # Each arm's mean AOV is an estimate from its own orders, so it is
        # uncertain: sd = aov_cv * AOV / sqrt(orders), independent per arm,
        # with conversions standing in for orders. This is the same model as
        # ContinuousMetricEngine.estimate_monetary_impact_per_variant
        # (se = std / sqrt(n_orders)) with std = aov_cv * AOV. Draws are made
        # once per arm, so every challenger is compared to the same control.
        aov_streams = arm_streams(seed, visitors, conversions, AOV_STREAM)
        aov_draws = [
            self._sample_aov(
                biz_case.aovs[label],
                aov_cv / np.sqrt(max(conversions[k], 1)),
                n_draws,
                aov_streams[k],
            )
            for k, label in enumerate(variant_labels)
        ]

        control_cr = samples[0]
        control_aov = aov_draws[0]

        results = []
        for i in range(1, num_variants):
            variant_label = variant_labels[i]
            variant_cr = samples[i]
            variant_aov = aov_draws[i]

            # Daily revenue difference at equal traffic per arm, each arm
            # valued at its own AOV.
            rev_diff = (
                (variant_cr * variant_aov - control_cr * control_aov)
                * daily_visitors_per_arm
            )

            # Rate-based, so it matches run_probability_analysis.
            beats = (variant_cr > control_cr).astype(float)
            prob_beat_control = float(np.average(beats, weights=weights))
            prob_revenue_better = float(np.average(rev_diff > 0, weights=weights))

            period = biz_case.projection_period
            uplift = period * float(np.average(np.maximum(rev_diff, 0.0), weights=weights))
            risk = period * float(np.average(np.maximum(-rev_diff, 0.0), weights=weights))

            conclusion = self.generate_bayesian_conclusion(
                variant_name=variant_label,
                prob_beat_control=prob_beat_control,
                expected_uplift=uplift,
                expected_risk=risk,
                projection_period=biz_case.projection_period,
                num_challengers=num_variants - 1,
            )

            results.append({
                "variant_index": i,
                "variant_label": variant_label,
                "prob_beat_control": prob_beat_control,
                "prob_revenue_better": prob_revenue_better,
                "prob_best_overall": float(prob_best[i]),
                "expected_uplift": round(uplift, 2),
                "expected_risk": round(risk, 2),
                "expected_total_contribution": round(uplift - risk, 2),
                "conclusion": conclusion,
                "effective_sample_size": ess,
                "prob_beat_control_mc_se": mc_standard_error(weights, beats),
                "prob_best_overall_mc_se": mc_standard_error(
                    weights, (winners == i).astype(float)
                ),
                "n_samples": n_draws,
                "risk_flags": (
                    [RiskFlag.LOW_EFFECTIVE_SAMPLE_SIZE.value]
                    if ess < MIN_EFFECTIVE_SAMPLE_SIZE else []
                ),
            })

        return results

    # ------------------------------------------------------------------
    # Means (roadmap B2; docs/dev/derivations/sequential-means.md, section 6)
    # ------------------------------------------------------------------

    def run_mean_analysis(
        self,
        df: pd.DataFrame,
        kpi: str,
        control_label: str,
        group_col: str = "experience_variant_label",
        unit: AnalysisUnit = AnalysisUnit.PER_VISITOR,
        route: Optional[MeanRoute] = None,
        mean_prior: Optional[NormalInverseGammaPrior] = None,
        beta_prior: Optional[BetaPrior] = None,
        lift_prior: Optional[AnyLiftPrior] = None,
        n_samples: int = 100_000,
        seed: Optional[int] = None,
        look_id: Optional[str] = None,
    ) -> List[BayesianResult]:
        """
        Bayesian comparison of each challenger's mean ``kpi`` with the control's, from rows: one
        row per visitor (``unit`` per visitor, non-buyers as 0) or per order (per transaction,
        zero values dropped). Missing values are dropped. The control comes first and the
        challengers follow in sorted order. Returns one BayesianResult per challenger.

        Model (the route, reported in ``route``): the hurdle model on the logs of the positive
        values ("lognormal") when every arm has no negative value and its positive values pass
        D'Agostino's test on their logs, from 8 of them, at the Sidak level of
        ``foe.continuous.lognormal.check_level``; otherwise the values are modelled as normal
        ("normal"). Each arm gets the reference prior p(mu, sigma^2) proportional to
        1 / sigma^2 on the route's scale, or ``mean_prior``, which needs ``route``; on the
        hurdle route per visitor the share of buyers gets ``beta_prior`` (Beta(1, 1) when None).
        Every challenger's log of its mean over the control's gets ``lift_prior``
        (DEFAULT_LIFT_PRIOR N(0, 1) when None), as importance weights; on the route "normal" a
        draw with a mean at or below 0 has weight 0. A MixtureLiftPrior adds draws as in
        run_probability_analysis.

        Outputs as for conversions, in the metric's unit: prob_beat_control (P(the challenger's
        mean is above the control's)), prob_being_best, expected_uplift and expected_loss (the
        posterior means of the positive and negative parts of the difference of the means), with
        their Monte Carlo standard errors; ci_relative and ci_diff, the equal-tailed posterior
        intervals of the lift and the difference of the means. The model is fixed-horizon.

        Known limits (docs/dev/derivations/sequential-means.md, section 7.5): the route
        "normal" carries Welch's skew, so with unequal arms or unequal tails one tail of
        P(beat control) reaches 10-20% at a nominal 5% on lognormal data (the route chosen there
        is "lognormal", which holds); on heavy tails that are not lognormal, unequal arms
        exceed 5% too. Per transaction every order is taken as an independent unit, so the
        result carries orders_not_clustered: analyse per visitor when a buyer can place more
        than one order.

        Seeds as in run_probability_analysis: every arm draws from its own stream, seeded with
        ``seed`` and the arm's statistics, and analysis_settings.seed reproduces the result.

        Raises:
            ValueError: If a column is missing, control_label is not a variant, there are
                fewer than two variants, mean_prior is given without route, or an arm lacks the
                data its route needs (foe.bayesian.means.choose_route).
        """
        stats, labels, hash_, what = _mean_analysis.rows_input(
            df, kpi, control_label, group_col, unit
        )
        return _mean_analysis.mean_results(
            stats, labels, hash_, what, unit, route, mean_prior, beta_prior, lift_prior,
            n_samples, self._call_seed(seed), look_id,
        )

    def run_mean_analysis_from_sums(
        self,
        sums: pd.DataFrame,
        control_label: str,
        unit: AnalysisUnit = AnalysisUnit.PER_VISITOR,
        route: Optional[MeanRoute] = None,
        mean_prior: Optional[NormalInverseGammaPrior] = None,
        beta_prior: Optional[BetaPrior] = None,
        lift_prior: Optional[AnyLiftPrior] = None,
        n_samples: int = 100_000,
        seed: Optional[int] = None,
        look_id: Optional[str] = None,
    ) -> List[BayesianResult]:
        """
        run_mean_analysis from sums, one row per arm: ``variant_name`` and the columns of
        foe.bayesian.means.SUM_COLUMNS, over the units' values y (per visitor every visitor,
        per transaction every order with a non-zero value):

        - ``units``, ``positive_units`` (y > 0), ``negative_units`` (y < 0);
        - ``sum`` and ``sum_sq``: the sums of y and y^2;
        - ``sum_log``, ``sum_log_sq``, ``sum_log_cube``, ``sum_log_fourth``: the sums of
          log(y)^j over the positive values, j = 1 to 4, which the lognormality check needs.

        The model, priors, outputs and limits are those of run_mean_analysis; the challengers
        follow the control in the frame's order. The result is that of the rows the sums come
        from, up to rounding in the sums (the route is the same, the draws not: each arm's
        stream is keyed to its statistics).

        Raises:
            ValueError: If a column is missing, a variant has more than one row, control_label
                is not a variant, there are fewer than two variants, the counts are
                inconsistent (foe.bayesian.means.stats_from_sums), mean_prior is given without
                route, or an arm lacks the data its route needs.
        """
        stats, labels, hash_, what = _mean_analysis.sums_input(sums, control_label, unit)
        return _mean_analysis.mean_results(
            stats, labels, hash_, what, unit, route, mean_prior, beta_prior, lift_prior,
            n_samples, self._call_seed(seed), look_id,
        )
