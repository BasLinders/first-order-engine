import warnings
from typing import Dict, List, Any, Optional, Tuple

import numpy as np
from foe.stats.distributions import norm

from foe.core.models import (
    BayesianResult,
    BetaPriorSettings,
    BusinessCaseInput,
    ExperimentInput,
    HistorySettings,
    LiftPriorSettings,
)
from foe.core.settings_echo import experiment_settings
from foe.core.wording import fmt_probability

from foe.bayesian.priors import (  # noqa: F401  (re-exported; the public names live here too)
    DEFAULT_LIFT_PRIOR,
    BetaPrior,
    History,
    LiftPrior,
    LiftPriorWidth,
    arm_priors,
    get_beta_prior,
    get_lift_prior,
    mc_margin,
    mc_standard_error,
    prior_prob_positive_lift,
)


# Thresholds of the decision rules the conclusions name (calibration gate §10).
STRONG_THRESHOLD = 0.95
LOSER_THRESHOLD = 0.10


# Streams of one arm: its posterior draws and its AOV draws (run_monetary_projection).
POSTERIOR_STREAM = 0
AOV_STREAM = 1


def arm_streams(
    seed: int, visitors: List[int], conversions: List[int], stream: int
) -> List[np.random.Generator]:
    """
    One generator per arm, seeded from the call's seed and the arm's own data (roadmap C1.4,
    docs/dev/design/property-tests.md section 5): SeedSequence([seed, visitors, conversions, k,
    stream]), with k the number of earlier arms with the same visitors and conversions. An arm
    draws the same values wherever it stands among the arms and whatever its label; arms with
    the same data still draw independently (k), as two posteriors must.
    """
    seen: dict = {}
    out = []
    for n, x in zip(visitors, conversions):
        key = (int(n), int(x))
        k = seen.get(key, 0)
        seen[key] = k + 1
        out.append(np.random.default_rng(
            np.random.SeedSequence([int(seed), key[0], key[1], k, int(stream)])
        ))
    return out


class BayesianEngine:
    """
    The FOE Bayesian Engine handles Beta-Binomial posterior updates,
    Monte Carlo simulations for Probability of Being Best, lift-prior
    importance weighting, and Decision Theory-based monetary risk projections
    with log-normal AOV sampling.

    Priors (docs/dev/derivations/bayesian-priors.md): every arm gets the
    same Beta prior (Beta(1, 1) by default) and every challenger a normal
    prior on its log lift, DEFAULT_LIFT_PRIOR N(0, 1) unless the caller
    passes one. Independent Beta priors alone favour the smaller arm under
    the null (up to 8.4% "Likely better", P(beat control) >= 0.95, at a
    nominal 5%); with the default
    lift prior the rate is at most 5.25% on the calibration grid. History
    (``history=``) is split between the arms in proportion to their visitors,
    so a rate that has drifted since the history favours neither arm.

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

    def _sample_posteriors(
        self,
        visitors: List[int],
        conversions: List[int],
        priors: Tuple[np.ndarray, np.ndarray],
        n_samples: int,
        seed: int,
    ) -> np.ndarray:
        """
        Returns a (num_variants, n_samples) array of Beta posterior samples
        from each arm's (alpha, beta) prior (arm_priors), each arm from its
        own stream (arm_streams), so an arm's draws do not depend on where it
        stands among the arms or on its label.
        """
        visitors_arr = np.array(visitors, dtype=float)
        conversions_arr = np.array(conversions, dtype=float)
        a_post = priors[0] + conversions_arr
        b_post = priors[1] + (visitors_arr - conversions_arr)
        streams = arm_streams(seed, visitors, conversions, POSTERIOR_STREAM)
        return np.stack([
            rng.beta(a, b, size=n_samples) for rng, a, b in zip(streams, a_post, b_post)
        ])

    @staticmethod
    def _compute_joint_lift_weights(
        samples: np.ndarray,
        lift_prior: Optional[LiftPrior],
    ) -> np.ndarray:
        """
        Importance weights for the joint (num_variants, n_samples) posterior
        draws under the lift prior. Weights sum to 1.

        The lift prior is applied independently to every challenger's lift
        vs control, so the joint prior is the *product* of the per-challenger
        densities (a sum in log space). One weight vector is shared by every
        downstream quantity (P(best), P(beat control), uplift, monetary
        projection), so they all describe the same posterior.

        lift_prior=None gives uniform weights, the posterior without a lift
        prior; the public methods pass DEFAULT_LIFT_PRIOR instead of None.
        """
        n_samples = samples.shape[1]
        if lift_prior is None or samples.shape[0] < 2:
            return np.full(n_samples, 1.0 / n_samples)

        log_lift = np.log(samples[1:]) - np.log(samples[0])
        log_w = norm.logpdf(
            log_lift, lift_prior.mean_log_lift, lift_prior.std_log_lift
        ).sum(axis=0)
        w = np.exp(log_w - log_w.max())
        return w / w.sum()

    @staticmethod
    def _effective_sample_size(weights: np.ndarray) -> float:
        """
        Kish effective sample size of normalised importance weights. Equals
        n_samples when weights are uniform; falls as the prior and the data
        disagree. A low ESS means the weighted estimates rest on few draws
        and carry more Monte Carlo error than n_samples suggests.
        """
        return float(1.0 / np.sum(weights ** 2))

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

    @staticmethod
    def _band(prob_beat_control: float) -> str:
        """The label of the decision rule a probability falls under."""
        if prob_beat_control >= STRONG_THRESHOLD:
            return f"Likely better (P \u2265 {STRONG_THRESHOLD:.0%})"
        if prob_beat_control <= LOSER_THRESHOLD:
            return f"Likely worse (P \u2264 {LOSER_THRESHOLD:.0%})"
        return "Inconclusive"

    @staticmethod
    def _multiplicity_note(num_challengers: int) -> str:
        if num_challengers <= 1:
            return ""
        return (
            f" It is one of {num_challengers} challengers, and the probabilities are "
            "not corrected for multiplicity."
        )

    @staticmethod
    def generate_bayesian_conclusion(
        variant_name: str,
        prob_beat_control: float,
        expected_uplift: float,
        expected_risk: float,
        projection_period: int,
        num_challengers: int = 1,
    ) -> str:
        """
        Conclusion of one run_monetary_projection row: the decision rule's label
        (P(beat control) at least 0.95, at most 0.10, or between), the
        probability under the priors used, and the expected gain and loss over
        the projection period. It states the numbers and names no action
        (docs/dev/design/calibrated-statements.md, section 5).
        """
        return (
            f"{BayesianEngine._band(prob_beat_control)}: '{variant_name}' converts "
            f"better than the control with probability {fmt_probability(prob_beat_control)} "
            f"under the priors used. Over the next {projection_period} days the "
            f"expected gain is {expected_uplift:,.0f} and the expected loss is "
            f"{expected_risk:,.0f}."
            + BayesianEngine._multiplicity_note(num_challengers)
        )

    @staticmethod
    def _generate_probability_conclusion(
        variant_name: str,
        prob_beat_control: float,
        prob_being_best: float,
        num_challengers: int = 1,
    ) -> str:
        """
        Conclusion of one run_probability_analysis result, where no monetary
        values are available. Kept separate from generate_bayesian_conclusion
        to avoid formatting rate differences (e.g. 0.003) as currency strings.
        """
        return (
            f"{BayesianEngine._band(prob_beat_control)}: '{variant_name}' converts "
            f"better than the control with probability {fmt_probability(prob_beat_control)} "
            f"under the priors used, and is the best arm with probability "
            f"{fmt_probability(prob_being_best)}."
            + BayesianEngine._multiplicity_note(num_challengers)
        )

    def run_probability_analysis(
        self,
        data: ExperimentInput,
        beta_prior: Optional[BetaPrior] = None,
        lift_prior: Optional[LiftPrior] = None,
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
        as importance weights. prob_beat_control_mc_se and
        prob_being_best_mc_se are the Monte Carlo standard errors of the
        weighted shares; mc_margin(se=...) turns one into a margin.

        Every call draws from its own generators, one per arm, seeded with
        ``seed`` and the arm's visitors and conversions (``arm_streams``), so
        reordering or renaming arms changes no arm's draws; without a seed,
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
        # (num_variants, n_samples)
        samples = self._sample_posteriors(
            visitors, conversions, priors, n_samples, seed)
        control_samples = samples[0]

        weights = self._compute_joint_lift_weights(samples, lift_prior)
        ess = self._effective_sample_size(weights)

        winner_indices = np.argmax(samples, axis=0)
        # Clipped: weights summing to 1 can round to 1 + 1e-15 when one arm wins every draw
        # (C1.4).
        prob_best_overall = np.clip(np.bincount(
            winner_indices, weights=weights, minlength=num_variants
        ), 0.0, 1.0)

        results = []
        for i in range(1, num_variants):
            challenger_samples = samples[i]

            beats = (challenger_samples > control_samples).astype(float)
            prob_beat_control = float(np.average(beats, weights=weights))
            expected_uplift = float(
                np.average(np.maximum(challenger_samples - \
                           control_samples, 0), weights=weights)
            )
            expected_loss = float(
                np.average(np.maximum(control_samples - \
                           challenger_samples, 0), weights=weights)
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
                    n_samples=n_samples,
                    prior_alphas=priors[0].tolist(),
                    prior_betas=priors[1].tolist(),
                    analysis_settings=settings,
                )
            )

        return results

    @staticmethod
    def _prior_settings(
        beta_prior: BetaPrior, lift_prior: LiftPrior, history: Optional[History]
    ) -> Dict[str, Any]:
        """The priors as the settings echo records them."""
        return {
            "beta_prior": BetaPriorSettings(alpha=beta_prior.alpha, beta=beta_prior.beta),
            "lift_prior": LiftPriorSettings(
                mean_log_lift=lift_prior.mean_log_lift,
                std_log_lift=lift_prior.std_log_lift,
            ),
            "history": (
                HistorySettings(
                    conversions=history.conversions,
                    visitors=history.visitors,
                    weight=history.weight,
                )
                if history is not None
                else None
            ),
        }

    def simulate_uplift_distributions(
        self,
        data: ExperimentInput,
        beta_prior: Optional[BetaPrior] = None,
        lift_prior: Optional[LiftPrior] = None,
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
        samples = self._sample_posteriors(
            data.visitors, data.conversions, priors, n_samples, self._call_seed(None)
        )
        weights = self._compute_joint_lift_weights(
            samples, lift_prior or DEFAULT_LIFT_PRIOR)
        idx = self.rng.choice(n_samples, size=n_samples, p=weights)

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
        lift_prior: Optional[LiftPrior] = None,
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
        samples = self._sample_posteriors(
            visitors, conversions, priors, n_simulations, seed)
        weights = self._compute_joint_lift_weights(
            samples, lift_prior or DEFAULT_LIFT_PRIOR)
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
                n_simulations,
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
            uplift = period * \
                float(np.average(np.maximum(rev_diff, 0.0), weights=weights))
            risk = period * \
                float(np.average(np.maximum(-rev_diff, 0.0), weights=weights))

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
                "n_samples": n_simulations,
            })

        return results
