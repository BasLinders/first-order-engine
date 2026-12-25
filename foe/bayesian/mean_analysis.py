"""
The Bayesian model for means behind ``BayesianEngine.run_mean_analysis`` and
``run_mean_analysis_from_sums``: reading the input, the settings echo and the results. The model
itself is in ``foe.bayesian.means``.
"""

from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from foe.bayesian.conclusions import mean_conclusion
from foe.bayesian.draws import (
    MIN_EFFECTIVE_SAMPLE_SIZE,
    credible_level,
    effective_sample_size,
    equal_tailed,
)
from foe.bayesian.means import (
    SUM_COLUMNS,
    ArmStats,
    choose_route,
    stats_from_sums,
    stats_from_values,
    weighted_mean_draws,
)
from foe.bayesian.priors import (
    DEFAULT_LIFT_PRIOR,
    AnyLiftPrior,
    BetaPrior,
    NormalInverseGammaPrior,
    get_beta_prior,
    mc_standard_error,
    prior_settings,
)
from foe.core.input_hash import coded, input_hash, numeric, text_labels
from foe.core.models import (
    AnalysisUnit,
    BayesianResult,
    MeanPriorSettings,
    MeanRoute,
    RiskFlag,
)
from foe.core.models.settings import echo

# What one arm's input reduces to: statistics per arm, labels (control first), input_hash, and
# the words naming the mean in the conclusion.
MeanInput = Tuple[List[ArmStats], List[str], str, str]


def unit_phrase(unit: AnalysisUnit) -> str:
    return "per visitor" if AnalysisUnit(unit) == AnalysisUnit.PER_VISITOR else "per transaction"


def mean_labels(labels: Sequence[str], control_label: str) -> List[str]:
    """The control first, then the other labels in their order."""
    control_label = str(control_label)
    if control_label not in labels:
        raise ValueError(f"control_label '{control_label}' is not one of the variants.")
    out = [control_label] + [lbl for lbl in labels if lbl != control_label]
    if len(out) < 2:
        raise ValueError("The Bayesian model for means needs 2+ variants.")
    return out


def rows_input(
    df: pd.DataFrame, kpi: str, control_label: str, group_col: str, unit: AnalysisUnit,
) -> MeanInput:
    """Rows: the challengers in sorted order, input_hash as ContinuousMetricEngine's."""
    for col in (kpi, group_col):
        if col not in df.columns:
            raise ValueError(f"Column '{col}' is not in df.")
    values = pd.to_numeric(df[kpi], errors="coerce")
    arms_text = text_labels(df[group_col])
    labels = mean_labels(sorted({a for a in arms_text if a is not None}), control_label)
    groups = pd.Series(arms_text, index=df.index)
    stats = [stats_from_values(values[groups == lbl].to_numpy(dtype=float), unit)
             for lbl in labels]
    hash_ = input_hash(
        [coded("arm", arms_text, labels), numeric("outcome", df[kpi])], sort_rows=True
    )
    return stats, labels, hash_, f"{kpi} {unit_phrase(unit)}"


def sums_input(sums: pd.DataFrame, control_label: str, unit: AnalysisUnit) -> MeanInput:
    """One row of SUM_COLUMNS per arm: the challengers in the frame's order."""
    missing = [c for c in ("variant_name", *SUM_COLUMNS) if c not in sums.columns]
    if missing:
        raise ValueError(f"sums has no column {missing}.")
    names = [str(v) for v in sums["variant_name"]]
    if len(set(names)) != len(names):
        raise ValueError("sums must have one row per variant.")
    labels = mean_labels(names, control_label)
    rows = sums.assign(variant_name=names).set_index("variant_name").loc[labels]
    stats = [stats_from_sums(rows.loc[lbl], unit) for lbl in labels]
    hash_ = input_hash([numeric(c, rows[c]) for c in SUM_COLUMNS], sort_rows=False)
    return stats, labels, hash_, unit_phrase(unit)


def mean_results(
    stats: List[ArmStats],
    labels: List[str],
    hash_: str,
    what: str,
    unit: AnalysisUnit,
    route: Optional[MeanRoute],
    mean_prior: Optional[NormalInverseGammaPrior],
    beta_prior: Optional[BetaPrior],
    lift_prior: Optional[AnyLiftPrior],
    n_samples: int,
    seed: int,
    look_id: Optional[str],
) -> List[BayesianResult]:
    """One BayesianResult per challenger (see BayesianEngine.run_mean_analysis)."""
    unit = AnalysisUnit(unit)
    route = choose_route(stats, labels, route, mean_prior)
    beta_prior = beta_prior or get_beta_prior()
    lift_prior = lift_prior or DEFAULT_LIFT_PRIOR
    uses_beta = route == MeanRoute.LOGNORMAL and unit == AnalysisUnit.PER_VISITOR
    priors = prior_settings(beta_prior, lift_prior, None)
    settings = echo(
        hash_,
        look_id=look_id,
        unit=unit,
        route=route,
        mean_prior=MeanPriorSettings(**vars(mean_prior)) if mean_prior is not None else None,
        beta_prior=priors["beta_prior"] if uses_beta else None,
        lift_prior=priors["lift_prior"],
        n_samples=n_samples,
        seed=seed,
    )
    samples, weights = weighted_mean_draws(
        stats, route, unit, mean_prior, beta_prior, lift_prior, n_samples, seed
    )
    ess = effective_sample_size(weights)
    flags = [RiskFlag.LOW_EFFECTIVE_SAMPLE_SIZE] if ess < MIN_EFFECTIVE_SAMPLE_SIZE else []
    if unit == AnalysisUnit.PER_TRANSACTION:
        flags.append(RiskFlag.ORDERS_NOT_CLUSTERED)
    arms = len(labels)
    winners = np.argmax(samples, axis=0)
    prob_best = np.clip(np.bincount(winners, weights=weights, minlength=arms), 0.0, 1.0)
    level = credible_level(arms - 1)
    results = []
    for i in range(1, arms):
        diff = samples[i] - samples[0]
        # A draw with a mean at or below 0 has weight 0 on the route normal; its lift is left
        # out of the quantiles.
        with np.errstate(divide="ignore", invalid="ignore"):
            lift = np.where(samples[0] > 0, samples[i] / samples[0] - 1.0, np.nan)
        beats = (diff > 0).astype(float)
        pbc = float(np.average(beats, weights=weights))
        results.append(BayesianResult(
            variant_label=labels[i],
            control_label=labels[0],
            prob_being_best=float(prob_best[i]),
            prob_beat_control=pbc,
            expected_uplift=float(np.average(np.maximum(diff, 0.0), weights=weights)),
            expected_loss=float(np.average(np.maximum(-diff, 0.0), weights=weights)),
            conclusion=mean_conclusion(labels[i], pbc, float(prob_best[i]), what, arms - 1),
            effective_sample_size=ess,
            prob_beat_control_mc_se=mc_standard_error(weights, beats),
            prob_being_best_mc_se=mc_standard_error(weights, (winners == i).astype(float)),
            n_samples=int(samples.shape[1]),
            prior_alphas=[beta_prior.alpha] * arms if uses_beta else None,
            prior_betas=[beta_prior.beta] * arms if uses_beta else None,
            route=route,
            ci_relative=equal_tailed(lift, weights, level),
            ci_diff=equal_tailed(diff, weights, level),
            credible_level=level,
            analysis_settings=settings,
            risk_flags=flags,
        ))
    return results
