"""Cross-fitted machine-learning adjustment of user-level outcomes (roadmap C3.2)."""

from typing import Any, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from foe.core.input_hash import coded, input_hash, numeric
from foe.core.models import AlternativeHypothesis, RiskFlag
from foe.core.models.flags import ordered_flags
from foe.core.models.rows import MLAdjustmentRow
from foe.frequentist.adjustment import run_lin_adjustment
from foe.frequentist.covariates import (
    IMBALANCE_ALPHA,
    check_covariates,
    covariate_columns,
    covariate_imbalance_p,
    equals_outcome,
)
from foe.stats.cross_fitting import out_of_fold_predictions
from foe.stats.learners import BUILT_IN

PREDICTION = "prediction"


def run_ml_adjustment(
    df: pd.DataFrame,
    target_kpi: str,
    covariates: Union[str, Sequence[str]],
    learner: Any = "boosting",
    variant_col: str = "variant",
    alpha: float = 0.05,
    control_label: Optional[str] = None,
    alternative: AlternativeHypothesis = AlternativeHypothesis.TWO_SIDED,
    look_id: Optional[str] = None,
    linear_covariates: Optional[Union[str, Sequence[str]]] = None,
    folds: int = 5,
    repeats: int = 5,
    seed: int = 0,
) -> List[MLAdjustmentRow]:
    """
    Adjusts each challenger's effect for a model's prediction of the outcome
    (Guo et al. 2021, algorithm 1; derivation in
    docs/dev/derivations/cross-fitted-adjustment.md). The model may find
    curves and interactions that run_lin_adjustment, which is linear in the
    covariates, leaves in the noise.

    The users are split at random into folds. Each fold's outcomes are
    predicted by a model trained on the other folds, which is not shown the
    variant. The prediction, averaged over several random splits, is then the
    covariate of run_lin_adjustment's regression, whose test, intervals
    and estimand are kept: HC3 plus the covariate mean's variance, and for 0/1
    outcomes the skewness-corrected score. No user is predicted by a model
    that trained on them. Without that, a flexible model predicts the
    effect itself and the adjustment removes it, so there is no option to
    turn it off. A prediction from a model trained without the experiment's
    outcomes can go into run_lin_adjustment as a covariate.

    The model need not be right: a poor one explains little and the
    result is close to the unadjusted one. With few users or a relation close
    to linear, run_lin_adjustment does as well (section 6.2 of the note).
    Choose between the two before looking at the results.

    Args:
        df:                User-level DataFrame, one row per user. A user with two
                           rows can train the model that predicts them;
                           check_units finds such users.
        target_kpi:        Outcome column.
        covariates:        The model's inputs: one or more numeric columns fixed
                           before assignment (pre-period metrics, attributes at
                           entry).
        learner:           "boosting" (default; shallow trees), "ridge"
                           (linear, for few rows or many covariates), or any
                           object with fit(X, y) and predict(X). A 0/1 outcome
                           uses predict_proba(X) when the object has it (the
                           last column, if it returns several). Every fit uses a
                           deep copy. X holds the covariates less their means.
                           Fix the object's own random seed for a reproducible
                           result.
        variant_col:       Variant assignment column.
        alpha:             Family-wise significance level, before Dunnett's
                           correction across challengers.
        control_label:     Value of variant_col that is the control; when
                           omitted, the alphabetically first label.
        alternative:       Direction of the test (challenger vs control).
        look_id:           Your identifier for this look at the data; set it only
                           when the data are analysed more than once.
        linear_covariates: Columns among covariates that also enter the
                           regression next to the prediction, such as the same
                           metric in the pre-period. Keep the list short: every
                           covariate costs some precision.
        folds:             Folds of each random split, at least 2.
        repeats:           Random splits whose predictions are averaged. More
                           make the result depend less on the seed; the time
                           grows in proportion (folds x repeats fits).
        seed:              Seed of the splits. The same data and seed give the
                           same result, in any order of the rows. Do not try
                           several seeds and choose.

    Returns one MLAdjustmentRow per challenger, with run_lin_adjustment's
    fields, the model's inputs and prediction_r2, the out-of-fold share of
    the outcome's variance explained. variance_ratio shows what the adjustment
    gained over no adjustment.

    Missing covariate values are set to 0 with a "<column> missing" indicator
    as an extra input. Rows without an outcome or variant are left out.

    risk_flags: run_lin_adjustment's. covariate_imbalance (gating) tests the
    model's inputs, not the prediction. covariate_leakage_suspected (gating)
    is raised when an input equals the outcome on every row of an arm, or the
    regression on the prediction explains 99% of the control's variance.

    analysis_settings echoes the learner, folds, repeats and seed. Its
    input_hash equals run_lin_adjustment's for the same columns.
    """
    names = [covariates] if isinstance(covariates, str) else list(covariates)
    check_covariates(df, names, target_kpi, "covariates")
    linear = ([] if linear_covariates is None else [linear_covariates]
              if isinstance(linear_covariates, str) else list(linear_covariates))
    if len(set(linear)) != len(linear) or not set(linear) <= set(names):
        raise ValueError(f"linear_covariates must be distinct columns among covariates: {linear}.")
    model, learner_name = _learner(learner)
    for name, value, least in (("folds", folds, 2), ("repeats", repeats, 1), ("seed", seed, 0)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < least:
            raise ValueError(f"{name} must be a whole number of at least {least}; got {value!r}.")

    variants = sorted(df[variant_col].dropna().unique())
    if control_label is not None and control_label not in variants:
        raise ValueError(
            f"control_label '{control_label}' not found in '{variant_col}'; available: {variants}."
        )
    if not variants:
        return []
    baseline = variants[0] if control_label is None else control_label
    arms = [baseline] + [v for v in variants if v != baseline]
    roles = [coded("arm", df[variant_col], arms), numeric("outcome", df[target_kpi])] + (
        [numeric("covariate", df[names[0]])] if len(names) == 1
        else [numeric(f"covariate {j}", df[c]) for j, c in enumerate(names, start=1)]
    )
    # Folds are drawn by position, so the rows are put in an order that depends on their values only.
    df = df.iloc[np.lexsort([c.values for c in reversed(roles)])]
    used = df[[target_kpi, variant_col]].notna().all(axis=1).to_numpy()
    d = df.loc[used]
    if len(d) < 2 * folds:
        raise ValueError(f"{len(d)} complete rows are too few for {folds} folds.")
    x, inputs = covariate_columns(df, d, names, used)
    y = d[target_kpi].to_numpy(dtype=float)
    arm_ids = d[variant_col].to_numpy()
    codes = coded("arm", arm_ids, arms).values.astype(int)
    g = out_of_fold_predictions(x, y, codes, model, folds, repeats, seed)
    spread = float(y.std())
    if g.std() <= 1e-9 * spread:
        g = np.zeros(len(g))  # the same prediction for everyone, up to rounding

    label = PREDICTION
    while label in (target_kpi, variant_col, *names):
        label += "_"
    frame = df[[variant_col, target_kpi, *linear]].copy()
    frame[label] = np.nan
    frame.loc[used, label] = g
    rows = run_lin_adjustment(
        frame, target_kpi, [label, *linear], variant_col, alpha, control_label, alternative, look_id
    )

    present = [a for a in arms if (arm_ids == a).any()]
    imbalance_p = covariate_imbalance_p(x, arm_ids, present) if baseline in present else None
    imbalanced = imbalance_p is not None and imbalance_p < IMBALANCE_ALPHA
    leak = equals_outcome(d, names, target_kpi, arm_ids, present)
    r2 = 1.0 - float(((y - y.mean() - g) ** 2).sum()) / float(((y - y.mean()) ** 2).sum()) \
        if spread > 0 else None
    data_hash = input_hash(roles, sort_rows=True)
    results = []
    for row in rows:
        flags = [f for f in row.risk_flags if f != RiskFlag.COVARIATE_IMBALANCE]
        flags += [RiskFlag.COVARIATE_IMBALANCE] if imbalanced else []
        if leak and RiskFlag.COVARIATE_LEAKAGE_SUSPECTED not in flags:
            flags.append(RiskFlag.COVARIATE_LEAKAGE_SUSPECTED)
        settings = row.analysis_settings.model_copy(update=dict(
            input_hash=data_hash, learner=learner_name, folds=int(folds), repeats=int(repeats),
            seed=int(seed),
        ))
        fields = {name: getattr(row, name) for name in type(row).model_fields}
        fields.update(
            risk_flags=ordered_flags(flags), analysis_settings=settings,
            covariate_imbalance_p_value=imbalance_p, model_inputs=inputs, prediction_r2=r2,
        )
        results.append(MLAdjustmentRow(**fields))
    return results


def _learner(learner: Any):
    """The model to copy for every fit, and its name for the settings echo."""
    if isinstance(learner, str):
        if learner not in BUILT_IN:
            raise ValueError(f"learner must be one of {sorted(BUILT_IN)} or an object with fit and "
                             f"predict; got '{learner}'.")
        return BUILT_IN[learner](), learner
    if isinstance(learner, type) or not all(
            callable(getattr(learner, m, None)) for m in ("fit", "predict")):
        raise ValueError("learner must be an object (not a class) with fit(X, y) and predict(X).")
    return learner, type(learner).__name__


__all__ = ["run_ml_adjustment"]
