"""
Out-of-fold predictions, averaged over several random splits (roadmap C3.2,
docs/dev/derivations/cross-fitted-adjustment.md, sections 2 and 4).
"""

import copy
from typing import Any

import numpy as np


def out_of_fold_predictions(x: np.ndarray, y: np.ndarray, arms: np.ndarray, learner: Any,
                            folds: int, repeats: int, seed: int) -> np.ndarray:
    """
    Each row's predicted outcome from models that did not train on it, as a deviation from its
    fold's mean prediction, averaged over ``repeats`` random splits. The arm is not shown to the
    model; the folds are drawn within each arm.

    The deviation matters in small samples. A fold's rows are missing from its training set, so a
    fold whose outcomes are high by chance gets a low mean prediction. Without centring, the
    prediction explains that part of the outcomes from the outcomes themselves (up to 40% false
    positives at a nominal 5% with 40 rows, 20 folds and a model that predicts the mean).
    """
    rng = np.random.default_rng(seed)
    total = np.zeros(len(y))
    for _ in range(repeats):
        fold = _draw_folds(arms, folds, rng)
        for k in range(folds):
            out = fold == k
            if out.any():
                g = _predict(learner, x[~out], y[~out], x[out])
                total[out] += g - g.mean()
    return total / repeats


def _draw_folds(arms: np.ndarray, folds: int, rng: np.random.Generator) -> np.ndarray:
    """Folds as equal as possible within each arm; the larger ones at a random place per arm."""
    fold = np.empty(len(arms), dtype=int)
    for arm in np.unique(arms):
        rows = np.flatnonzero(arms == arm)
        fold[rng.permutation(rows)] = (np.arange(len(rows)) + rng.integers(folds)) % folds
    return fold


def _predict(learner: Any, x: np.ndarray, y: np.ndarray, new: np.ndarray) -> np.ndarray:
    """A fresh copy of ``learner`` trained on (x, y): its predictions for ``new``."""
    if len(y) == 0 or (y == y[0]).all():
        return np.zeros(len(new))  # nothing to learn; only deviations from the mean are used
    model = copy.deepcopy(learner)
    fitted = model.fit(x, y)
    model = model if fitted is None else fitted
    if hasattr(model, "predict_proba") and np.isin(y, (0.0, 1.0)).all():
        g = np.asarray(model.predict_proba(new), dtype=float)
        g = g[:, -1] if g.ndim == 2 else g
    else:
        g = np.asarray(model.predict(new), dtype=float)
    if g.shape not in ((len(new),), (len(new), 1)):
        raise ValueError(f"the learner returned predictions of shape {g.shape} for {len(new)} rows.")
    if not np.isfinite(g).all():
        raise ValueError("the learner returned predictions that are not finite.")
    return g.reshape(-1)


__all__ = ["out_of_fold_predictions"]
