"""
The prediction models FOE brings for cross-fitted adjustment (roadmap C3.2,
docs/dev/derivations/cross-fitted-adjustment.md, section 5). Both follow the protocol any learner
given to ``run_ml_adjustment`` follows: ``fit(X, y)`` and ``predict(X)``, and for 0/1 outcomes
``predict_proba(X)`` when the model has one. Both are deterministic.
"""

from typing import List, Tuple

import numpy as np


class GradientBoosting:
    """
    Gradient-boosted trees of fixed depth on binned covariates: regularised second-order boosting
    (Chen & Guestrin 2016), with leaf values sum(r) / (sum(h) + l2) (eq. (5)), splits that maximise
    the loss reduction (eq. (7) without a cost per leaf), shrinkage (section 2.3) and split points
    at the covariates' percentiles, chosen once per fit (algorithm 2, global proposal). r is the
    negative gradient and h the second derivative of the loss: squared error, or the logistic loss
    when every outcome is 0 or 1.

    Args:
        trees:         Number of trees.
        depth:         Levels of splits in every tree.
        learning_rate: Shrinkage of each tree's leaf values.
        min_leaf:      Fewest training rows on either side of a split.
        bins:          Most bins per covariate.
        l2:            Penalty on the leaf values.
    """

    def __init__(self, trees: int = 60, depth: int = 3, learning_rate: float = 0.1,
                 min_leaf: int = 20, bins: int = 32, l2: float = 1.0):
        self.trees, self.depth, self.learning_rate = trees, depth, learning_rate
        self.min_leaf, self.bins, self.l2 = min_leaf, bins, l2

    def fit(self, X, y) -> "GradientBoosting":
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        n, p = X.shape
        self.logistic_ = bool(np.isin(y, (0.0, 1.0)).all()) and 0.0 < y.mean() < 1.0
        levels = np.linspace(0.0, 1.0, self.bins + 1)[1:-1]
        self.edges_ = [np.unique(np.quantile(X[:, j], levels)) for j in range(p)]
        codes = self._codes(X)
        # Cell of each row and covariate in one (covariate, bin) histogram.
        cells = codes + np.arange(p) * self.bins
        rate = float(y.mean())
        self.start_ = float(np.log(rate / (1.0 - rate))) if self.logistic_ else rate
        score = np.full(n, self.start_)
        ones = np.ones(n)
        self.trees_: List[Tuple[list, list, np.ndarray]] = []
        for _ in range(self.trees):
            if self.logistic_:
                prob = _expit(score)
                r, h = y - prob, prob * (1.0 - prob)
            else:
                r, h = y - score, ones
            node, splits, cuts = np.zeros(n, dtype=np.intp), [], []
            for level in range(self.depth):
                column, cut = self._best_splits(cells, node, r, h, 2**level, p)
                splits.append(column)
                cuts.append(cut)
                node = 2 * node + (codes[np.arange(n), column[node]] > cut[node])
            leaves = 2**self.depth
            total_r = np.bincount(node, r, leaves)
            total_h = np.bincount(node, h, leaves)
            value = np.zeros(leaves)
            used = total_h + self.l2 > 0
            value[used] = self.learning_rate * total_r[used] / (total_h[used] + self.l2)
            self.trees_.append((splits, cuts, value))
            score += value[node]
        return self

    def _best_splits(self, cells, node, r, h, nodes, p):
        """Each node's covariate and last bin that goes left; the last bin of all (no split)
        when no split reduces the loss."""
        shape, size = (nodes, p, self.bins), nodes * p * self.bins
        index = (node[:, None] * (p * self.bins) + cells).ravel()

        def left(weights):
            return np.bincount(index, weights, size).reshape(shape).cumsum(axis=2)

        rows = left(None)
        gl = left(np.repeat(r, p))
        hl = left(np.repeat(h, p)) if self.logistic_ else rows
        g, hh, m = gl[:, :1, -1:], hl[:, :1, -1:], rows[:, :1, -1:]
        allowed = (rows >= self.min_leaf) & (m - rows >= self.min_leaf)
        gain = np.zeros(shape)
        with np.errstate(divide="ignore", invalid="ignore"):
            reduction = (gl**2 / (hl + self.l2) + (g - gl) ** 2 / (hh - hl + self.l2)
                         - g**2 / (hh + self.l2))
        # Differences at rounding level are no reduction.
        floor = 1e-12 * (r @ r)
        allowed &= reduction > floor
        gain[allowed] = reduction[allowed]
        flat = gain.reshape(nodes, -1)
        best = flat.argmax(axis=1)
        split = flat[np.arange(nodes), best] > 0
        return np.where(split, best // self.bins, 0), np.where(split, best % self.bins, self.bins)

    def _codes(self, X) -> np.ndarray:
        return np.column_stack(
            [np.searchsorted(e, X[:, j], side="left") for j, e in enumerate(self.edges_)])

    def _score(self, X) -> np.ndarray:
        codes = self._codes(np.asarray(X, dtype=float))
        rows = np.arange(len(codes))
        score = np.full(len(codes), self.start_)
        for splits, cuts, value in self.trees_:
            node = np.zeros(len(codes), dtype=np.intp)
            for column, cut in zip(splits, cuts):
                node = 2 * node + (codes[rows, column[node]] > cut[node])
            score += value[node]
        return score

    def predict(self, X) -> np.ndarray:
        """Predicted outcomes; for a 0/1 outcome the probabilities of 1."""
        score = self._score(X)
        return _expit(score) if self.logistic_ else score


class RidgeRegression:
    """
    Ridge regression on standardised covariates with an unpenalised intercept. The penalty minimises
    the generalised cross-validation criterion (Golub, Heath & Wahba 1979, eq. (1.4))

        V(l) = (1/n) |(I - A(l)) y|^2 / [(1/n) trace(I - A(l))]^2,

    with A(l) the ridge fit's matrix at penalty n l (eq. (1.5)) plus the intercept's 1/n, over a
    fixed grid of l from 1e-4 to 1e3.
    """

    GRID = np.logspace(-4, 3, 29)

    def fit(self, X, y) -> "RidgeRegression":
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        n = len(y)
        self.centre_, scale = X.mean(axis=0), X.std(axis=0)
        self.scale_ = np.where(scale > 1e-12 * np.abs(X).max(axis=0, initial=0.0), scale, np.inf)
        z = (X - self.centre_) / self.scale_
        self.mean_ = float(y.mean())
        r = y - self.mean_
        w, vectors = np.linalg.eigh(z.T @ z)
        w = np.maximum(w, 0.0)
        c = vectors.T @ (z.T @ r)
        b = c / (w + n * self.GRID[:, None])
        rss = r @ r - 2.0 * b @ c + (b**2) @ w
        free = n - 1.0 - (w / (w + n * self.GRID[:, None])).sum(axis=1)
        v = np.where(free > 0, rss / np.maximum(free, 1e-300) ** 2, np.inf)
        best = int(np.argmin(v))
        self.penalty_ = float(self.GRID[best])
        self.coef_ = vectors @ b[best]
        return self

    def predict(self, X) -> np.ndarray:
        return self.mean_ + (np.asarray(X, dtype=float) - self.centre_) / self.scale_ @ self.coef_


def _expit(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * x))


BUILT_IN = {"boosting": GradientBoosting, "ridge": RidgeRegression}

__all__ = ["BUILT_IN", "GradientBoosting", "RidgeRegression"]
