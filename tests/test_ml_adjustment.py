"""
Cross-fitted machine-learning adjustment (roadmap C3.2,
docs/dev/derivations/cross-fitted-adjustment.md).
"""

import numpy as np
import pandas as pd
import pytest

from foe import schemas
from foe.core.models import RiskFlag
from foe.frequentist import FrequentistEngine
from foe.stats.cross_fitting import _draw_folds, out_of_fold_predictions
from foe.stats.learners import GradientBoosting, RidgeRegression

run = FrequentistEngine.run_ml_adjustment
lin = FrequentistEngine.run_lin_adjustment
FAST = dict(folds=3, repeats=2, control_label="control")


def frame(n=1200, seed=0, binary=False, effect=0.3, arms=("control", "B")):
    rng = np.random.default_rng(seed)
    x = rng.random((n, 4))
    variant = np.array(arms)[rng.integers(len(arms), size=n)]
    signal = 4 * np.sin(np.pi * x[:, 0] * x[:, 1]) + 8 * (x[:, 2] - 0.5) ** 2
    y = signal + effect * (variant != arms[0]) + rng.normal(0, 0.7, n)
    if binary:
        y = (rng.random(n) < np.clip(signal / 6, 0, 1)).astype(float)
    return pd.DataFrame({"variant": variant, "y": y, **{f"x{j}": x[:, j] for j in range(4)}})


XS = ["x0", "x1", "x2", "x3"]


class Mean:
    """Predicts the training mean."""

    def fit(self, X, y):
        self.m = float(np.mean(y))

    def predict(self, X):
        return np.full(len(X), self.m)


class Recorder:
    """Keeps what every copy was trained on."""

    log = []

    def fit(self, X, y):
        self.train = X[:, 0].copy()
        return self

    def predict(self, X):
        Recorder.log.append((self.train, X[:, 0].copy()))
        return X[:, 0]


# --- Learners -------------------------------------------------------------------


def test_one_tree_by_hand():
    """Eight rows, one split: outcomes -1 and 1 around a mean of 0; leaf = rate * sum / (n + l2)."""
    x = np.arange(8.0)[:, None]
    y = np.r_[-np.ones(4), np.ones(4)] * 2.0
    model = GradientBoosting(trees=1, depth=1, learning_rate=0.5, min_leaf=1, bins=8, l2=1.0).fit(x, y)
    assert model.predict(x) == pytest.approx(np.r_[-np.ones(4), np.ones(4)] * 0.5 * 8 / 5)
    # A covariate that says nothing, or too few rows on a side: the mean.
    flat = GradientBoosting(trees=3, min_leaf=1).fit(np.zeros((8, 1)), y)
    assert flat.predict(x) == pytest.approx(np.zeros(8), abs=1e-12)
    small = GradientBoosting(trees=3, min_leaf=5).fit(x, y)
    assert small.predict(x) == pytest.approx(np.zeros(8), abs=1e-12)


def test_logistic_tree_by_hand():
    """First Newton step at rate 1/2: leaf = rate * sum(y - 1/2) / (n/4 + l2)."""
    x, y = np.arange(8.0)[:, None], np.r_[0, 0, 0, 1, 0, 1, 1, 1.0]
    model = GradientBoosting(trees=1, depth=1, learning_rate=1.0, min_leaf=4, bins=8, l2=1.0).fit(x, y)
    step = 1.0 / (4 * 0.25 + 1.0)
    expected = 1 / (1 + np.exp(-np.r_[-np.ones(4), np.ones(4)] * step))
    assert model.predict(x) == pytest.approx(expected)


def test_boosting_learns_an_interaction_and_ridge_does_not():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4000, 3))
    y = np.sign(x[:, 0] * x[:, 1])
    r2 = [1 - np.mean((y[2000:] - m.fit(x[:2000], y[:2000]).predict(x[2000:])) ** 2)
          for m in (GradientBoosting(), RidgeRegression())]
    assert r2[0] > 0.5 > 0.05 > r2[1]


def test_ridge_matches_the_normal_equations_and_gcv():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(60, 5)) * [1, 10, 0.1, 1, 1] + 3
    y = x @ [1, 0, 2, 0, 0] + rng.normal(size=60)
    model = RidgeRegression().fit(x, y)
    z = np.column_stack([np.ones(60), (x - x.mean(0)) / x.std(0)])

    def fit(penalty):
        a = z @ np.linalg.solve(z.T @ z + 60 * penalty * np.diag([0, 1, 1, 1, 1, 1]), z.T)
        resid = y - a @ y
        return a @ y, resid @ resid / 60 / ((60 - np.trace(a)) / 60) ** 2

    scores = [fit(q)[1] for q in RidgeRegression.GRID]
    assert model.penalty_ == RidgeRegression.GRID[int(np.argmin(scores))]
    assert model.predict(x) == pytest.approx(fit(model.penalty_)[0])


def test_ridge_with_constant_and_duplicate_covariates():
    rng = np.random.default_rng(2)
    a = rng.normal(size=100)
    x = np.column_stack([a, a, np.full(100, 7.0)])
    assert np.isfinite(RidgeRegression().fit(x, a).predict(x)).all()


# --- Cross-fitting ---------------------------------------------------------------


def test_folds_are_balanced_within_arms():
    arms = np.repeat([0, 1, 2], [103, 11, 2])
    fold = _draw_folds(arms, 5, np.random.default_rng(0))
    for a, n in ((0, 103), (1, 11), (2, 2)):
        counts = np.bincount(fold[arms == a], minlength=5)
        assert counts.sum() == n and counts.max() - counts.min() <= 1


def test_no_row_is_predicted_by_a_model_that_saw_it():
    Recorder.log = []
    x = np.arange(50.0)[:, None]
    out_of_fold_predictions(x, x[:, 0] % 7, np.repeat([0, 1], 25), Recorder(), 5, 3, 0)
    assert len(Recorder.log) == 15
    for train, new in Recorder.log:
        assert not set(train) & set(new) and len(train) + len(new) == 50


def test_predictions_are_centred_within_folds():
    """A model that predicts the mean would otherwise trace each fold's own outcomes."""
    rng = np.random.default_rng(0)
    y = rng.normal(size=60)
    g = out_of_fold_predictions(np.zeros((60, 1)), y, np.repeat([0, 1], 30), Mean(), 10, 5, 0)
    assert np.abs(g).max() < 1e-12


# --- run_ml_adjustment ------------------------------------------------------------


def test_is_lin_adjustment_on_the_prediction():
    df = frame()
    (row,) = run(df, "y", XS, **FAST)
    order = np.lexsort([df[c] for c in XS[::-1]] + [df["y"], (df["variant"] != "control")])
    d = df.iloc[order].reset_index(drop=True)
    x = d[XS].to_numpy() - d[XS].to_numpy().mean(axis=0)
    arms = (d["variant"] != "control").to_numpy().astype(int)
    d["g"] = out_of_fold_predictions(x, d["y"].to_numpy(), arms, GradientBoosting(), 3, 2, 0)
    (ref,) = lin(d, "y", "g", control_label="control")
    for name in ("p_value", "absolute_lift", "std_err", "variance_ratio", "ci", "ci_relative"):
        assert getattr(row, name) == pytest.approx(getattr(ref, name), rel=1e-9)
    assert row.covariates == ["prediction"] and row.model_inputs == XS


def test_gains_on_a_curved_relation():
    df = frame(3000)
    (ml,), (li,) = run(df, "y", XS, **FAST), lin(df, "y", XS, control_label="control")
    assert ml.variance_ratio < 0.6 * li.variance_ratio
    assert ml.prediction_r2 > 0.6
    assert abs(ml.absolute_lift - 0.3) < 4 * ml.std_err


@pytest.mark.parametrize("binary", [False, True])
def test_row_order_labels_and_index_do_not_matter(binary):
    df = frame(600, binary=binary)
    (a,) = run(df, "y", XS, **FAST)
    (b,) = run(df.sample(frac=1, random_state=3), "y", XS, **FAST)
    assert a == b
    renamed = df.rename(columns={"x0": "prediction"})
    (c,) = run(renamed, "y", ["prediction"] + XS[1:], **FAST)
    assert c.p_value == a.p_value and c.covariates == ["prediction_"]


def test_seed_changes_the_split_and_repeats_damp_it():
    df = frame(400)

    def spread(repeats):
        return np.std([run(df, "y", XS, learner="ridge", folds=2, repeats=repeats, seed=s,
                           control_label="control")[0].absolute_lift for s in range(12)])

    assert spread(8) < 0.7 * spread(1)


def test_settings_and_hash():
    df = frame(300)
    (row,) = run(df, "y", XS, learner=Mean(), look_id="day 1", seed=4, **FAST)
    s = row.analysis_settings
    assert (s.learner, s.folds, s.repeats, s.seed, s.look_id) == ("Mean", 3, 2, 4, "day 1")
    assert RiskFlag.FIXED_HORIZON_PEEKING in row.risk_flags
    assert s.input_hash == lin(df, "y", XS, control_label="control")[0].analysis_settings.input_hash
    assert schemas.from_json("MLAdjustmentRow", schemas.to_json([row])) == [row]


def test_a_useless_model_gives_the_unadjusted_result():
    df = frame(500)
    (row,) = run(df, "y", XS, learner=Mean(), **FAST)
    a, b = (df.loc[df["variant"] == v, "y"] for v in ("B", "control"))
    assert row.absolute_lift == pytest.approx(a.mean() - b.mean())
    assert row.variance_ratio == pytest.approx(1.0, abs=0.01)
    assert row.prediction_r2 == pytest.approx(0.0, abs=1e-9)


def test_binary_outcome_uses_probabilities():
    class Classifier:
        def fit(self, X, y):
            self.m = y.mean()
            return self

        def predict(self, X):
            raise AssertionError("predict_proba is preferred")

        def predict_proba(self, X):
            p = np.clip(self.m + 0.1 * X[:, 0], 0, 1)
            return np.column_stack([1 - p, p])

    df = frame(800, binary=True)
    (row,) = run(df, "y", XS, learner=Classifier(), **FAST)
    assert row.ci_relative_method == "scas" and 0 < row.p_value <= 1


def test_linear_covariates_join_the_regression():
    df = frame(600)
    (row,) = run(df, "y", XS, linear_covariates="x2", **FAST)
    assert row.covariates == ["prediction", "x2"]


def test_missing_values_and_several_arms():
    df = frame(900, arms=("control", "B", "C"))
    df.loc[df.index[::7], "x1"] = np.nan
    df.loc[df.index[::50], "y"] = np.nan
    df.loc[df.index[::60], "variant"] = None
    rows = run(df, "y", XS, **FAST)
    assert [r.variant for r in rows] == ["B", "C"]
    assert rows[0].model_inputs == ["x0", "x1", "x1 missing", "x2", "x3"]
    assert all(np.isfinite(r.std_err) for r in rows) and rows[0].alpha < 0.05


def test_imbalance_is_checked_on_the_inputs():
    df = frame(800)
    df["x3"] += 0.3 * (df["variant"] == "B")
    (row,) = run(df, "y", XS, learner=Mean(), **FAST)
    assert RiskFlag.COVARIATE_IMBALANCE in row.risk_flags and row.covariate_imbalance_p_value < 1e-3
    (fine,) = run(frame(800), "y", XS, **FAST)
    assert fine.risk_flags == []


def test_leakage():
    df = frame(800)
    df["copy"] = df["y"]
    (row,) = run(df, "y", XS + ["copy"], learner=Mean(), **FAST)
    assert RiskFlag.COVARIATE_LEAKAGE_SUSPECTED in row.risk_flags
    df["copy"] = 2 * df["y"] + 1
    (row,) = run(df, "y", ["copy"], learner="ridge", **FAST)
    assert RiskFlag.COVARIATE_LEAKAGE_SUSPECTED in row.risk_flags


def test_a_stray_label_does_not_stop_the_others():
    df = frame(600)
    df.loc[df.index[:2], "variant"] = "stray"
    rows = {r.variant: r for r in run(df, "y", XS, **FAST)}
    assert np.isnan(rows["stray"].std_err) and np.isfinite(rows["B"].std_err)


def test_constant_outcome():
    df = frame(200)
    df["y"] = 0.0
    (row,) = run(df, "y", XS, **FAST)
    assert row.prediction_r2 is None and row.p_value == 1.0


@pytest.mark.parametrize("change, message", [
    (dict(learner="forest"), "learner must be one of"),
    (dict(learner=Mean), "not a class"),
    (dict(learner=object()), "fit"),
    (dict(folds=1), "folds"),
    (dict(repeats=0), "repeats"),
    (dict(seed=None), "seed"),
    (dict(folds=400), "too few"),
    (dict(linear_covariates=["other"]), "among covariates"),
    (dict(covariates=[]), "names no covariate"),
    (dict(covariates=["y"]), "also given as a covariate"),
    (dict(control_label="A"), "not found"),
])
def test_refusals(change, message):
    kw = {"covariates": XS, **FAST, **change}
    with pytest.raises(ValueError, match=message):
        run(frame(200), "y", kw.pop("covariates"), **kw)


@pytest.mark.parametrize("bad, message", [(lambda X: np.zeros(3), "shape"),
                                          (lambda X: np.full(len(X), np.nan), "finite")])
def test_bad_predictions_are_refused(bad, message):
    learner = Mean()
    learner.predict = bad
    with pytest.raises(ValueError, match=message):
        run(frame(200), "y", XS, learner=learner, **FAST)
