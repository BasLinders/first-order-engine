"""
foe.stats.regression.ols_hc3 and FrequentistEngine.run_lin_adjustment against
R: lm(y ~ variant * cc) with sandwich::vcovHC(type = "HC3"), R 4.6.2,
sandwich 3.1.3. Reference values are pinned so the tests don't depend on
statsmodels.

The engine's standard error adds the covariate mean's variance term,
(b_challenger - b_control)^2 sum (x - xbar)^2 / N^2 over the fitted rows
(docs/dev/derivations/lin-unequal-arms.md, section 3.4), to R's HC3 variance;
population_term computes it here from per-arm least-squares slopes.
"""

import math

import numpy as np
import pandas as pd
import pytest

from foe.frequentist import FrequentistEngine
from foe.stats.distributions import norm
from foe.stats.regression import ols_hc3


def lin_frame(seed=3, n=60, const_pre=False, with_nan=False):
    """Three arms, heteroskedastic noise, heterogeneous effect in C."""
    rng = np.random.default_rng(seed)
    v = np.array(["control", "B", "C"] * (n // 3))
    pre = np.zeros(n) if const_pre else np.round(rng.gamma(2.0, 3.0, n), 3)
    y = np.round(5 + 0.4 * pre + (v == "B") * 1.0 + (v == "C") * (0.5 + 0.3 * pre)
                 + rng.normal(0, 1 + pre / 4, n), 3)
    df = pd.DataFrame({"variant": v, "pre": pre, "y": y})
    if with_nan:
        df.loc[[4, 17], "y"] = np.nan
        df.loc[[9], "pre"] = np.nan
    return df


# case -> {variant: (ate, se, two-sided p)}, intercept
R_REF = {
    "heteroskedastic": (dict(lin_frame=dict()), {
        "B": (0.64382053660080396, 0.92498607624869178, 0.48640836468846232),
        "C": (2.4060522206785557, 0.81915860744686786, 0.0033116493690831506),
    }, 8.2573730503687646),
    "missing values": (dict(lin_frame=dict(with_nan=True)), {
        "B": (0.59920298779218062, 0.97990179795763177, 0.54087332024533796),
        "C": (2.5033995412281786, 0.89302845907930517, 0.0050587360667875263),
    }, 8.1540000567492363),
    # Covariate constant: centered column is all zeros, design is rank-deficient.
    "constant covariate": (dict(lin_frame=dict(const_pre=True)), {
        "B": (1.2528999999999992, 0.39626215300709339, 0.0015679949134287453),
        "C": (0.89484999999999959, 0.37978114250840078, 0.018461708322182132),
    }, 4.7706500000000016),
}


def population_term(df, variant, control="control", x_col="pre", y_col="y",
                    variant_col="variant"):
    """(b_variant - b_control)^2 * sum (x - mean x)^2 / N^2 over the complete rows."""
    d = df.dropna(subset=[x_col, y_col, variant_col])
    x = d[x_col].to_numpy(dtype=float)

    def slope(label):
        arm = d[d[variant_col] == label]
        xa = arm[x_col].to_numpy(dtype=float)
        if np.ptp(xa) == 0:
            return 0.0
        return np.polyfit(xa, arm[y_col].to_numpy(dtype=float), 1)[0]

    spread = ((x - x.mean()) ** 2).sum() / len(d) ** 2
    return (slope(variant) - slope(control)) ** 2 * spread


@pytest.mark.parametrize("case", list(R_REF))
def test_lin_adjustment_matches_r(case):
    kwargs, ref, intercept = R_REF[case]
    df = lin_frame(**kwargs["lin_frame"])
    # The R references drop rows without a covariate value (missing="drop"); with no missing
    # covariate value the two settings agree.
    res = FrequentistEngine.run_lin_adjustment(df, "y", "pre", control_label="control",
                                               missing="drop")
    assert [r.variant for r in res] == ["B", "C"]
    for r in res:
        ate, se, p = ref[r.variant]
        se_population = math.sqrt(se**2 + population_term(df, r.variant))
        assert r.absolute_lift == pytest.approx(ate, rel=1e-10)
        assert r.std_err == pytest.approx(se_population, rel=1e-10)
        assert r.p_value == pytest.approx(
            2 * norm.sf(abs(ate / se_population)), rel=1e-9)
        if case == "constant covariate":
            assert r.p_value == pytest.approx(p, rel=1e-9)  # no slopes, R's p
        assert r.relative_lift == pytest.approx(ate / intercept, rel=1e-10)


# --- engine fixes (points of interest in run_lin_adjustment's docstring) -----

def test_lin_accepts_awkward_column_names_and_labels():
    df = lin_frame().rename(
        columns={"variant": "test variant", "pre": "pre value", "y": "order value"})
    df["test variant"] = df["test variant"].replace({"B": "B's arm"})
    res = FrequentistEngine.run_lin_adjustment(
        df, "order value", "pre value", variant_col="test variant", control_label="control"
    )
    by_label = {r.variant: r for r in res}
    ate, se, _ = R_REF["heteroskedastic"][1]["B"]
    se_population = math.sqrt(se**2 + population_term(lin_frame(), "B"))
    assert by_label["B's arm"].absolute_lift == pytest.approx(ate, rel=1e-10)
    assert by_label["B's arm"].std_err == pytest.approx(se_population, rel=1e-10)


def test_lin_ignores_missing_variant_labels():
    df = lin_frame()
    df["variant"] = df["variant"].astype(object)
    df.loc[[2, 5], "variant"] = None
    res = FrequentistEngine.run_lin_adjustment(df, "y", "pre", control_label="control")
    assert [r.variant for r in res] == ["B", "C"]
    assert all(math.isfinite(r.std_err) for r in res)


def test_lin_exactly_fit_variant_is_undefined_and_isolated():
    base = FrequentistEngine.run_lin_adjustment(
        lin_frame(), "y", "pre", control_label="control")
    # Two stray rows placed symmetrically around the covariate mean, so the
    # centering (and with it every other arm's estimate) is unchanged.
    m = lin_frame()["pre"].mean()
    stray = pd.DataFrame({"variant": ["Z", "Z"], "pre": [
                         m - 1.5, m + 1.5], "y": [3.0, 9.0]})
    df = pd.concat([lin_frame(), stray], ignore_index=True)
    res = {r.variant: r for r in FrequentistEngine.run_lin_adjustment(
        df, "y", "pre", control_label="control")}
    z = res["Z"]
    assert math.isnan(z.std_err) and math.isnan(z.p_value)
    assert all(math.isnan(b) for b in z.ci)
    assert z.is_significant is False
    # The other arms' HC3 variances are unchanged; only the covariate mean's
    # term moves, as the stray rows add to the covariate's spread.
    for r in base:
        new = res[r.variant]
        assert math.isfinite(new.std_err)
        assert new.absolute_lift == pytest.approx(r.absolute_lift, rel=1e-9)
        hc3_base = r.std_err**2 - population_term(lin_frame(), r.variant)
        hc3_new = new.std_err**2 - population_term(df, r.variant)
        assert hc3_new == pytest.approx(hc3_base, rel=1e-9)


# --- ols_hc3 ------------------------------------------------------------------

def test_ols_hc3_known_small_case():
    # y = 1 + 2x exactly plus one perturbation; HC3 by hand.
    X = np.column_stack([np.ones(5), [0.0, 1, 2, 3, 4]])
    y = np.array([1.0, 3, 5, 7, 10])
    fit = ols_hc3(X, y)
    pinv = np.linalg.pinv(X)
    h = np.diag(X @ pinv)
    e = y - X @ (pinv @ y)
    cov = pinv @ np.diag((e / (1 - h)) ** 2) @ pinv.T
    np.testing.assert_allclose(fit.params, pinv @ y, rtol=1e-12)
    np.testing.assert_allclose(fit.bse, np.sqrt(np.diag(cov)), rtol=1e-12)
    np.testing.assert_allclose(fit.leverage, h, rtol=1e-12)
    assert fit.rank == 2


def test_ols_hc3_rank_deficient_reports_rank():
    X = np.column_stack([np.ones(6), np.zeros(6), [0.0, 0, 0, 1, 1, 1]])
    fit = ols_hc3(X, np.array([1.0, 2, 3, 4, 5, 7]))
    assert fit.rank == 2
    assert fit.params[1] == 0.0
    assert fit.params[2] == pytest.approx(16 / 3 - 2, rel=1e-12)


@pytest.mark.parametrize("X,y", [
    (np.ones((3, 1)), np.array([1.0, np.nan, 2.0])),
    (np.ones((3, 1)), np.ones(4)),
    (np.ones(3), np.ones(3)),
])
def test_ols_hc3_rejects_bad_input(X, y):
    with pytest.raises(ValueError):
        ols_hc3(X, y)


# --------------------------------------------------------------------------- #
#  Badly scaled columns (roadmap C1.6, docs/dev/design/worked-cases.md 5.4)    #
# --------------------------------------------------------------------------- #


def _exact_least_squares(X, y):
    """Least squares in exact rational arithmetic on the float64 inputs (normal equations)."""
    from fractions import Fraction

    Xf = [[Fraction(float(v)) for v in row] for row in X]
    yf = [Fraction(float(v)) for v in y]
    p = len(Xf[0])
    a = [[sum(r[i] * r[j] for r in Xf) for j in range(p)] for i in range(p)]
    b = [sum(r[i] * t for r, t in zip(Xf, yf)) for i in range(p)]
    for c in range(p):
        piv = next(r for r in range(c, p) if a[r][c] != 0)
        a[c], a[piv], b[c], b[piv] = a[piv], a[c], b[piv], b[c]
        for r in range(p):
            if r != c and a[r][c] != 0:
                f = a[r][c] / a[c][c]
                a[r] = [x - f * z for x, z in zip(a[r], a[c])]
                b[r] -= f * b[c]
    return np.array([float(b[i] / a[i][i]) for i in range(p)])


def _digits(got, want):
    rel = np.abs(got - want) / np.abs(want)
    return float(-np.log10(np.maximum(rel, 1e-16)).min())


def test_ols_hc3_quadratic_on_a_large_scale_keeps_its_digits():
    # Columns 1, x and x^2 with x up to 3e6: an unscaled SVD kept about 6 correct digits.
    rng = np.random.default_rng(11)
    x = np.sort(rng.uniform(0, 3e6, 40))
    X = np.column_stack([np.ones_like(x), x, x * x])
    y = 0.67 + 7.3e-7 * x - 3.2e-15 * x * x + rng.normal(0, 1e-4, x.size)
    res = ols_hc3(X, y)
    assert res.rank == 3
    assert _digits(res.params, _exact_least_squares(X, y)) > 11


def test_ols_hc3_keeps_a_small_scale_column():
    # A covariate stored on a scale 3e-15 of the intercept's: an unscaled SVD dropped it
    # (rank 1) and returned 0 for its coefficient. Columns at or below 1e-15 of the longest
    # stay treated as zero.
    rng = np.random.default_rng(5)
    x = rng.uniform(1, 2, 50) * 3e-15
    X = np.column_stack([np.ones_like(x), x])
    y = 2.0 + 1e15 * x + rng.normal(0, 0.1, x.size)
    res = ols_hc3(X, y)
    assert res.rank == 2
    assert _digits(res.params, _exact_least_squares(X, y)) > 11
