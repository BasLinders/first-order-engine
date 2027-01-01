"""
Lin's adjustment with several covariates, missing covariate values and the covariate checks
(roadmap B5/C3.1, docs/dev/derivations/regression-adjustment.md).
"""

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from foe.core.models import RiskFlag
from foe.frequentist import FrequentistEngine
from foe.stats.regression_score import binary_arm, lin_score_variance, lin_score_z

run = FrequentistEngine.run_lin_adjustment


def frame(n=3000, p=3, labels=("control", "B", "C"), binary=False, seed=1):
    rng = np.random.default_rng(seed)
    variant = rng.choice(list(labels), n)
    x = np.column_stack([rng.lognormal(0, 0.7, n)] + \
                        [rng.normal(size=n) for _ in range(p - 1)])
    slope = np.where(variant == labels[1], 1.3, 1.0)
    lin = 0.5 * slope * x[:, 0] + 0.3 * x[:, 1:].sum(axis=1)
    if binary:
        prob = np.clip(0.08 + 0.02 * lin, 0.005, 0.995)
        y = (rng.random(n) < prob).astype(float)
    else:
        y = lin + 0.2 * (variant == labels[1]) + \
                         rng.normal(0, 1 + 0.3 * np.abs(x[:, -1]), n)
    df = pd.DataFrame({"variant": variant, "y": y})
    for j in range(p):
        df[f"x{j}"] = x[:, j]
    return df


def hc3_reference(df, names, control="control"):
    """Each arm fitted on its own (Lei & Ding 2021, section 1.2), HC3 per arm written out, plus
    the covariate means' term g' S g; returns {variant: (estimate, std_err)}."""
    x = df[names].to_numpy(float)
    x = x - x.mean(axis=0)
    y = df["y"].to_numpy(float)
    arms = {}
    for a in df["variant"].unique():
        rows = (df["variant"] == a).to_numpy()
        d = np.column_stack([np.ones(rows.sum()), x[rows]])
        inv = np.linalg.inv(d.T @ d)
        beta = inv @ d.T @ y[rows]
        e = y[rows] - d @ beta
        h = np.einsum("ij,jk,ik->i", d, inv, d)
        c = d @ inv[:, 0]
        arms[a] = (beta[0], beta[1:], float((c**2 * e**2 / (1 - h) ** 2).sum()))
    s = x.T @ x / len(y) ** 2
    out = {}
    for a, (m, b, v) in arms.items():
        if a == control:
            continue
        m0, b0, v0 = arms[control]
        g = b - b0
        out[a] = (m - m0, math.sqrt(v + v0 + g @ s @ g))
    return out


def test_several_covariates_match_per_arm_fits_with_hc3_and_the_population_term():
    df = frame()
    names = ["x0", "x1", "x2"]
    ref = hc3_reference(df, names)
    for r in run(df, "y", names, control_label="control"):
        est, se = ref[r.variant]
        assert r.absolute_lift == pytest.approx(est, rel=1e-9)
        assert r.std_err == pytest.approx(se, rel=1e-9)
        assert r.p_value == pytest.approx(2 * stats.norm.sf(abs(est / se)), rel=1e-9)
        assert r.covariates == names


def test_one_covariate_as_a_list_is_the_one_covariate_analysis():
    df = frame(p=1)
    one = run(df, "y", "x0", control_label="control")
    listed = run(df, "y", ["x0"], control_label="control")
    for a, b in zip(one, listed):
        assert a.model_dump() == b.model_dump()


def test_missing_indicator_matches_an_explicit_fill_and_indicator():
    df = frame(p=2)
    rng = np.random.default_rng(5)
    gap = rng.random(len(df)) < 1 / (1 + np.exp(-(df["x0"] - 1.5)))
    df.loc[gap, "x0"] = np.nan
    got = run(df, "y", ["x0", "x1"], control_label="control")
    # The same regression built by hand, with another fill value (Zhao & Ding, Lemma 3).
    manual = df.assign(x0=df["x0"].fillna(7.0), x0_missing=gap.astype(float))
    ref = run(manual, "y", ["x0", "x1", "x0_missing"],
              control_label="control", missing="drop")
    for g, r in zip(got, ref):
        assert g.absolute_lift == pytest.approx(r.absolute_lift, rel=1e-9)
        assert g.std_err == pytest.approx(r.std_err, rel=1e-9)
    assert got[0].covariates == ["x0", "x0 missing", "x1"]


def test_identical_missingness_gets_one_indicator():
    df = frame(p=2)
    df.loc[df.index[::7], ["x0", "x1"]] = np.nan
    (row, _) = run(df, "y", ["x0", "x1"], control_label="control")
    assert row.covariates == ["x0", "x0 missing", "x1"]


def test_drop_leaves_out_rows_without_a_covariate_value():
    # Both covariates missing on the same rows, so each is centred on the same rows either way
    # (a complete covariate is centred on every row with a value, as with one covariate).
    df = frame(p=2)
    df.loc[df.index[::5], ["x0", "x1"]] = np.nan
    dropped = run(df, "y", ["x0", "x1"], control_label="control", missing="drop")
    complete = run(df.dropna(), "y", ["x0", "x1"], control_label="control")
    for a, b in zip(dropped, complete):
        assert a.absolute_lift == pytest.approx(b.absolute_lift, rel=1e-9)
        assert a.covariates == ["x0", "x1"]


def test_imbalance_statistic_is_the_pooled_mahalanobis_distance():
    df = frame(p=2, labels=("control", "B"))
    (row,) = run(df, "y", ["x0", "x1"], control_label="control")
    x = df[["x0", "x1"]].to_numpy(float)
    arm = (df["variant"] == "B").to_numpy()
    n1, n0 = arm.sum(), (~arm).sum()
    d = x[arm].mean(axis=0) - x[~arm].mean(axis=0)
    m = d @ np.linalg.solve(np.cov(x, rowvar=False), d) * n1 * n0 / (n1 + n0)
    assert row.covariate_imbalance_p_value == pytest.approx(
        stats.chi2.sf(m, 2), rel=1e-9)
    assert RiskFlag.COVARIATE_IMBALANCE not in row.risk_flags


def test_a_covariate_moved_by_the_change_is_flagged_and_gates():
    df = frame()
    df["after"] = df["x1"] + 0.3 * (df["variant"] != "control")
    rows = run(df, "y", ["x0", "after"], control_label="control")
    assert all(r.covariate_imbalance_p_value < 0.001 for r in rows)
    assert all(RiskFlag.COVARIATE_IMBALANCE in r.risk_flags for r in rows)
    assert RiskFlag.COVARIATE_IMBALANCE.is_gating


def test_the_outcome_as_a_covariate_is_flagged_as_leakage():
    df = frame()
    df["copy"] = df["y"]
    rows = run(df, "y", ["x0", "copy"], control_label="control")
    assert all(RiskFlag.COVARIATE_LEAKAGE_SUSPECTED in r.risk_flags for r in rows)
    df["near"] = df["y"] + np.random.default_rng(3).normal(0, 0.01, len(df))
    rows = run(df, "y", ["x0", "near"], control_label="control")
    assert all(RiskFlag.COVARIATE_LEAKAGE_SUSPECTED in r.risk_flags for r in rows)
    assert RiskFlag.COVARIATE_LEAKAGE_SUSPECTED.is_gating
    clean = run(df, "y", ["x0", "x1"], control_label="control")
    assert not any(RiskFlag.COVARIATE_LEAKAGE_SUSPECTED in r.risk_flags for r in clean)


def test_many_covariates_against_the_smallest_arm():
    rng = np.random.default_rng(8)
    df = frame(n=600, p=1, labels=("control", "B"))
    for j in range(1, 30):
        df[f"x{j}"] = rng.normal(size=len(df))
    names = [f"x{j}" for j in range(30)]
    (row,) = run(df, "y", names, control_label="control")
    assert RiskFlag.MANY_COVARIATES in row.risk_flags
    (few,) = run(df, "y", names[:3], control_label="control")
    assert RiskFlag.MANY_COVARIATES not in few.risk_flags


def test_binary_outcome_uses_the_score_with_several_covariates():
    df = frame(binary=True, labels=("control", "B"))
    names = ["x0", "x1", "x2"]
    (row,) = run(df, "y", names, control_label="control")
    x = df[names].to_numpy(float)
    x = x - x.mean(axis=0)
    y = df["y"].to_numpy(float)
    b, c = (df["variant"] == "B").to_numpy(), (df["variant"] == "control").to_numpy()
    arm1, arm0 = binary_arm(x[b], y[b]), binary_arm(x[c], y[c])
    spread = x.T @ x / len(y) ** 2
    z0 = lin_score_z(arm1, arm0, 0.0, 1.0, spread)
    assert row.p_value == pytest.approx(2 * stats.norm.sf(abs(z0)), rel=1e-10)
    assert row.ci_relative_method == "scas"
    zc = stats.norm.ppf(0.975)
    assert lin_score_z(arm1, arm0, row.ci[0], 1.0,
                       spread) == pytest.approx(zc, abs=1e-9)
    assert lin_score_z(arm1, arm0, row.ci[1], 1.0,
                       spread) == pytest.approx(-zc, abs=1e-9)
    rate = y[b | c].mean()
    big_n = (b | c).sum()
    unadjusted = rate * (1 - rate) * (1 / b.sum() + 1 / c.sum()) * big_n / (big_n - 1)
    assert row.variance_ratio == pytest.approx(
        lin_score_variance(arm1, arm0, 0.0, 1.0, spread) / unadjusted, rel=1e-10)


def test_restricted_fit_with_several_covariates_is_constrained_least_squares():
    df = frame(binary=True, labels=("control", "B"), p=2)
    x = df[["x0", "x1"]].to_numpy(float)
    x = x - x.mean(axis=0)
    y = df["y"].to_numpy(float)
    b = (df["variant"] == "B").to_numpy()
    a1, a0 = binary_arm(x[b], y[b]), binary_arm(x[~b], y[~b])
    theta, ratio = 0.01, 1.2
    n1 = b.sum()
    design = np.zeros((len(y), 6))
    design[:n1, 0], design[:n1, 1:3] = 1, x[b]
    design[n1:, 3], design[n1:, 4:6] = 1, x[~b]
    target = np.r_[y[b], y[~b]]
    con = np.array([1.0, 0, 0, -ratio, 0, 0])
    kkt = np.block([[2 * design.T @ design, con[:, None]],
                   [con[None, :], np.zeros((1, 1))]])
    sol = np.linalg.solve(kkt, np.r_[2 * design.T @ target, theta])[:6]
    d = a1.m - ratio * a0.m - theta
    lam = d / (a1.a00 + ratio**2 * a0.a00)
    got = np.r_[a1.m - a1.a00 * lam, a1.b - a1.a0 * lam,
                a0.m + ratio * a0.a00 * lam, a0.b + ratio * a0.a0 * lam]
    np.testing.assert_allclose(got, sol, rtol=1e-8, atol=1e-12)


def test_variance_ratio_on_a_continuous_outcome():
    df = frame(labels=("control", "B"))
    (row,) = run(df, "y", ["x0", "x1", "x2"], control_label="control")
    y1 = df.loc[df["variant"] == "B", "y"]
    y0 = df.loc[df["variant"] == "control", "y"]
    welch = y1.var() / len(y1) + y0.var() / len(y0)
    assert row.variance_ratio == pytest.approx(row.std_err**2 / welch, rel=1e-10)
    assert row.variance_ratio < 1


@pytest.mark.parametrize("kwargs, match", [
    (dict(pre_period_kpi=[]), "no covariate"),
    (dict(pre_period_kpi=["x0", "x0"]), "twice"),
    (dict(pre_period_kpi=["x0", "y"]), "also given as a covariate"),
    (dict(pre_period_kpi="x0", missing="mean"), "missing must be"),
])
def test_refusals(kwargs, match):
    with pytest.raises(ValueError, match=match):
        run(frame(p=1), "y", control_label="control", **kwargs)


def test_round_trip_and_hash_covers_every_covariate():
    df = frame()
    (a, _) = run(df, "y", ["x0", "x1"], control_label="control")
    moved = df.assign(x1=df["x1"] + np.where(df.index == 0, 1.0, 0.0))
    (b, _) = run(moved, "y", ["x0", "x1"], control_label="control")
    assert a.analysis_settings.input_hash != b.analysis_settings.input_hash
    assert type(a).model_validate_json(a.model_dump_json()) == a
