"""
Settings echo, input hash and look_id (roadmap item A5; design note
docs/dev/design/settings-echo.md).
"""

import hashlib
import json
import re
import struct
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from foe import schemas
from foe.bayesian import BayesianEngine, get_lift_prior
from foe.continuous import ContinuousMetricEngine
from foe.core.input_hash import arm_counts_hash, coded, input_hash, numeric, segment
from foe.core.models import (
    AlternativeHypothesis,
    AnalysisSettings,
    ContinuousMetricConfig,
    Correction,
    ExperimentInput,
    FrequentistResult,
    RiskFlag,
)
from foe.core.version import __version__
from foe.frequentist import BoschlooEngine, FrequentistEngine, apply_dunnett
from foe.frequentist.risk import assess_risk
from foe.interaction import InteractionEngine
from foe.sequential import GSDEngine, SequentialEngine
from foe.sequential import TestType as TrajectoryType
from foe.srm import SRMEngine

ROOT = Path(__file__).resolve().parents[1]
PEEK = RiskFlag.FIXED_HORIZON_PEEKING


def experiment(**kw):
    base = dict(visitors=[150, 150], conversions=[12, 17])
    base.update(kw)
    return ExperimentInput(**base)


def lin_frame(seed=0, n=300):
    rng = np.random.default_rng(seed)
    pre = rng.normal(10, 2, n)
    variant = np.repeat(["ctrl", "B", "C"], n // 3)
    y = pre * 0.5 + (variant == "B") * 0.4 + rng.normal(0, 1, n)
    return pd.DataFrame({"variant": variant, "y": y, "pre": pre})


def continuous_frame(seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "g": np.repeat(["A", "B"], 60),
        "rev": np.r_[rng.gamma(2, 10, 60), rng.gamma(2, 11, 60)],
    })


def trajectory_frame():
    rows = []
    for d in range(3):
        date = pd.Timestamp("2026-01-01") + pd.Timedelta(days=d)
        rows += [
            {"measurement_date": date, "variant_name": "Control",
             "visitors": 1000 * (d + 1), "conversions": 100 * (d + 1)},
            {"measurement_date": date, "variant_name": "B",
             "visitors": 1000 * (d + 1), "conversions": 105 * (d + 1)},
        ]
    return pd.DataFrame(rows)


def interaction_frame():
    return pd.DataFrame({
        "t1": ["A", "A", "B", "B"], "t2": ["A", "B", "A", "B"],
        "visitors": [1000] * 4, "conversions": [50, 60, 55, 70],
    })


# --- Version -----------------------------------------------------------------


def test_version_matches_pyproject():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r'^version = "([^"]+)"', text, re.M).group(1) == __version__


# --- Every result carries the echo ---------------------------------------------


def all_results():
    data = experiment(visitors=[100, 100, 100], conversions=[10, 12, 14])
    yield "frequentist", FrequentistEngine.run_synthesis(data)[0]
    # Small arms: Boschloo's exact intervals take seconds at 100 visitors an arm.
    yield "boschloo", BoschlooEngine().run(experiment(visitors=[30] * 3, conversions=[3, 4, 5]))[0]
    yield "bayesian", BayesianEngine(seed=1).run_probability_analysis(data, n_samples=2000)[0]
    yield "risk", assess_risk(0.01)
    yield "continuous", ContinuousMetricEngine.run_comparison_suite(
        continuous_frame(), ContinuousMetricConfig(kpi="rev", group_col="g")
    )
    yield "lin", FrequentistEngine.run_lin_adjustment(lin_frame(), "y", "pre", control_label="ctrl")[0]
    yield "srm", SRMEngine.calculate_chi_squared([500, 520], [1, 1])
    yield "segments", SRMEngine().diagnose_segments(
        pd.DataFrame({"v": np.repeat(["A", "B"], 50), "dev": np.tile(["m", "d"], 50)}),
        ["dev"], "v", [1, 1],
    )[0]
    yield "interaction", InteractionEngine().run_interaction_analysis(interaction_frame(), ["t1", "t2"])[0][0]
    yield "screen", InteractionEngine().screen_pairwise_interactions(interaction_frame(), ["t1", "t2"])[0][0]
    yield "sequential", SequentialEngine().process_test_trajectory(
        trajectory_frame(), TrajectoryType.MULTI_SAMPLE, tau=0.0004, alpha=0.05, beta=0.2, num_variants=2
    )[0]
    yield "sequential_one_sample", SequentialEngine().process_test_trajectory(
        trajectory_frame(), TrajectoryType.ONE_SAMPLE, tau=0.0004, alpha=0.05, beta=0.2,
        baseline_cr=0.1, max_visitors=10_000,
    )[0]
    yield "gsd", GSDEngine().process_test_trajectory(
        trajectory_frame(), TrajectoryType.MULTI_SAMPLE, alpha=0.05, max_visitors=10_000
    )[0]


def settings_of(result) -> AnalysisSettings:
    assert isinstance(result.analysis_settings, AnalysisSettings)
    return result.analysis_settings


# Fields each method sets; every other optional field must be None.
EXPECTED_FIELDS = {
    "frequentist": {"alpha", "alpha_per_comparison", "correction", "alternative", "reduction_factor"},
    "boschloo": {"alpha", "alpha_per_comparison", "correction", "alternative"},
    "bayesian": {"beta_prior", "lift_prior", "n_samples", "seed"},
    "risk": {"alpha", "alpha_per_comparison", "correction", "alternative", "power", "prior_probability"},
    "continuous": {"alpha", "alpha_per_comparison", "correction", "approach", "unit",
                   "count_max_unique", "count_max_unique_ratio", "zero_inflation_threshold"},
    "lin": {"alpha", "alpha_per_comparison", "correction", "alternative"},
    "srm": {"alpha", "alpha_per_comparison", "correction", "expected_ratio"},
    "segments": {"alpha", "alpha_per_comparison", "correction", "expected_ratio"},
    "interaction": {"alpha", "alpha_per_comparison", "correction"},
    "screen": {"alpha", "alpha_per_comparison", "correction"},
    "sequential": {"alpha", "alpha_per_comparison", "correction", "alternative", "tau",
                   "type_ii_error"},
    "sequential_one_sample": {"alpha", "alpha_per_comparison", "correction", "alternative",
                              "tau", "type_ii_error", "max_visitors", "baseline_rate"},
    "gsd": {"alpha", "alpha_per_comparison", "correction", "alternative", "max_visitors",
            "spending_function"},
}
ALWAYS = {"input_hash", "foe_version", "look_id"}


@pytest.mark.parametrize("name,result", list(all_results()), ids=lambda x: x if isinstance(x, str) else "")
def test_every_result_echoes_exactly_its_settings(name, result):
    s = settings_of(result)
    assert re.fullmatch(r"[0-9a-f]{64}", s.input_hash)
    assert s.foe_version == __version__
    filled = {k for k, v in s.model_dump().items() if v is not None}
    assert filled - ALWAYS == EXPECTED_FIELDS[name]


def test_old_json_without_settings_validates_as_none():
    r = FrequentistEngine.run_synthesis(experiment())[0]
    raw = json.loads(r.model_dump_json())
    del raw["analysis_settings"]
    assert FrequentistResult.model_validate_json(
        json.dumps(raw)).analysis_settings is None


# --- The echo is truthful ------------------------------------------------------


def test_frequentist_echo_matches_the_decision():
    data = experiment(
        visitors=[2000] * 4, conversions=[100, 120, 130, 90],
        confidence_level=0.9, alternative="greater", reduction_factor=1.3,
    )
    for r in FrequentistEngine.run_synthesis(data):
        s = r.analysis_settings
        assert s.alpha == pytest.approx(0.1)
        assert s.alpha_per_comparison == pytest.approx(
            apply_dunnett(0.1, [2000] * 4, AlternativeHypothesis.GREATER))
        assert 1 - 0.9 ** (1 / 3) < s.alpha_per_comparison < 0.1
        assert s.correction == Correction.DUNNETT
        assert s.alternative == "greater"
        assert s.reduction_factor == 1.3
        assert r.is_significant == (r.p_value < s.alpha_per_comparison)


def test_two_arms_have_no_correction_and_boschloo_alpha_agrees():
    data = experiment()
    s = FrequentistEngine.run_synthesis(data)[0].analysis_settings
    assert s.correction == Correction.NONE and s.alpha_per_comparison == pytest.approx(
        0.05)
    data3 = experiment(visitors=[30] * 3, conversions=[3, 4, 5])
    b = BoschlooEngine().run(data3)[0]
    assert b.analysis_settings.alpha_per_comparison == b.alpha


def test_bayesian_echo_matches_the_call():
    lp = get_lift_prior(5.0, "narrow")
    r = BayesianEngine(seed=3).run_probability_analysis(
        experiment(), lift_prior=lp, n_samples=5000)[0]
    s = r.analysis_settings
    assert (s.beta_prior.alpha, s.beta_prior.beta) == (1.0, 1.0)
    assert (s.lift_prior.mean_log_lift, s.lift_prior.std_log_lift) == (
        lp.mean_log_lift, lp.std_log_lift)
    assert s.n_samples == r.n_samples == 5000


def test_risk_echo_matches_the_call():
    r = assess_risk(0.02, alpha=0.1, power=0.9, prior=0.3)
    s = r.analysis_settings
    assert (s.alpha, s.power, s.prior_probability) == (0.1, 0.9, 0.3)


def test_continuous_echo_matches_the_config():
    config = ContinuousMetricConfig(
        kpi="rev", group_col="g", alpha=0.1, zero_inflation_threshold=0.4)
    s = ContinuousMetricEngine.run_comparison_suite(
        continuous_frame(), config).analysis_settings
    assert s.alpha == 0.1 and s.zero_inflation_threshold == 0.4
    assert s.approach == config.approach and s.unit == config.unit


def test_lin_and_screen_corrections():
    rows = FrequentistEngine.run_lin_adjustment(
        lin_frame(), "y", "pre", control_label="ctrl")
    s = rows[0].analysis_settings
    assert s.correction == "dunnett" and s.alpha_per_comparison == rows[0].alpha
    screen, _ = InteractionEngine().screen_pairwise_interactions(
        interaction_frame(), ["t1", "t2"])
    assert screen[0].analysis_settings.correction == "benjamini_hochberg"


def test_sequential_corrections():
    seq = SequentialEngine().process_test_trajectory(
        trajectory_frame(), TrajectoryType.MULTI_SAMPLE, tau=0.0004, alpha=0.05, beta=0.2, num_variants=2
    )[0].analysis_settings
    assert seq.correction == "bonferroni" and seq.alpha_per_comparison == 0.025
    two = pd.concat([trajectory_frame(), trajectory_frame().query("variant_name == 'B'")
                     .assign(variant_name="C")])
    gsd = GSDEngine().process_test_trajectory(
        two, TrajectoryType.MULTI_SAMPLE, alpha=0.05, max_visitors=10_000)
    s = gsd[0].analysis_settings
    assert s.correction == "sidak" and s.alpha_per_comparison == pytest.approx(
        1 - 0.95 ** 0.5)
    assert gsd[1].analysis_settings == s


# --- input_hash --------------------------------------------------------------


def reference_hash(header: dict, rows) -> str:
    """The documented format, rebuilt independently of foe.core.input_hash."""
    head = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    body = b"".join(struct.pack("<d", v) for row in rows for v in row)
    return hashlib.sha256(head + b"\x00" + body).hexdigest()


def test_hash_format_is_pinned():
    expected = reference_hash(
        {"columns": [{"role": "visitors"}, {"role": "conversions"}],
            "format": 1, "rows": 2, "sorted": False},
        [(1000.0, 50.0), (1000.0, 65.0)],
    )
    assert arm_counts_hash([1000, 1000], [50, 65]) == expected
    assert expected == "f2a4ef8e925334ef9e0f37a09d049ff8bc9408aa2819d9babbc3f1d31140ab4a"


def test_row_level_hash_sorts_rows_and_canonicalizes_values():
    h = input_hash(
        [coded("arm", ["b", "a", "b"], ["a", "b"]),
               numeric("outcome", [1.0, np.nan, -0.0])],
        sort_rows=True,
    )
    # Rows sorted: (0, nan), (1, 0.0), (1, 1.0); -0.0 written as 0.0.
    expected = reference_hash(
        {"columns": [{"role": "arm"}, {"role": "outcome"}],
            "format": 1, "rows": 3, "sorted": True},
        [(0.0, float("nan")), (1.0, 0.0), (1.0, 1.0)],
    )
    assert h == expected == "557ed53b63a6f84f0cb439a6e046ac75062f8c2b07abb9cb2446e15703985992"


def test_any_nan_bit_pattern_hashes_alike():
    other_nan = struct.unpack("<d", struct.pack("<Q", 0x7FF8000000000001))[0]
    assert input_hash([numeric("x", [other_nan])], False) == input_hash(
        [numeric("x", [np.nan])], False)


def test_segment_categories_are_in_the_header():
    col = segment(["m", "d", None, "m"])
    assert col.categories == ["d", "m"]
    assert np.array_equal(col.values, [1, 0, np.nan, 1], equal_nan=True)


def test_labels_do_not_enter_the_hash():
    a = experiment(labels=["control", "new"])
    b = experiment(labels=["x", "y"], look_id="l1", confidence_level=0.9)
    assert (FrequentistEngine.run_synthesis(a)[0].analysis_settings.input_hash
            == FrequentistEngine.run_synthesis(b)[0].analysis_settings.input_hash)


def test_engines_on_one_input_share_the_hash():
    # small: Boschloo's intervals are exact
    data = experiment(visitors=[30, 30], conversions=[3, 6])
    hashes = {
        FrequentistEngine.run_synthesis(data)[0].analysis_settings.input_hash,
        BoschlooEngine().run(data)[0].analysis_settings.input_hash,
        BayesianEngine(seed=1).run_probability_analysis(
            data, n_samples=1000)[0].analysis_settings.input_hash,
    }
    assert len(hashes) == 1


def test_values_and_control_change_the_hash():
    base = FrequentistEngine.run_synthesis(experiment())[0].analysis_settings.input_hash
    changed = FrequentistEngine.run_synthesis(experiment(conversions=[12, 18]))[0]
    swapped = FrequentistEngine.run_synthesis(experiment(conversions=[17, 12]))[0]
    assert base != changed.analysis_settings.input_hash
    assert base != swapped.analysis_settings.input_hash


def lin_hash(df, **kw):
    kw.setdefault("control_label", "ctrl")
    rows = FrequentistEngine.run_lin_adjustment(
        df, kw.pop("y", "y"), kw.pop("pre", "pre"), **kw)
    return rows[0].analysis_settings.input_hash


def test_lin_hash_ignores_row_order_and_names():
    df = lin_frame()
    base = lin_hash(df)
    assert lin_hash(df.sample(frac=1.0, random_state=1)) == base
    renamed = df.rename(columns={"y": "outcome", "pre": "baseline", "variant": "arm"})
    renamed["arm"] = renamed["arm"].map({"ctrl": "control", "B": "B", "C": "C"})
    assert lin_hash(renamed, y="outcome", pre="baseline",
                    variant_col="arm", control_label="control") == base
    assert lin_hash(df, control_label="B") != base
    bumped = df.copy()
    bumped.loc[0, "y"] += 1e-9
    assert lin_hash(bumped) != base


def test_continuous_hash_ignores_row_order_and_int_vs_float():
    config = ContinuousMetricConfig(kpi="rev", group_col="g", control_label="A")
    df = continuous_frame()
    df["rev"] = df["rev"].round()
    h = ContinuousMetricEngine.run_comparison_suite(
        df, config).analysis_settings.input_hash
    as_int = df.sample(frac=1.0, random_state=2).assign(
        rev=lambda d: d["rev"].astype(int))
    assert ContinuousMetricEngine.run_comparison_suite(
        as_int, config).analysis_settings.input_hash == h


def test_interaction_hash_ignores_labels():
    df = interaction_frame()
    renamed = df.replace({"t1": {"A": "off", "B": "on"}}
                         ).rename(columns={"t2": "other"})
    a, _ = InteractionEngine().run_interaction_analysis(df, ["t1", "t2"])
    b, _ = InteractionEngine().run_interaction_analysis(renamed, ["t1", "other"])
    assert a[0].analysis_settings.input_hash == b[0].analysis_settings.input_hash


def test_trajectory_hash_ignores_labels_and_dates_but_not_counts():
    def h(df, **kw):
        return GSDEngine().process_test_trajectory(
            df, TrajectoryType.MULTI_SAMPLE, alpha=0.05, max_visitors=10_000, **kw
        )[0].analysis_settings.input_hash

    df = trajectory_frame()
    base = h(df)
    assert h(df.sample(frac=1.0, random_state=3)) == base
    relabelled = df.assign(
        variant_name=df["variant_name"].map({"Control": "ctrl", "B": "new"}),
        measurement_date=df["measurement_date"].dt.strftime("%d/%m"),
    )
    assert h(relabelled, control_group_name="ctrl") == base
    bumped = df.copy()
    bumped.loc[bumped.index[-1], "conversions"] += 1
    assert h(bumped) != base


# --- Seed --------------------------------------------------------------------


def test_echoed_seed_reproduces_on_a_fresh_engine():
    data = experiment(visitors=[400] * 3, conversions=[30, 38, 35])
    first = BayesianEngine().run_probability_analysis(data, n_samples=4000)
    seed = first[0].analysis_settings.seed
    assert isinstance(seed, int)
    assert BayesianEngine(seed=99).run_probability_analysis(
        data, n_samples=4000, seed=seed) == first


def test_seeded_engine_stays_deterministic_over_calls():
    data = experiment()
    runs = []
    for _ in range(2):
        engine = BayesianEngine(seed=5)
        runs.append([engine.run_probability_analysis(data, n_samples=2000)
                    for _ in range(3)])
    assert runs[0] == runs[1]
    seeds = [r[0].analysis_settings.seed for r in runs[0]]
    assert len(set(seeds)) == 3  # each call draws a fresh seed


# --- look_id and fixed_horizon_peeking -----------------------------------------


def test_look_id_flags_fixed_horizon_results_only():
    data = experiment(visitors=[30, 30], conversions=[3, 6], look_id="2026-12-13")
    assert PEEK in FrequentistEngine.run_synthesis(data)[0].risk_flags
    assert PEEK in BoschlooEngine().run(data)[0].risk_flags
    lin = FrequentistEngine.run_lin_adjustment(
        lin_frame(), "y", "pre", control_label="ctrl", look_id="l")
    assert PEEK in lin[0].risk_flags and lin[0].analysis_settings.look_id == "l"
    cont = ContinuousMetricEngine.run_comparison_suite(
        continuous_frame(), ContinuousMetricConfig(kpi="rev", group_col="g"), look_id="l"
    )
    assert PEEK in cont.risk_flags and cont.analysis_settings.look_id == "l"
    bayes = BayesianEngine(seed=1).run_probability_analysis(data, n_samples=1000)[0]
    assert PEEK not in bayes.risk_flags
    assert bayes.analysis_settings.look_id == "2026-12-13"


@pytest.mark.parametrize("name,result", list(all_results()), ids=lambda x: x if isinstance(x, str) else "")
def test_no_look_id_no_peeking_flag(name, result):
    assert PEEK not in result.risk_flags
    assert settings_of(result).look_id is None


# --- JSON ----------------------------------------------------------------------


def test_row_results_round_trip_with_settings():
    rows = FrequentistEngine.run_lin_adjustment(
        lin_frame(), "y", "pre", control_label="ctrl")
    again = schemas.from_json("LinAdjustmentRow", schemas.to_json(rows))
    assert again == rows
    assert isinstance(again[0].analysis_settings, AnalysisSettings)


def test_model_results_round_trip_with_settings():
    data = experiment(look_id="l")
    for results, name in [
        (FrequentistEngine.run_synthesis(data), "FrequentistResult"),
        (BayesianEngine(seed=2).run_probability_analysis(
            data, n_samples=1000), "BayesianResult"),
    ]:
        assert schemas.from_json(name, schemas.to_json(results)) == results
