"""
Schemas, versioning and JSON encoding (roadmap item A3).

- The committed schemas in docs/schemas/ match the code (as a contract:
  names, required fields, types, enums; not titles or descriptions).
- Every result round-trips through JSON, including infinite and NaN values,
  and the JSON is strict JSON (no bare Infinity / NaN).
- Row results (dicts before FOE 3.0) are models and keep their keys; trajectories
  (DataFrames before FOE 3.0) round-trip with dates and infinite boundaries.
"""

import inspect
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import BaseModel

import foe.core.models as models
from foe import schemas
from foe.bayesian import BayesianEngine
from foe.continuous import ContinuousMetricEngine
from foe.core.models import (
    SCHEMA_VERSION,
    ContinuousMetricConfig,
    ExperimentInput,
    FrequentistResult,
    InteractionScreenTerm,
    GroupSequentialTrajectory,
    InteractionTerm,
    LinAdjustmentRow,
    SequentialTrajectory,
    SrmCheck,
    SrmSegmentRow,
)
from foe.core.models.base import FoeModel
from foe.frequentist import BoschlooEngine, FrequentistEngine, risk
from foe.interaction import InteractionEngine
from foe.sequential import GSDEngine, SequentialEngine, TestType
from foe.srm import SRMEngine

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "docs" / "schemas"
sys.path.insert(0, str(ROOT / "tools"))
from export_schemas import render  # noqa: E402

COSMETIC = {"title", "description"}


def contract(node):
    """A schema without titles, descriptions and `additionalProperties: true`."""
    if isinstance(node, dict):
        return {
            k: contract(v)
            for k, v in node.items()
            if k not in COSMETIC and not (k == "additionalProperties" and v is True)
        }
    if isinstance(node, list):
        return [contract(v) for v in node]
    return node


def strict_loads(text):
    def reject(constant):
        raise ValueError(f"bare {constant} is not JSON")
    return json.loads(text, parse_constant=reject)


def round_trip(name, value):
    """to_json -> from_json -> to_json gives the same JSON (NaN-safe: "NaN" is a string)."""
    text = schemas.to_json(value)
    assert strict_loads(schemas.to_json(
        schemas.from_json(name, text))) == strict_loads(text)
    return text


# --------------------------------------------------------------------- #
#  Registry and snapshot
# --------------------------------------------------------------------- #

def test_registry_covers_every_public_model_and_the_priors():
    public_models = {
        n for n in models.__all__
        if inspect.isclass(getattr(models, n)) and issubclass(getattr(models, n), BaseModel)
    }
    row_results = {"LinAdjustmentRow", "SrmCheck", "SrmSegmentRow",
                   "InteractionTerm", "InteractionScreenTerm"}
    trajectories = {"SequentialTrajectory", "GroupSequentialTrajectory"}
    assert row_results | trajectories <= public_models
    assert set(schemas.names()) == public_models | {
        "BetaPrior", "LiftPrior", "History", "MixtureLiftPrior", "NormalInverseGammaPrior"
    }
    assert all(issubclass(getattr(models, n), FoeModel) for n in public_models)


def test_snapshot_has_one_file_per_schema():
    assert sorted(p.stem for p in SNAPSHOT.glob("*.json")) == schemas.names()


@pytest.mark.parametrize("name", schemas.names())
def test_snapshot_matches_code(name):
    committed = json.loads((SNAPSHOT / f"{name}.json").read_text("utf-8"))
    assert contract(committed) == contract(schemas.schema(name)), (
        f"docs/schemas/{name}.json is out of date: run python tools/export_schemas.py"
    )


def test_export_renders_stable_text():
    s = schemas.schema("FrequentistResult")
    assert render(s) == render(json.loads(render(s)))


def test_floats_accept_non_finite_strings():
    ci = schemas.schema("FrequentistResult")["properties"]["ci_diff"]["prefixItems"][0]
    assert {"type": "string", "enum": ["Infinity", "-Infinity", "NaN"]} in ci["anyOf"]


def test_unknown_name_raises():
    with pytest.raises(KeyError):
        schemas.schema("NoSuchModel")
    with pytest.raises(KeyError):
        schemas.from_json("NoSuchModel", "{}")


# --------------------------------------------------------------------- #
#  Versioning
# --------------------------------------------------------------------- #

TOP_LEVEL = ["FrequentistResult", "BoschlooResult", "BayesianResult",
             "ContinuousMetricResult", "DecisionRiskResult", "ForecastingResult",
             "AnalysisResult", "AnalysisValidation", "UnitCheck", "AACheck"]


@pytest.mark.parametrize("name", TOP_LEVEL)
def test_top_level_results_carry_the_version(name):
    field = getattr(models, name).model_fields["schema_version"]
    assert field.default == SCHEMA_VERSION == "1"


def test_nested_parts_and_inputs_carry_no_version():
    for name in ["PairwiseComparisonResult", "TwoPartResult", "ExperimentInput"]:
        assert "schema_version" not in getattr(models, name).model_fields


def test_json_without_version_validates_as_version_1():
    r = FrequentistEngine.run_synthesis(
        ExperimentInput(visitors=[10_000, 10_000], conversions=[300, 345])
    )[0]
    raw = json.loads(r.model_dump_json())
    del raw["schema_version"]
    assert FrequentistResult.model_validate_json(json.dumps(raw)).schema_version == "1"


def test_other_versions_are_rejected():
    r = FrequentistEngine.run_synthesis(
        ExperimentInput(visitors=[10_000, 10_000], conversions=[300, 345])
    )[0]
    raw = json.loads(r.model_dump_json())
    raw["schema_version"] = "2"
    with pytest.raises(ValueError):
        FrequentistResult.model_validate_json(json.dumps(raw))


# --------------------------------------------------------------------- #
#  Model results: JSON round trip with non-finite values
# --------------------------------------------------------------------- #

def test_frequentist_one_sided_and_unbounded():
    one_sided = FrequentistEngine.run_synthesis(ExperimentInput(
        visitors=[10_000, 10_000], conversions=[300, 345], alternative="greater"))
    unbounded = FrequentistEngine.run_synthesis(
        ExperimentInput(visitors=[200, 200], conversions=[1, 4], alternative="greater"))
    for results in (one_sided, unbounded):
        text = round_trip("FrequentistResult", results)
        assert '"Infinity"' in text
        assert schemas.from_json("FrequentistResult", text) == results
    single = round_trip("FrequentistResult", one_sided[0])
    assert schemas.from_json("FrequentistResult", single) == one_sided[0]


def test_model_dump_json_uses_the_same_encoding():
    r = FrequentistEngine.run_synthesis(
        ExperimentInput(visitors=[200, 200], conversions=[1, 4]))[0]
    assert r.model_dump_json() == schemas.to_json(r)


def test_boschloo_decision_risk_and_bayesian_round_trip():
    data = ExperimentInput(visitors=[60, 60], conversions=[3, 9], alternative="greater")
    round_trip("BoschlooResult", BoschlooEngine().run(data))
    round_trip("DecisionRiskResult", risk.assess_risk(0.03))
    round_trip("BayesianResult", BayesianEngine().run_probability_analysis(
        ExperimentInput(visitors=[1000, 1000], conversions=[50, 60])))


def test_continuous_result_round_trips():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({
        "experience_variant_label": np.repeat(["A", "B", "C"], 200),
        "revenue": np.concatenate([rng.gamma(2, 20 + 5 * i, 200) for i in range(3)]),
    })
    r = ContinuousMetricEngine().run_comparison_suite(
        df, ContinuousMetricConfig(kpi="revenue", control_label="A"))
    assert schemas.from_json("ContinuousMetricResult",
                             round_trip("ContinuousMetricResult", r)) == r


def test_priors_round_trip():
    from foe.bayesian import BetaPrior, LiftPrior
    assert schemas.from_json("LiftPrior", schemas.to_json(
        LiftPrior(0.0, 0.25))) == LiftPrior(0.0, 0.25)
    assert schemas.from_json("BetaPrior", schemas.to_json(BetaPrior())) == BetaPrior()


# --------------------------------------------------------------------- #
#  Dict results: exact keys, JSON round trip, NaN
# --------------------------------------------------------------------- #

def assert_keys(rows, model):
    for row in rows:
        assert isinstance(row, model)
        assert set(row.model_dump()) == set(model.model_fields)
        assert row.schema_version == SCHEMA_VERSION


def lin_frame():
    rng = np.random.default_rng(0)
    pre = rng.normal(10, 2, 802)
    variant = np.r_[np.repeat(["control", "treat"], 400), ["stray", "stray"]]
    y = pre + rng.normal(0, 1, 802)
    return pd.DataFrame({"y": y, "pre": pre, "variant": variant})


def test_lin_rows_with_nan():
    rows = FrequentistEngine.run_lin_adjustment(
        lin_frame(), "y", "pre", "variant", control_label="control")
    assert_keys(rows, LinAdjustmentRow)
    stray = next(r for r in rows if r.variant == "stray")
    assert math.isnan(stray.std_err)
    assert '"NaN"' in round_trip("LinAdjustmentRow", rows)


def test_srm_rows():
    check = SRMEngine.calculate_chi_squared([5000, 5600], [0.5, 0.5])
    assert_keys([check], SrmCheck)
    round_trip("SrmCheck", check)
    df = pd.DataFrame({
        "variant": ["A"] * 1000 + ["B"] * 1000,
        "device": ["mobile"] * 300 + ["desktop"] * 700 + ["mobile"] * 700 + ["desktop"] * 300,
    })
    report = SRMEngine().diagnose_segments(df, ["device"], "variant", [0.5, 0.5])
    assert_keys(report, SrmSegmentRow)
    round_trip("SrmSegmentRow", report)


def test_interaction_rows_with_nan():
    df = pd.DataFrame({"t1": ["A", "B"], "t2": ["A", "B"],
                       "visitors": [1000, 1000], "conversions": [100, 120]})
    terms, _ = InteractionEngine().run_interaction_analysis(df, ["t1", "t2"])
    assert_keys(terms, InteractionTerm)
    assert '"NaN"' in round_trip("InteractionTerm", terms)
    grid = pd.DataFrame({"t1": ["A", "B", "A", "B"], "t2": ["A", "A", "B", "B"],
                         "visitors": [500] * 4, "conversions": [10, 12, 9, 15]})
    screen, _ = InteractionEngine().screen_pairwise_interactions(grid, ["t1", "t2"])
    assert_keys(screen, InteractionScreenTerm)
    round_trip("InteractionScreenTerm", screen)


def trajectory_frame():
    rows = []
    for d in range(4):
        date = pd.Timestamp("2026-01-01") + pd.Timedelta(days=d)
        rows += [
            {"measurement_date": date, "variant_name": "Control",
             "visitors": 1000 * (d + 1), "conversions": 100 * (d + 1)},
            {"measurement_date": date, "variant_name": "B",
             "visitors": 1000 * (d + 1), "conversions": 110 * (d + 1)},
        ]
    return pd.DataFrame(rows)


def test_trajectories_round_trip():
    seq = SequentialEngine().process_test_trajectory(
        trajectory_frame(), TestType.MULTI_SAMPLE, tau=0.0004, alpha=0.05, beta=0.2)
    assert_keys(seq, SequentialTrajectory)
    round_trip("SequentialTrajectory", seq)
    gsd = GSDEngine().process_test_trajectory(
        trajectory_frame(), TestType.MULTI_SAMPLE, alpha=0.05, max_visitors=100_000)
    assert_keys(gsd, GroupSequentialTrajectory)
    # The control starts a day late: no information at the first date, no alpha spent.
    late = trajectory_frame().iloc[1:]
    late_gsd = GSDEngine().process_test_trajectory(
        late, TestType.MULTI_SAMPLE, alpha=0.05, max_visitors=100_000)
    assert late_gsd[0].looks[0].z_bound == math.inf
    assert '"Infinity"' in round_trip("GroupSequentialTrajectory", late_gsd)
    one = GSDEngine().process_test_trajectory(
        trajectory_frame(), TestType.ONE_SAMPLE, alpha=0.05, max_visitors=100_000,
        baseline_cr=0.1)
    assert one[0].looks[0].control_visitors is None
    text = round_trip("GroupSequentialTrajectory", gsd + one)
    again = schemas.from_json("GroupSequentialTrajectory", text)
    assert again == gsd + one


def test_to_json_converts_numpy_values():
    text = schemas.to_json(
        {"a": np.int64(3), "b": np.float64("inf"), "c": np.array([1.0, np.nan])})
    assert strict_loads(text) == {"a": 3, "b": "Infinity", "c": [1.0, "NaN"]}
