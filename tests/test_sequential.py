"""mSPRT status direction: the statistic is two-sided (diff**2), so an
upper-boundary crossing must only be a 'winner' when the variant is ahead."""

import pandas as pd
import pytest

from foe.sequential import SequentialEngine, TestType


def _trajectory(ctrl_cr: float, var_cr: float, days: int = 14, daily_n: int = 2000):
    rows = []
    for d in range(1, days + 1):
        n = daily_n * d
        rows.append(dict(measurement_date=d, variant_name="Control",
                         visitors=n, conversions=int(n * ctrl_cr)))
        rows.append(dict(measurement_date=d, variant_name="B",
                         visitors=n, conversions=int(n * var_cr)))
    return pd.DataFrame(rows)


def _run(df, **kw):
    return SequentialEngine().process_test_trajectory(
        df, TestType.MULTI_SAMPLE, tau=0.005 ** 2, alpha=0.05, beta=0.2, **kw
    )


def test_better_variant_is_winner():
    out = _run(_trajectory(0.04, 0.05))
    last = out[0].final
    assert last.llr >= last.upper_bound
    assert last.observed_diff > 0
    assert last.status == "winner"


def test_worse_variant_is_significant_loss_not_winner():
    out = _run(_trajectory(0.05, 0.04))
    last = out[0].final
    assert last.llr >= last.upper_bound
    assert last.observed_diff < 0
    assert last.status == "significant_loss"
    assert "winner" not in {look.status for look in out[0].looks}


def test_worse_variant_keeps_significant_loss_at_cap():
    out = _run(_trajectory(0.05, 0.04), max_visitors=1000)
    assert out[0].final.status == "significant_loss"


def test_one_sample_direction():
    df = _trajectory(0.05, 0.04)
    out = SequentialEngine().process_test_trajectory(
        df, TestType.ONE_SAMPLE, tau=0.005 ** 2, alpha=0.05, beta=0.2,
        baseline_cr=0.05,
    )
    last = out[0].final
    assert last.llr >= last.upper_bound
    assert last.status == "significant_loss"


def test_trajectory_shape_and_views():
    out = _run(_trajectory(0.04, 0.05, days=3))
    (traj,) = out
    assert traj.variant_name == "B" and traj.control_name == "Control"
    assert [look.measurement_date for look in traj.looks] == [1, 2, 3]
    assert [look.control_visitors for look in traj.looks] == [2000, 4000, 6000]
    frame = traj.to_frame()
    assert list(frame.columns[:3]) == ["variant_name", "measurement_date", "visitors"]
    assert list(frame["status"]) == [look.status.value for look in traj.looks]
    arrays = traj.to_arrays()
    assert arrays["llr"].dtype == float and list(arrays["llr"]) == list(frame["llr"])


def test_one_sample_has_no_control_counts():
    out = SequentialEngine().process_test_trajectory(
        _trajectory(0.05, 0.04, days=2), TestType.ONE_SAMPLE, tau=0.005 ** 2, alpha=0.05,
        beta=0.2, baseline_cr=0.05,
    )
    assert out[0].control_name is None and out[0].baseline_cr == 0.05
    assert out[0].looks[0].control_visitors is None
    assert all(pd.isna(out[0].to_arrays()["control_visitors"]))


@pytest.mark.parametrize("df, kw", [
    (pd.DataFrame(), {}),
    (_trajectory(0.04, 0.05).query("variant_name == 'B'"), {}),
    (_trajectory(0.04, 0.05).query("variant_name == 'Control'"), {}),
])
def test_bad_input_raises(df, kw):
    with pytest.raises(ValueError):
        _run(df, **kw)


def test_one_sample_needs_baseline():
    with pytest.raises(ValueError, match="baseline_cr"):
        SequentialEngine().process_test_trajectory(
            _trajectory(0.04, 0.05), TestType.ONE_SAMPLE, tau=1e-4, alpha=0.05, beta=0.2
        )


@pytest.mark.parametrize("diff, prefix", [
    (0.01, "Winner Declared"),
    (-0.01, "Significant Loss"),
    (None, "Significant Difference"),
])
def test_conclusion_uses_direction(diff, prefix):
    text = SequentialEngine.generate_sequential_conclusion(
        "B", current_llr=5.0, upper_bound=3.0, lower_bound=-1.6,
        days_elapsed=10, observed_diff=diff,
    )
    assert text.startswith(prefix)
    if diff is None or diff < 0:
        assert "confidently rolled out" not in text


def test_remaining_time_is_zero_once_significant():
    out = SequentialEngine.estimate_remaining_time(
        current_llr=5.0, upper_bound=3.0, total_visitors=10_000, days_elapsed=10
    )
    assert out == {"est_visitors_needed": 0, "est_days_needed": 0.0}


def test_futility_conclusion_does_not_rule_out_a_smaller_effect():
    # The lower boundary does not rule out effects below the MDE (calibration suite, C1.3).
    text = SequentialEngine.generate_sequential_conclusion(
        "B", current_llr=-2.0, upper_bound=3.0, lower_bound=-1.6, days_elapsed=21,
    )
    assert text.startswith("Futility Reached")
    assert "not ruled out" in text
    assert "highly unlikely" not in text


def test_conclusion_needs_positive_difference_for_a_winner():
    # Matches _assign_status: a winner needs observed_diff > 0.
    text = SequentialEngine.generate_sequential_conclusion(
        "B", current_llr=5.0, upper_bound=3.0, lower_bound=-3.0,
        days_elapsed=7, observed_diff=0.0,
    )
    assert "Winner" not in text
