"""
Properties of the Bayesian engine's projections: simulate_uplift_distributions and
run_monetary_projection (roadmap C1.4, docs/dev/design/property-tests.md sections 3 and 5).
"""

import numpy as np
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from _strategies import MIRROR, close, counts
from foe.bayesian import BayesianEngine
from foe.core.models import BusinessCaseInput, ExperimentInput

DRAWS = 5_000


def _distinct(n, x):
    return len(set(zip(n, x))) == len(n)


def _case(labels, scale=1.0):
    """An AOV per label, fixed by the label (ctl 50, v1 55, ...) wherever the arm stands."""
    aov = {label: 50.0 + 5.0 * \
        (0 if label == "ctl" else int(label[1:])) for label in labels}
    return BusinessCaseInput(aovs={k: v * scale for k, v in aov.items()}, runtime_days=14,
                             projection_period=30)


def _projection(n, x, labels, seed, scale=1.0):
    return BayesianEngine(seed=seed).run_monetary_projection(
        n, x, _case(labels, scale=scale), variant_labels=labels, n_simulations=DRAWS)


@settings(max_examples=15)
@given(data=counts(min_arms=3), order=st.randoms(use_true_random=False),
       seed=st.integers(0, 2**31))
def test_uplift_distributions_follow_their_challenger(data, order, seed):
    n, x = data
    assume(_distinct(n, x))
    perm = [0] + order.sample(range(1, len(n)), len(n) - 1)
    a = BayesianEngine(seed=seed).simulate_uplift_distributions(
        ExperimentInput(visitors=n, conversions=x), n_samples=DRAWS)
    b = BayesianEngine(seed=seed).simulate_uplift_distributions(
        ExperimentInput(visitors=[n[i] for i in perm],
                        conversions=[x[i] for i in perm]),
        n_samples=DRAWS)
    for j, i in enumerate(perm[1:]):
        # Each arm keeps its draws (section 5); compared sorted, as the resampled order is free.
        mine, theirs = np.sort(a[i - 1]), np.sort(b[j])
        assert np.allclose(mine, theirs, rtol=MIRROR, atol=1e-12)


@settings(max_examples=15)
@given(data=counts(min_arms=3), order=st.randoms(use_true_random=False),
       seed=st.integers(0, 2**31))
def test_monetary_projection_follows_its_challenger(data, order, seed):
    n, x = data
    assume(_distinct(n, x))
    labels = ["ctl"] + [f"v{i}" for i in range(1, len(n))]
    perm = [0] + order.sample(range(1, len(n)), len(n) - 1)
    a = {r["variant_label"]: r for r in _projection(n, x, labels, seed)}
    b = {r["variant_label"]: r for r in _projection(
        [n[i] for i in perm], [x[i] for i in perm], [labels[i] for i in perm], seed)}
    for label, row in a.items():
        other = b[label]
        for key in ("prob_beat_control", "prob_revenue_better", "prob_best_overall"):
            assert close(row[key], other[key], rel=1e-12,
                         abs_tol=1e-12), (key, row, other)
        for key in ("expected_uplift", "expected_risk"):
            assert abs(row[key] - other[key]) <= 0.011, (key, row[key], other[key])


@settings(max_examples=15)
@given(data=counts(), scale=st.sampled_from([0.01, 3.0, 1000.0]), seed=st.integers(0, 2**31))
def test_value_per_conversion_times_c_scales_the_projection(data, scale, seed):
    n, x = data
    labels = ["ctl"] + [f"v{i}" for i in range(1, len(n))]
    a = _projection(n, x, labels, seed)
    b = _projection(n, x, labels, seed, scale=scale)
    for row, other in zip(a, b):
        for key in ("prob_beat_control", "prob_revenue_better", "prob_best_overall"):
            assert close(row[key], other[key], rel=1e-12, abs_tol=1e-12), key
        for key in ("expected_uplift", "expected_risk"):
            # Projections are rounded to cents.
            assert abs(row[key] * scale - other[key]) <= 0.005 * scale + 0.0051, \
                (key, row[key], other[key])
