"""
Calibration of Dunnett's single-step test across challengers (roadmap C2.1; docs/dev/derivations/
multiplicity.md, sections 3, 7.2 and 10).

Under the global null (every arm converts at the control's rate) the familywise error rate of the
fixed-horizon score test, decided at Dunnett's per-comparison level, is gated at α = 5%: the
probability that some challenger is significant. The statistic is the engine's own
(`two_sample_score_z`, the statistic of `run_synthesis`), evaluated on all replicates at once; the
unit tests check that `run_synthesis` decides at `apply_dunnett`'s level. Šidák's rate on the same
draws is a reference row.

Designs: control rate 1% or 3%; 1,000 or 20,000 users a challenger; 2 or 4 challengers; control
equal to a challenger or twice its size; two-sided, plus one-sided (`greater`) for 4 challengers.
"""

import itertools

import numpy as np
import pytest

from _cells import AT_MOST, REFERENCE, cell_id, evaluate, seed_for
from foe.core.models import AlternativeHypothesis
from foe.frequentist import apply_dunnett, apply_sidak
from foe.stats.distributions import norm
from foe.stats.score import two_sample_score_z

pytestmark = pytest.mark.calibration

ENGINE = "dunnett"
ALPHA = 0.05
REPS = 20_000
TWO_SIDED = AlternativeHypothesis.TWO_SIDED.value
GREATER = AlternativeHypothesis.GREATER.value
DESIGNS = [  # control rate, users a challenger, challengers, control / challenger, alternative
    (p0, n, k, ratio, TWO_SIDED)
    for p0, n, k, ratio in itertools.product((0.01, 0.03), (1_000, 20_000), (2, 4), (1, 2))
] + [(p0, n, 4, 1, GREATER) for p0, n in itertools.product((0.01, 0.03), (1_000, 20_000))]


def _family_error(design):
    p0, n, k, ratio, alternative = design
    sizes = [ratio * n] + [n] * k
    rng = np.random.default_rng(seed_for(cell_id(ENGINE, "design", design=design)))
    x = rng.binomial(sizes, p0, size=(REPS, k + 1))
    z = np.column_stack([two_sample_score_z(x[:, i], n, x[:, 0], sizes[0])
                         for i in range(1, k + 1)])
    # p_value_from_z, elementwise.
    p = 2 * norm.sf(np.abs(z)) if alternative == TWO_SIDED else norm.sf(z)
    dunnett = apply_dunnett(ALPHA, sizes, AlternativeHypothesis(alternative))
    sidak = apply_sidak(ALPHA, k + 1)
    return int((p < dunnett).any(axis=1).sum()), int((p < sidak).any(axis=1).sum())


def _cell(report, claim, kind, count, **grid):
    cid = cell_id(ENGINE, claim, **grid)
    row = evaluate(ENGINE, claim, kind, ALPHA, count / REPS, REPS, seed_for(cid), cid)
    report.append(row)
    return row


@pytest.mark.parametrize("design", DESIGNS, ids=str)
def test_familywise_error_at_dunnetts_level(calibration_report, design):
    dunnett, sidak = _family_error(design)
    grid = {"design": design}
    row = _cell(calibration_report, "familywise_error", AT_MOST, dunnett, **grid)
    _cell(calibration_report, "familywise_error_sidak", REFERENCE, sidak, **grid)
    assert row.passed is not False, row.message()
