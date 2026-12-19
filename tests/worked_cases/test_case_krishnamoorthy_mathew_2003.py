"""
Worked case: Krishnamoorthy & Mathew (2003), "Inferences on the means of lognormal distributions
using generalized p-values and generalized confidence intervals", Journal of Statistical
Planning and Inference 115, section 2.1 (after eq. (2.7)): 95% upper limits for
eta = mu + sigma^2 / 2.

Roadmap C1.6 (moved from tests/test_lognormal_means.py), docs/dev/design/worked-cases.md
section 2. The limits are quantiles of generalized-variable draws, so the tolerance is the Monte
Carlo error of FOE's fixed-seed draws, not the printed digits.
"""

import numpy as np
import pytest

from foe.continuous import lognormal as ln
from foe.core.models import AnalysisUnit


def _logs_with(mean, sd, n):
    """Positive values whose logs have exactly this mean and sample sd."""
    z = np.linspace(-1.0, 1.0, n)
    z = (z - z.mean()) / z.std(ddof=1)
    return np.exp(mean + sd * z)


@pytest.mark.parametrize("n, upper, tol", [(3, 3.718, 0.04), (5, 1.948, 0.01), (10, 1.517, 0.005)])
def test_upper_limit_for_one_mean(n, upper, tol):
    """With ybar = 1 and s = 0.5 the 95% upper limit is 3.718 (n = 3), 1.948 (5), 1.517 (10)."""
    rng = np.random.default_rng(ln.SEED)
    _, _, t = ln._draws(rng, _logs_with(1.0, 0.5, n), AnalysisUnit.PER_TRANSACTION)
    assert np.quantile(t, 0.95) == pytest.approx(upper, abs=tol)
