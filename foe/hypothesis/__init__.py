"""
foe.hypothesis: hypothesis tests on one sample and on paired samples (roadmap item C8.1).

Import from this package (``from foe.hypothesis import test_rate``); the submodules are an
implementation detail. Tests on existing data, outside an experiment: see docs/sample-tests.md.
"""

from foe.hypothesis.sample import test_mean, test_paired_means, test_paired_rates, test_rate

__all__ = ["test_mean", "test_paired_means", "test_paired_rates", "test_rate"]
