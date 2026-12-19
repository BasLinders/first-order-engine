"""
Worked case: Fagerland, Lydersen & Laake (2013), "The McNemar test for binary matched-pairs data:
mid-p and asymptotic are better than exact conditional", BMC Medical Research Methodology 13:91
(open access, PMC3716987), Table 6: p-values of the tests on two published studies, printed to 4
decimals. FOE has three of the table's five tests: McNemar's asymptotic test (Tango's score test
at 0), the exact conditional test and the mid-p test.

Roadmap C8.1, docs/dev/derivations/sample-tests.md section 7.
"""

import pytest

from _cases import half_unit
from foe.hypothesis import test_paired_rates

# Table 1 (Bentur et al.) and Table 2 (Cavo et al.): [[both, first only], [second only, neither]].
TABLES = {
    "bentur": ([[1, 1], [7, 12]], {"tango": 0.0339, "exact": 0.0703, "mid-p": 0.0391}),
    "cavo": ([[59, 6], [16, 80]], {"tango": 0.0330, "exact": 0.0525, "mid-p": 0.0347}),
}


@pytest.mark.parametrize("study", sorted(TABLES))
def test_table_6(study):
    table, printed = TABLES[study]
    for method, p in printed.items():
        r = test_paired_rates(table=table, method=method)
        assert r.p_value == pytest.approx(p, abs=half_unit(4)), method
