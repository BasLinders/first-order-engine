"""
Worked cases from the NIST/SEMATECH e-Handbook of Statistical Methods,
https://doi.org/10.18434/M32189 (accessed 2026-12-19). Republished courtesy of the National
Institute of Standards and Technology.

Roadmap C1.6, docs/dev/design/worked-cases.md section 4.1. Data are printed on the pages (at most
20 values) or in tests/worked_cases/data (GEAR.DAT, AUTO83B.DAT, with their citation).
"""

import math
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from _cases import half_unit, read_rows
from foe.continuous import ContinuousMetricEngine
from foe.core.models import ContinuousMetricConfig
from foe.hypothesis import test_mean, test_rate
from foe.stats.oneway import anova

GROUP_COL = "experience_variant_label"

# Section 7.4.3.6, Example 1: four levels of five. Section 7.4.3.3 uses the first three.
LEVELS = {
    "1": [6.9, 5.4, 5.8, 4.6, 4.0],
    "2": [8.3, 6.8, 7.8, 9.2, 6.5],
    "3": [8.0, 10.5, 8.1, 6.9, 9.3],
    "4": [5.8, 3.8, 6.1, 5.6, 6.2],
}

# Section 7.4.1: percent growth of four firms.
FIRMS = {
    "A": [4.2, 4.6, 3.9, 4.0],
    "B": [3.3, 2.4, 2.6, 3.8, 2.8],
    "C": [1.9, 2.4, 2.1, 2.7, 1.8],
    "D": [3.5, 3.1, 3.7, 4.1, 4.4],
}


def _frame(groups: dict) -> pd.DataFrame:
    return pd.DataFrame({
        GROUP_COL: [k for k, v in groups.items() for _ in v],
        "kpi": [x for v in groups.values() for x in v],
    })


def test_one_way_anova_three_levels():
    """Section 7.4.3.3: F = 9.59, p = 0.00325, SS treatments 27.897, SS error 17.452."""
    a = anova([LEVELS[k] for k in "123"])
    assert (a.df_between, a.df_within) == (2, 12)
    assert a.f_stat == pytest.approx(9.59, abs=half_unit(2))
    assert a.p_value == pytest.approx(0.00325, abs=half_unit(5))
    assert a.ss_between == pytest.approx(27.897, abs=half_unit(3))
    assert a.ss_within == pytest.approx(17.452, abs=half_unit(3))


def test_one_way_anova_four_levels():
    """Section 7.4.3.6, Example 1: F = 9.724, SS treatments 38.820, SS error 21.292."""
    a = anova(list(LEVELS.values()))
    assert (a.df_between, a.df_within) == (3, 16)
    assert a.f_stat == pytest.approx(9.724, abs=half_unit(3))
    assert a.ss_between == pytest.approx(38.820, abs=half_unit(3))
    assert a.ss_within == pytest.approx(21.292, abs=half_unit(3))


def test_tukey_simultaneous_intervals():
    """
    Section 7.4.7.1: Tukey's 95% simultaneous intervals for the six differences, 2 decimals.
    FOE reports "a vs b" as mean a minus mean b; a published difference in the other order is
    mirrored.
    """
    published = {
        ("2", "1"): (0.29, 4.47),
        ("3", "1"): (1.13, 5.31),
        ("1", "4"): (-2.25, 1.93),
        ("2", "3"): (-2.93, 1.25),
        ("2", "4"): (0.13, 4.31),
        ("3", "4"): (0.97, 5.15),
    }
    rows = ContinuousMetricEngine.tukey_hsd(
        list(LEVELS), list(LEVELS.values()), alpha=0.05)
    assert len(rows) == 6
    for r in rows:
        a, b = r.group_a, r.group_b
        low, high = published[(a, b)] if (a, b) in published else (
            -published[(b, a)][1], -published[(b, a)][0])
        assert r.ci_low == pytest.approx(low, abs=half_unit(2))
        assert r.ci_high == pytest.approx(high, abs=half_unit(2))


def test_kruskal_wallis():
    """
    Section 7.4.1: H = 13.678, printed without the correction for ties. FOE corrects for ties
    (one pair, 2.4 twice), so its H is the printed one divided by C = 1 - sum(t^3 - t)/(N^3 - N).
    With 19 rows the engine has too few to test normality and reports the rank test.
    """
    result = ContinuousMetricEngine.run_comparison_suite(
        _frame(FIRMS), ContinuousMetricConfig(kpi="kpi")
    )
    assert result.test_name == "Kruskal-Wallis"
    values = np.concatenate(list(FIRMS.values()))
    _, counts = np.unique(values, return_counts=True)
    n = values.size
    c = 1.0 - float(np.sum(counts**3 - counts)) / (n**3 - n)
    assert result.test_statistic * c == pytest.approx(13.678, abs=half_unit(3))


def _exact_levene_median(groups: dict) -> float:
    """Levene's W with median centring, in exact rational arithmetic on the decimal data."""

    def med(v):
        s, k = sorted(v), len(v)
        return s[k // 2] if k % 2 else (s[k // 2 - 1] + s[k // 2]) / 2

    z = [[abs(x - med(g)) for x in g] for g in groups.values()]
    n, k = sum(len(g) for g in z), len(z)
    zbar = sum(sum(g) for g in z) / n
    between = sum(len(g) * (sum(g) / len(g) - zbar) ** 2 for g in z) / (k - 1)
    within = sum((x - sum(g) / len(g)) ** 2 for g in z for x in g) / (n - k)
    return float(between / within)


def test_levene_median():
    """
    Section 1.3.5.10, GEAR.DAT: W = 1.705910. Exact arithmetic on the file gives 1.7059177,
    so the printed value is off in its sixth decimal (by 7.7e-6, probably single-precision
    output); the case checks the exact value and records the difference.
    """
    groups: dict = {}
    for diameter, batch in read_rows("gear.txt"):
        groups.setdefault(f"batch {int(batch):02d}", []).append(diameter)
    exact = _exact_levene_median({k: [Fraction(v) for v in g]
                                 for k, g in groups.items()})
    assert exact == pytest.approx(1.7059177, abs=half_unit(7))
    assert abs(exact - 1.705910) == pytest.approx(7.7e-6, abs=1e-7)

    frame = _frame({k: [float(v) for v in g] for k, g in groups.items()})
    result = ContinuousMetricEngine.run_comparison_suite(
        frame, ContinuousMetricConfig(kpi="kpi"))
    assert result.levene_stat == pytest.approx(exact, rel=1e-12)


def test_two_sample_t_pooled():
    """
    Section 1.3.5.3, AUTO83B.DAT: pooled two-sample T = -12.62059 with 326 df. FOE has no pooled
    t of its own; the one-way ANOVA on two groups gives F = T^2 with the same df.
    """
    rows = read_rows("auto83b.txt")
    us = [float(v) for g, v in rows if g == "us"]
    japan = [float(v) for g, v in rows if g == "japan"]
    assert (len(us), len(japan)) == (249, 79)
    a = anova([us, japan])
    assert a.df_within == 326
    assert math.sqrt(a.f_stat) == pytest.approx(12.62059, abs=half_unit(5))


# Section 7.2.2: particle counts on 10 semiconductor wafers, against a process mean of 50.
WAFERS = [50, 48, 44, 56, 61, 52, 53, 55, 67, 51]


def test_one_sample_t_wafer_counts():
    """
    Section 7.2.2: mean 53.7, standard deviation 6.567, t = 1.782 with 9 df, inside
    (-2.262, 2.262), so the mean of 50 is not rejected at 5%. The counts pass the lognormal
    check, so the case asks for the t-test, which is the handbook's.
    """
    r = test_mean(WAFERS, null_value=50, method="t")
    assert r.estimate == pytest.approx(53.7, abs=half_unit(1))
    assert float(np.std(WAFERS, ddof=1)) == pytest.approx(6.567, abs=half_unit(3))
    assert r.statistic == pytest.approx(1.782, abs=half_unit(3))
    assert not r.is_significant
    assert r.p_value > 0.05


def test_confidence_limits_for_the_mean():
    """
    Section 1.3.5.2, ZARR13.DAT (195 values): 95% limits 9.258242 and 9.264679. The page's
    T = 2611.284 against 5 is not checked: the file gives 2611.2857, and the printed mean and
    standard deviation give 2611.262.
    """
    x = [float(r[0]) for r in read_rows("zarr13.txt")]
    assert len(x) == 195
    r = test_mean(x, null_value=5.0, method="t")
    assert r.ci[0] == pytest.approx(9.258242, abs=half_unit(6))
    assert r.ci[1] == pytest.approx(9.264679, abs=half_unit(6))


def test_exact_interval_for_a_proportion():
    """
    Section 7.2.4.1: 4 defectives of 20, exact 90% interval, roots pl = 0.071354 and
    pu = 0.401029. The exact upper root is 0.4010281, 9e-7 below the printed one (the page's
    root-finding tolerance); the case checks the exact value and records the difference. The
    page's rounded interval "(0.071, 0.400)" does not match its own upper root.
    """
    r = test_rate(4, 20, null_value=0.2, method="exact", alpha=0.10)
    assert r.ci[0] == pytest.approx(0.071354, abs=half_unit(6))
    assert r.ci[1] == pytest.approx(0.4010281, abs=half_unit(7))
    assert abs(r.ci[1] - 0.401029) == pytest.approx(9e-7, abs=1e-7)
