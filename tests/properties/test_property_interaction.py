"""
Properties of the interaction engine: run_interaction_analysis and
screen_pairwise_interactions (roadmap C1.4, docs/dev/design/property-tests.md sections 3, 6).
"""

import itertools
import math
import re

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from _strategies import MIRROR, close
from foe.core.models import RiskFlag
from foe.interaction import InteractionEngine

ENGINE = InteractionEngine()
LEVELS = ["A", "B", "C"]
# Renamed levels in the same alphabetical order, with quotes, spaces and non-ASCII characters.
RENAMED = {"A": "Ctl 'x'", "B": "D\u00e9fi", "C": "E e"}
TERM = re.compile(r"C\(([^)]+)\)\[T\.([^\]]+)\]")


@st.composite
def cells(draw, min_tests=2, max_tests=3):
    """(test columns, frame of one row per variant combination: visitors, conversions)."""
    k = draw(st.integers(min_tests, max_tests))
    cols = [f"t{i}" for i in range(1, k + 1)]
    levels = [LEVELS[:draw(st.integers(2, 3))] for _ in cols]
    rows = []
    for combo in itertools.product(*levels):
        n = draw(st.integers(200, 5000))
        rate = 0.1 + 0.02 * sum(LEVELS.index(v) for v in combo)
        x = draw(st.integers(max(1, int(n * rate * 0.8)),
                 min(n - 1, int(n * rate * 1.2) + 1)))
        rows.append({**dict(zip(cols, combo)), "visitors": n, "conversions": x})
    return cols, pd.DataFrame(rows)


def _key(raw_term):
    """A term by its (test, level) pairs, whatever the order of the test columns."""
    return frozenset(TERM.findall(raw_term))


def _by_key(terms):
    return {_key(t.raw_term): t for t in terms}


def _same_terms(a, b, keys=None):
    assert len(a) == len(b)
    for key, term in a.items():
        other = b[keys(key) if keys else key]
        for name in ("coefficient", "std_err", "p_value"):
            assert close(getattr(term, name), getattr(other, name), rel=MIRROR, abs_tol=1e-12), \
                (name, term.raw_term, getattr(term, name), getattr(other, name))


# --------------------------------------------------------------------- #
#  run_interaction_analysis
# --------------------------------------------------------------------- #

@settings(max_examples=15)
@given(data=cells(), seed=st.integers(0, 2**32 - 1))
def test_shuffled_rows_and_reordered_columns_give_the_same_terms(data, seed):
    cols, df = data
    a, _ = ENGINE.run_interaction_analysis(df, cols)
    moved = df.sample(frac=1.0, random_state=seed)[list(reversed(df.columns))]
    b, _ = ENGINE.run_interaction_analysis(moved, list(reversed(cols)))
    _same_terms(_by_key(a), _by_key(b))


@settings(max_examples=15)
@given(data=cells())
def test_renamed_levels_in_the_same_order_give_the_same_terms(data):
    cols, df = data
    a, _ = ENGINE.run_interaction_analysis(df, cols)
    renamed = df.assign(**{c: df[c].map(RENAMED) for c in cols})
    b, _ = ENGINE.run_interaction_analysis(renamed, cols)
    _same_terms(_by_key(a), _by_key(b),
                keys=lambda key: frozenset((t, RENAMED[v]) for t, v in key))


@settings(max_examples=15)
@given(data=cells(), parts=st.integers(2, 3))
def test_row_level_data_equal_the_summed_combinations(data, parts):
    cols, df = data
    split = []
    for _, row in df.iterrows():
        n, x = int(row["visitors"]), int(row["conversions"])
        for j in range(parts):
            split.append({**{c: row[c] for c in cols},
                          "visitors": n // parts + (n % parts if j == 0 else 0),
                          "conversions": x // parts + (x % parts if j == 0 else 0)})
    a, _ = ENGINE.run_interaction_analysis(df, cols)
    b, _ = ENGINE.run_interaction_analysis(pd.DataFrame(split), cols)
    _same_terms(_by_key(a), _by_key(b))


# --------------------------------------------------------------------- #
#  screen_pairwise_interactions
# --------------------------------------------------------------------- #

def _screen(df, cols):
    terms, _ = ENGINE.screen_pairwise_interactions(df, cols)
    return {_key(t.raw_term): t for t in terms}


@settings(max_examples=15)
@given(data=cells(min_tests=3, max_tests=4), order=st.randoms(use_true_random=False))
def test_screen_pairs_do_not_depend_on_column_order(data, order):
    cols, df = data
    a = _screen(df, cols)
    b = _screen(df, order.sample(cols, len(cols)))
    assert a.keys() == b.keys()
    for key, term in a.items():
        other = b[key]
        for name in ("coefficient", "p_value", "pair_p_value", "q_value"):
            assert close(getattr(term, name), getattr(other, name), rel=MIRROR, abs_tol=1e-12), \
                (name, term.raw_term)


# --------------------------------------------------------------------- #
#  Degenerate inputs (section 6)
# --------------------------------------------------------------------- #

def _grid(conversions):
    """Two 2-level tests; conversions per combination (AA, AB, BA, BB), None for no rows."""
    rows = [{"t1": a, "t2": b, "visitors": 1000, "conversions": x}
            for (a, b), x in zip(itertools.product("AB", "AB"), conversions) if x is not None]
    return pd.DataFrame(rows)


def _assert_terms_sane(terms):
    for t in terms:
        if RiskFlag.TERM_NOT_ESTIMABLE in t.risk_flags:
            assert math.isnan(t.p_value) and not t.is_significant   # documented
        else:
            assert 0.0 <= t.p_value <= 1.0, (t.raw_term, t.p_value)


@pytest.mark.parametrize("conversions", [
    [100, 120, 110, None],          # a combination without rows
    [100, None, None, 130],         # two combinations without rows
    [0, 120, 110, 130],             # a combination at 0%
    [100, 1000, 110, 130],          # a combination at 100%
    [0, 0, 110, 130],               # a level at 0%
    [1000, 1000, 110, 130],         # a level at 100%
])
def test_degenerate_designs_give_a_result_or_a_value_error(conversions):
    df = _grid(conversions)
    for method in (ENGINE.run_interaction_analysis, ENGINE.screen_pairwise_interactions):
        try:
            terms, _ = method(df, ["t1", "t2"])
        except ValueError:
            continue
        _assert_terms_sane(terms)
