"""
Full-factorial treatment-coded design matrix for InteractionEngine.

Builds the columns of the treatment-coded formula `~ C(t1) * C(t2) * ...`,
which are the engine's output contract:
- Reference level of each test: its alphabetically first variant.
- Terms ordered by degree (intercept, main effects, two-way, ...). Within a
  degree, in the order the formula expands: by the bitmask of the tests in
  the term, the first test being the lowest bit (t1:t2, t1:t3, t2:t3, t1:t4).
- Within a term, one column per combination of non-reference variants, the
  first test's variant varying fastest.
- Column names in formula notation: C(t1)[T.B]:C(t2)[T.B].

Each column also carries its structure (tests and variants), so labels and
the interaction flag never have to be parsed back out of the names.
"""

import itertools
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DesignColumn:
    tests: Tuple[str, ...]
    variants: Tuple[str, ...]

    @property
    def is_intercept(self) -> bool:
        return not self.tests

    @property
    def is_interaction(self) -> bool:
        return len(self.tests) > 1

    @property
    def raw_term(self) -> str:
        if self.is_intercept:
            return "Intercept"
        return ":".join(f"C({t})[T.{v}]" for t, v in zip(self.tests, self.variants))

    @property
    def term(self) -> str:
        if self.is_intercept:
            return "Baseline (Control Group)"
        label = " & ".join(f"{t} ({v})" for t, v in zip(self.tests, self.variants))
        return f"{label} — Clash/Synergy" if self.is_interaction else label


def factorial_design(
    cells: pd.DataFrame, test_cols: List[str]
) -> Tuple[np.ndarray, List[DesignColumn]]:
    """
    Design matrix for the full factorial model on `cells`, whose test
    columns hold the variant labels as strings. Levels are taken from the
    data, so a test with one variant contributes no columns.
    """
    levels: Dict[str, List[str]] = {c: sorted(cells[c].unique()) for c in test_cols}
    indicators = {
        c: {v: (cells[c] == v).to_numpy(dtype=float) for v in levels[c][1:]}
        for c in test_cols
    }

    k = len(test_cols)
    masks = sorted(range(1, 2**k), key=lambda m: (bin(m).count("1"), m))
    columns = [DesignColumn((), ())]
    data = [np.ones(len(cells))]
    for mask in masks:
        tests = tuple(test_cols[i] for i in range(k) if mask >> i & 1)
        # product() varies its last argument fastest; reverse so the first test does.
        for rev in itertools.product(*(levels[t][1:] for t in reversed(tests))):
            variants = tuple(reversed(rev))
            columns.append(DesignColumn(tests, variants))
            data.append(np.prod([indicators[t][v]
                        for t, v in zip(tests, variants)], axis=0))
    return np.column_stack(data), columns
