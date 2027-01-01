"""
``check_units()`` and ``check_unit_counts()``: unit-level integrity from rows or from counts
(roadmap item A8; design note docs/dev/design/aa-checks.md, section 4). They know nothing of where
the data came from: any analytics tool or warehouse can supply them.
"""

from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pandas as pd

from foe.analysis.trigger import imbalance
from foe.core.input_hash import coded, input_hash, numeric
from foe.core.models import (
    ArmUnits,
    BlankOutcomes,
    BlankOutcomeTest,
    RiskFlag,
    UnitCheck,
    VariantsSeen,
)
from foe.core.models.flags import ordered_flags
from foe.core.models.settings import echo
from foe.core.wording import fmt_p_value
from foe.stats.boschloo_rare import boschloo_rare_p

BLANK_OUTCOME_ALPHA = 0.01
# A unit's variants are the bits of one float64, which holds 53.
_MAX_VARIANTS = 50
# Below this expected count the exact test replaces the chi-square test.
_MIN_EXPECTED = 5.0


def check_units(
    rows: pd.DataFrame,
    unit_col: str,
    variant_col: str,
    outcome_cols: Sequence[str] = (),
    variants: Optional[Sequence[str]] = None,
    one_row_per_unit: bool = False,
) -> UnitCheck:
    """
    Checks the rows of an experiment for units (users) in several variants, repeated units, rows
    without a unit id, and outcomes that are missing more often in one variant.

    The rows can come from any source. Nothing is removed: the counts say how much there is.

    Args:
        rows: One row per unit, or several (one per order or event).
        unit_col: The unit's id. Missing values and blank text count as no id.
        variant_col: The variant. Compared as text.
        outcome_cols: Columns to check for missing values. Name a column only when missing means
            unknown: where it means that nothing happened, as revenue without an order often does
            after a join, a real effect on orders is reported as a fault.
        variants: The experiment's variants, in the order to report them. Other labels are counted
            in ``other_rows`` and not checked. None: every label in the data, sorted.
        one_row_per_unit: The data should have one row per unit, so repeated units are flagged.

    Returns:
        UnitCheck: Counts per variant (``arms``) and in total, ``seen`` with the units per
        combination of variants, and ``blank_outcomes`` with a test per outcome at 0.01: the
        chi-square test, or an exact one when an expected count is below 5.

        risk_flags: ``blank_outcome_imbalance`` (gating) when a test rejects;
        ``cross_arm_units`` when a unit is in several variants; ``duplicate_units`` when a unit has
        several rows in a variant and ``one_row_per_unit`` is set; ``blank_unit_ids``.

    Raises:
        ValueError: On a missing column, fewer than 2 variants or more than 50, repeated
            ``variants``, or a variant without a row that has a unit id.
    """
    outcome_cols = [outcome_cols] if isinstance(
        outcome_cols, str) else list(outcome_cols)
    missing = [c for c in [unit_col, variant_col,
        *outcome_cols] if c not in rows.columns]
    if missing:
        raise ValueError(f"rows lacks the columns {missing}.")
    arm, labels = _arms(rows[variant_col], variants)
    unit = _units(rows[unit_col])
    k = len(labels)
    in_arm, has_id = arm >= 0, unit >= 0
    used = in_arm & has_id

    # One entry per unit and variant, with its number of rows.
    pair, pair_of_row, n_rows = np.unique(
        unit[used] * k + arm[used], return_inverse=True, return_counts=True)
    pair_unit, pair_arm = pair // k, pair % k
    empty = [labels[j] for j in np.flatnonzero(np.bincount(pair_arm, minlength=k) == 0)]
    if empty:
        raise ValueError(f"No row with a unit id for the variants {empty}.")
    ids, unit_of_pair = np.unique(pair_unit, return_inverse=True)
    crossed = np.bincount(unit_of_pair) > 1
    pair_crossed = crossed[unit_of_pair]
    repeated = n_rows > 1

    per_arm = {
        "rows": np.bincount(arm[in_arm], minlength=k),
        "units": np.bincount(pair_arm, minlength=k),
        "cross_arm_units": np.bincount(pair_arm[pair_crossed], minlength=k),
        "duplicate_units": np.bincount(pair_arm[repeated], minlength=k),
        "blank_unit_rows": np.bincount(arm[in_arm & ~has_id], minlength=k),
    }
    blank = [rows[c].isna().to_numpy() for c in outcome_cols]
    outcomes = [
        _blank_outcomes(name, b[used], pair_of_row, pair_arm, pair_crossed, k)
        for name, b in zip(outcome_cols, blank)
    ]
    n_crossed, n_blank = int(crossed.sum()), int(per_arm["blank_unit_rows"].sum())
    n_repeated = int(np.unique(unit_of_pair[repeated]).size)

    flags = []
    if any(o.is_imbalanced for o in outcomes):
        flags.append(RiskFlag.BLANK_OUTCOME_IMBALANCE)
    if n_crossed:
        flags.append(RiskFlag.CROSS_ARM_UNITS)
    if n_repeated and one_row_per_unit:
        flags.append(RiskFlag.DUPLICATE_UNITS)
    if n_blank:
        flags.append(RiskFlag.BLANK_UNIT_IDS)
    hashed = [numeric("unit", np.where(has_id, unit, np.nan)),
              coded("arm", np.where(in_arm, arm, -1), range(k))]
    hashed += [numeric("blank_outcome", b) for b in blank]
    return UnitCheck(
        variants=labels,
        rows=len(rows),
        other_rows=int((~in_arm).sum()),
        units=ids.size,
        arms=[ArmUnits(variant=label, **{name: int(v[j]) for name, v in per_arm.items()})
              for j, label in enumerate(labels)],
        seen=_seen(unit_of_pair, pair_arm, labels),
        cross_arm_units=n_crossed,
        cross_arm_share=n_crossed / ids.size,
        duplicate_units=n_repeated,
        largest_unit_rows=int(np.bincount(unit_of_pair, weights=n_rows).max()),
        blank_unit_rows=n_blank,
        blank_outcomes=outcomes,
        conclusion=_conclusion(ids.size, n_crossed, n_repeated if one_row_per_unit else 0,
                               n_blank, outcomes),
        risk_flags=ordered_flags(flags),
        analysis_settings=echo(input_hash(hashed, sort_rows=True),
                               alpha=BLANK_OUTCOME_ALPHA),
    )


def check_unit_counts(
    seen: Sequence[Union[VariantsSeen, Dict[str, Any]]],
    variants: Optional[Sequence[str]] = None,
) -> UnitCheck:
    """
    ``check_units`` for units in several variants, from the number of units per combination of
    variants instead of the rows. A site with millions of users need not export them.

    Any warehouse can supply the counts: collect each unit's distinct variants, then count the units
    per collection. ``DataEngine.extract_variants_seen`` does so for GA4 in BigQuery.

    Args:
        seen: One ``VariantsSeen`` (or dict of its fields) per combination:
            ``{"variants": ["A", "B"], "units": 120}`` are the units seen in both A and B and no
            other. The order within a combination does not matter, and equal ones are added up.
        variants: The experiment's variants, in the order to report them. Other labels are left
            out of the combinations. None: every label in ``seen``, sorted.

    Returns:
        UnitCheck: As ``check_units`` gives, with ``arms``, ``seen`` and the ``cross_arm_units``
        flag. What only rows can tell is None: repeated units and rows without an id.

    Raises:
        ValueError: On fewer than 2 variants or more than 50, repeated ``variants``, or a variant
            without units.
    """
    given = [s if isinstance(s, VariantsSeen)
                             else VariantsSeen.model_validate(s) for s in seen]
    labels = _labels({v for s in given for v in s.variants}, variants)
    position = {label: j for j, label in enumerate(labels)}
    totals: Dict[Tuple[int, ...], int] = {}
    for s in given:
        members = tuple(sorted({position[v] for v in s.variants if v in position}))
        if members and s.units:
            totals[members] = totals.get(members, 0) + s.units
    combinations = sorted(totals, key=lambda m: (len(m), m))
    arms = [
        ArmUnits(
            variant=label,
            units=sum(totals[m] for m in combinations if j in m),
            cross_arm_units=sum(totals[m]
                                for m in combinations if j in m and len(m) > 1),
        )
        for j, label in enumerate(labels)
    ]
    empty = [a.variant for a in arms if a.units == 0]
    if empty:
        raise ValueError(f"No units for the variants {empty}.")
    units = sum(totals.values())
    crossed = sum(n for m, n in totals.items() if len(m) > 1)
    hashed = [numeric("combination", [sum(2.0 ** j for j in m) for m in combinations]),
              numeric("units", [totals[m] for m in combinations])]
    return UnitCheck(
        variants=labels,
        units=units,
        arms=arms,
        seen=[VariantsSeen(variants=[labels[j] for j in m], units=totals[m])
              for m in combinations],
        cross_arm_units=crossed,
        cross_arm_share=crossed / units,
        conclusion=_conclusion(units, crossed, 0, 0, []),
        risk_flags=[RiskFlag.CROSS_ARM_UNITS] if crossed else [],
        analysis_settings=echo(input_hash(hashed, sort_rows=True)),
    )


def _labels(found: Set[str], variants: Optional[Sequence[str]]) -> List[str]:
    """The variants to report: the caller's, or every one found, sorted."""
    labels = sorted(found) if variants is None else [str(v) for v in variants]
    if len(set(labels)) != len(labels):
        raise ValueError(f"variants must be unique; got {labels}.")
    if not 2 <= len(labels) <= _MAX_VARIANTS:
        raise ValueError(
            f"The check needs 2 to {_MAX_VARIANTS} variants; got {len(labels)}.")
    return labels


def _arms(column: pd.Series, variants: Optional[Sequence[str]]) -> Tuple[np.ndarray, List[str]]:
    """Each row's variant as an index into the labels, -1 for none of them; the labels."""
    codes, found = pd.factorize(column)
    found = [str(v) for v in found]
    labels = _labels(set(found), variants)
    position = {label: j for j, label in enumerate(labels)}
    # The last entry is for codes of -1, the missing values.
    index = np.array([position.get(v, -1) for v in found] + [-1], dtype=np.int64)
    return index[codes], labels


def _units(column: pd.Series) -> np.ndarray:
    """Each row's unit as the rank of its id, -1 without an id. The ranks do not depend on the
    order of the rows."""
    codes, found = pd.factorize(column)
    text = np.array([str(v) for v in found], dtype=object)
    blank = np.array([not v.strip() for v in text], dtype=bool)
    rank = np.full(len(found) + 1, -1, dtype=np.int64)
    order = sorted(np.flatnonzero(~blank), key=text.__getitem__)
    rank[order] = np.arange(len(order))
    return rank[codes]


def _blank_outcomes(name: str, blank: np.ndarray, pair_of_row: np.ndarray, pair_arm: np.ndarray,
                    pair_crossed: np.ndarray, k: int) -> BlankOutcomes:
    missing = np.bincount(pair_of_row, weights=blank, minlength=pair_arm.size) > 0
    n = np.bincount(pair_arm[~pair_crossed], minlength=k)
    x = np.bincount(pair_arm[missing & ~pair_crossed], minlength=k)
    test, stat, p = _missingness_test(x.tolist(), n.tolist())
    return BlankOutcomes(outcome=name, units=n.tolist(), blank_units=x.tolist(), test=test,
                         statistic=stat, p_value=p, is_imbalanced=p < BLANK_OUTCOME_ALPHA)


def _missingness_test(x: List[int], n: List[int]) -> Tuple[BlankOutcomeTest, float, float]:
    """Test, chi-square statistic and p-value for ``x`` missing of ``n`` units per arm. The choice
    of test depends on the totals only, not on how the missing values fall over the arms."""
    total, missing = sum(n), sum(x)
    if min(n) == 0 or missing in (0, total):
        # Nothing to compare; an arm is empty when its every unit is in another arm too.
        return BlankOutcomeTest.EXACT, 0.0, 1.0
    stat, p = imbalance(x, n)
    if min(n) * min(missing, total - missing) / total >= _MIN_EXPECTED:
        return BlankOutcomeTest.CHI_SQUARE, stat, p
    # With two arms, one arm against the other is the only comparison.
    tests = len(n) if len(n) > 2 else 1
    per_arm = [boschloo_rare_p(a, m, missing - a, total - m)
                               for a, m in zip(x[:tests], n)]
    return BlankOutcomeTest.EXACT, stat, min(1.0, min(per_arm) * tests)


def _seen(unit_of_pair: np.ndarray, pair_arm: np.ndarray, labels: List[str]
          ) -> List[VariantsSeen]:
    """Units per combination of variants, single variants first."""
    bits = np.bincount(unit_of_pair, weights=2.0 ** pair_arm).astype(np.int64)
    out = []
    for combination, n in zip(*np.unique(bits, return_counts=True)):
        members = [j for j in range(len(labels)) if int(combination) >> j & 1]
        out.append((len(members), members, int(n)))
    return [VariantsSeen(variants=[labels[j] for j in members], units=n)
            for _, members, n in sorted(out)]


def _conclusion(units: int, crossed: int, repeated: int, blank: int,
                outcomes: List[BlankOutcomes]) -> str:
    found = [
        f"{o.outcome!r} is missing more often in some variants than in others "
        f"({fmt_p_value(o.p_value)}), so the variants are not comparable on it"
        for o in outcomes if o.is_imbalanced
    ]
    if crossed:
        found.append(f"{crossed:,} of {units:,} units ({crossed / units:.2%}) were seen in more "
                     "than one variant")
    if repeated:
        found.append(f"{repeated:,} units have more than one row in a variant")
    if blank:
        found.append(f"{blank:,} rows have no unit id")
    if not found:
        return f"No problem found in the assignment of {units:,} units."
    return "; ".join(found) + "."


__all__ = ["BLANK_OUTCOME_ALPHA", "check_unit_counts", "check_units"]
