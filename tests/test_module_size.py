"""
Module size guard.

FOE splits a module into focused submodules once it outgrows one
responsibility (see docs/dev/module-split.md). The package __init__ files hide
the layout, so a split never changes the public API. This test makes the
size limit visible instead of something someone has to notice.

A module over MAX_LINES fails the test. To fix it, split the module, or, if
it is still cohesive, add it to ALLOWED_OVERSIZE with its current ceiling
and a reason. Entries must only shrink: an allowed module that has fallen
back under MAX_LINES, or grown past its ceiling, also fails.
"""

from pathlib import Path

import pytest

FOE_ROOT = Path(__file__).resolve().parent.parent / "foe"

MAX_LINES = 600

# Path relative to foe/ -> highest allowed line count, with a reason.
ALLOWED_OVERSIZE = {
    # One cohesive class: OAuth, BigQuery client, execution and the
    # extraction recipes that tie them together.
    "data/engine.py": 660,
}


def _line_count(path: Path) -> int:
    with path.open(encoding="utf-8") as f:
        return sum(1 for _ in f)


def _modules():
    return sorted(
        p for p in FOE_ROOT.rglob("*.py") if "__pycache__" not in p.parts
    )


@pytest.mark.parametrize(
    "path", _modules(), ids=lambda p: p.relative_to(FOE_ROOT).as_posix()
)
def test_module_within_size_limit(path):
    rel = path.relative_to(FOE_ROOT).as_posix()
    limit = ALLOWED_OVERSIZE.get(rel, MAX_LINES)
    lines = _line_count(path)
    assert lines <= limit, (
        f"foe/{rel} has {lines} lines (limit {limit}). Split it into focused "
        "submodules, or add it to ALLOWED_OVERSIZE with a reason."
    )


@pytest.mark.parametrize("rel", sorted(ALLOWED_OVERSIZE))
def test_allowed_oversize_entries_are_still_needed(rel):
    path = FOE_ROOT / rel
    assert path.exists(), f"ALLOWED_OVERSIZE lists foe/{rel}, which no longer exists."
    lines = _line_count(path)
    assert lines > MAX_LINES, (
        f"foe/{rel} is back under {MAX_LINES} lines ({lines}); remove it from "
        "ALLOWED_OVERSIZE."
    )
