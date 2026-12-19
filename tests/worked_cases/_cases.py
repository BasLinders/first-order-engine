"""
Shared helpers for the worked case library (roadmap C1.6, docs/dev/design/worked-cases.md).

Tolerance (design note, decision 3): a printed value is held to half a unit in its last printed
digit; a bound is checked as a bound; where exact arithmetic on the source's own data contradicts
the printed value, the case checks the exact value and records the difference.
"""

from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"


def half_unit(decimals: int) -> float:
    """Half a unit in the last digit of a value printed with this many decimals."""
    return 0.5 * 10.0 ** -decimals


def read_rows(name: str) -> list[list[str]]:
    """The whitespace-separated rows of a data file in tests/worked_cases/data, comments skipped."""
    text = (DATA / name).read_text(encoding="utf-8")
    return [line.split() for line in text.splitlines() if line.strip() and not line.startswith("#")]
