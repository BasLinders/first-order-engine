"""
docs/worked-cases.md lists exactly the worked case tests (roadmap C1.6,
docs/dev/design/worked-cases.md, decision 6): every test function in
tests/worked_cases/test_case_*.py has a row, and every row names an existing test.
"""

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "worked-cases.md"
CASES = ROOT / "tests" / "worked_cases"


def _tests_in_modules() -> set[str]:
    found = set()
    for path in sorted(CASES.glob("test_case_*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                found.add(f"{path.name}::{node.name}")
    return found


def _tests_on_page() -> list[str]:
    return re.findall(r"`(test_case_\w+\.py::test_\w+)`", PAGE.read_text(encoding="utf-8"))


def test_page_lists_every_case_once():
    on_page = _tests_on_page()
    assert len(on_page) == len(set(on_page))
    assert set(on_page) == _tests_in_modules()


def test_every_case_module_has_a_test():
    modules = {p.name for p in CASES.glob("test_case_*.py")}
    assert modules == {t.split("::")[0] for t in _tests_in_modules()}
