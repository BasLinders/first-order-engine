"""
Write the JSON schema of every public FOE type to docs/schemas/<Name>.json.

The files are a committed copy of ``foe.schemas.all_schemas()``, served with
the docs so a service can fetch a schema by URL. tests/test_schemas.py fails
when they differ from what the code generates: run this script after any
change to a model, a dict result or a flag code, and commit the result.

Usage: python tools/export_schemas.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "schemas"


def render(schema: dict) -> str:
    """The exact text written for one schema (shared with the snapshot test)."""
    return json.dumps(schema, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def main() -> int:
    sys.path.insert(0, str(ROOT))
    from foe.schemas import all_schemas

    OUT.mkdir(parents=True, exist_ok=True)
    schemas = all_schemas()
    for stale in OUT.glob("*.json"):
        if stale.stem not in schemas:
            stale.unlink()
    for name, schema in schemas.items():
        (OUT / f"{name}.json").write_text(render(schema),
         encoding="utf-8", newline="\n")
    print(f"Wrote {len(schemas)} schemas to {OUT.relative_to(ROOT)}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
