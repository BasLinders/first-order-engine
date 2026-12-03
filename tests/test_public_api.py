"""
Public API contract.

FOE's package-level imports are its public API: consumers (notably hexkit)
import from ``foe.<package>``, never from the modules inside it. This test
pins that surface so a restructure that drops or renames a public name
fails here, not in a consumer after it bumps its FOE pin.

When a public name is added, add it to ``__all__`` and to the list below.
Removing one is a breaking change.
"""

import importlib

import pytest

# Package -> names that must be importable from it. Includes everything
# hexkit uses; see docs/module-split.md "Hexkit's FOE surface".
PUBLIC_API = {
    "foe.core.models": [
        "AlternativeHypothesis",
        "AnalysisUnit",
        "BaselineExtractionParams",
        "BinomialExtractionParams",
        "BQConnectionConfig",
        "BusinessCaseInput",
        "ContinuousApproach",
        "ContinuousExtractionParams",
        "ContinuousMetricConfig",
        "DateRange",
        "ExperimentDefinition",
        "ExperimentInput",
        "InteractionExtractionParams",
        "SequentialExtractionParams",
        "VarianceScaling",
    ],
}


@pytest.mark.parametrize(
    "package,name",
    [(pkg, name) for pkg, names in PUBLIC_API.items() for name in names],
)
def test_public_name_importable(package, name):
    module = importlib.import_module(package)
    assert hasattr(module, name), f"{package}.{name} is missing"


@pytest.mark.parametrize("package", sorted(PUBLIC_API))
def test_public_names_listed_in_all(package):
    module = importlib.import_module(package)
    exported = set(getattr(module, "__all__", ()))
    missing = set(PUBLIC_API[package]) - exported
    assert not missing, f"{package}.__all__ lacks {sorted(missing)}"


@pytest.mark.parametrize("package", sorted(PUBLIC_API))
def test_all_entries_resolve(package):
    module = importlib.import_module(package)
    broken = [n for n in getattr(module, "__all__", ()) if not hasattr(module, n)]
    assert not broken, f"{package}.__all__ names that do not exist: {broken}"
