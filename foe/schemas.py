"""
foe.schemas: JSON schemas of FOE's inputs and outputs, and JSON helpers
(roadmap item A3).

- ``all_schemas()`` / ``schema(name)``: the JSON schema of every public model,
  of the two prior dataclasses and of the five dict results, keyed by name.
- ``to_json(value)``: serializes a model, a dict result, or a list of either.
  Non-finite floats become "Infinity", "-Infinity" and "NaN", so the output is
  valid JSON (``json.dumps`` would write bare ``Infinity`` / ``NaN``).
- ``from_json(name, text)``: validates JSON back into the named type (one
  object, or a list of them).

The schemas describe every float as a number or one of those three strings.
docs/schemas/ holds a committed copy of every schema (written by
tools/export_schemas.py); a test keeps it in step with the code. See
docs/stability.md for what may change between releases.
"""

import inspect
from functools import lru_cache
from typing import Any, Dict, List, Union

import numpy as np
import pydantic_core
from pydantic import BaseModel, TypeAdapter
from pydantic.json_schema import GenerateJsonSchema

import foe.core.models as _models
from foe.bayesian import BetaPrior, LiftPrior
from foe.core.models import dict_results as _dict_results

NON_FINITE_STRINGS = ("Infinity", "-Infinity", "NaN")


class FoeJsonSchema(GenerateJsonSchema):
    """Describes floats as a number or one of NON_FINITE_STRINGS."""

    def float_schema(self, schema):
        return {
            "anyOf": [
                super().float_schema(schema),
                {"type": "string", "enum": list(NON_FINITE_STRINGS)},
            ]
        }


def _registry() -> Dict[str, Any]:
    types: Dict[str, Any] = {}
    for name in _models.__all__:
        obj = getattr(_models, name)
        if inspect.isclass(obj) and issubclass(obj, BaseModel):
            types[name] = obj
    types["BetaPrior"] = BetaPrior
    types["LiftPrior"] = LiftPrior
    for name in _dict_results.__all__:
        types[name] = getattr(_dict_results, name)
    return dict(sorted(types.items()))


_TYPES = _registry()


@lru_cache(maxsize=None)
def _adapter(name: str) -> TypeAdapter:
    return TypeAdapter(_TYPES[name])


@lru_cache(maxsize=None)
def _one_or_many(name: str) -> TypeAdapter:
    t = _TYPES[name]
    return TypeAdapter(Union[List[t], t])


def names() -> List[str]:
    """Every name all_schemas() covers, sorted."""
    return list(_TYPES)


def schema(name: str) -> Dict[str, Any]:
    """
    JSON schema (validation mode) of one public type.

    Raises:
        KeyError: If name is not one of names().
    """
    if name not in _TYPES:
        raise KeyError(f"No schema for {name!r}; see foe.schemas.names().")
    return _adapter(name).json_schema(schema_generator=FoeJsonSchema)


def all_schemas() -> Dict[str, Dict[str, Any]]:
    """The JSON schema of every public input and output, keyed by name."""
    return {name: schema(name) for name in _TYPES}


def _fallback(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Cannot serialize {type(value).__name__} to JSON.")


def to_json(value: Any, indent: Union[int, None] = None) -> str:
    """
    Serializes a FOE model, a dict result, or a list of either, with
    non-finite floats as "Infinity", "-Infinity" and "NaN". NumPy scalars
    and arrays are converted to plain numbers and lists.
    """
    return pydantic_core.to_json(
        value, indent=indent, inf_nan_mode="strings", fallback=_fallback
    ).decode("utf-8")


def from_json(name: str, text: Union[str, bytes]) -> Any:
    """
    Validates JSON written by to_json (or by a model's model_dump_json) into
    the type ``name``: a model instance or a dict, or a list of them when the
    JSON is an array.

    Raises:
        KeyError: If name is not one of names().
        pydantic.ValidationError: If the JSON does not match the schema.
    """
    if name not in _TYPES:
        raise KeyError(f"No schema for {name!r}; see foe.schemas.names().")
    return _one_or_many(name).validate_json(text)


__all__ = [
    "FoeJsonSchema",
    "NON_FINITE_STRINGS",
    "all_schemas",
    "from_json",
    "names",
    "schema",
    "to_json",
]
