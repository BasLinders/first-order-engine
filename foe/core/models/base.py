"""
Shared base of FOE's Pydantic models, and the result contract version
(roadmap item A3).

JSON encoding: non-finite floats are written as the strings "Infinity",
"-Infinity" and "NaN" and read back from them, so every model round-trips
through ``model_dump_json`` / ``model_validate_json``. "Infinity" marks a
bound that does not exist (a one-sided or unbounded interval), "NaN" a value
that was computed but is undefined, and null a value that was not computed or
does not apply.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict

# Version of the result contract. Changes only with a breaking change to an
# output schema, in a major release; see docs/stability.md.
SCHEMA_VERSION = "1"

SchemaVersion = Literal["1"]


class FoeModel(BaseModel):
    """Base of every FOE model: frozen, with the JSON encoding above."""

    model_config = ConfigDict(frozen=True, ser_json_inf_nan="strings")
