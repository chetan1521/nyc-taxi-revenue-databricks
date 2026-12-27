"""Mapping Spark SQL types to the contract's type families."""

from __future__ import annotations

_INTEGER = {"tinyint", "smallint", "int", "integer", "bigint"}
_FLOAT = {"float", "double", "real"}

# the type each logical column has in the normalised `trips` view
FAMILY_TARGET = {"timestamp": "TIMESTAMP", "integer": "INT", "numeric": "DOUBLE", "text": "STRING"}


def family_of(spark_type: str) -> str:
    t = spark_type.lower()
    if t in _INTEGER:
        return "integer"
    if t in _FLOAT or t.startswith("decimal"):
        return "numeric"
    if t.startswith("timestamp") or t == "date":
        return "timestamp"
    if t == "string" or t.startswith(("varchar", "char")):
        return "text"
    return "other"


def family_compatible(actual: str, required: str) -> bool:
    """An integer column satisfies a numeric requirement; nothing else is implicit."""
    return actual == required or (required == "numeric" and actual == "integer")
