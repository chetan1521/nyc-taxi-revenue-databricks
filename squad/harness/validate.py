"""Output validation done by the harness before anything is stored or verified."""

from __future__ import annotations

from squad.contract import Contract
from squad.drift.types import family_compatible, family_of


def output_schema_errors(dtypes: list[tuple[str, str]], contract: Contract) -> list[str]:
    want, got = contract.output.columns, dict(dtypes)
    errors = []
    missing = [c for c in want if c not in got]
    extra = [c for c in got if c not in want]
    if missing:
        errors.append(f"missing columns: {missing}")
    if extra:
        errors.append(f"unexpected columns: {extra}")
    if len(got) != len(dtypes):
        errors.append("duplicate column names")
    for col, family in want.items():
        if col in got and not family_compatible(family_of(got[col]), family):
            errors.append(f"column {col} has type {got[col]}, expected {family}")
    return errors
