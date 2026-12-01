"""Correspondance entre les champs Pydantic et les types de colonnes (pandas, Parquet)."""

from dataclasses import dataclass
from datetime import date, datetime
from types import NoneType, UnionType
from typing import Annotated, Any, Literal, Union, get_args, get_origin

import annotated_types
import pandas as pd
import pyarrow as pa

from .base import CanonicalRecord

ARROW_TYPES = {
    "string": pa.string(),
    "integer": pa.int64(),
    "number": pa.float64(),
    "boolean": pa.bool_(),
    "date": pa.date32(),
    "timestamp": pa.timestamp("us", tz="UTC"),
}


@dataclass(frozen=True)
class Column:
    name: str
    kind: str  # clé de ARROW_TYPES
    nullable: bool
    constraints: tuple[Any, ...]
    choices: tuple[Any, ...] = ()


def _unwrap(annotation: Any, constraints: list[Any]) -> tuple[Any, bool, tuple[Any, ...]]:
    """Retire Optional, Annotated et Literal en conservant leurs contraintes."""
    origin = get_origin(annotation)
    if origin is Annotated:
        base, *extra = get_args(annotation)
        for item in extra:
            constraints.extend(getattr(item, "metadata", [item]))
        return _unwrap(base, constraints)
    if origin in (Union, UnionType):
        options = [a for a in get_args(annotation) if a is not NoneType]
        base, _, choices = _unwrap(options[0], constraints)
        return base, True, choices
    if origin is Literal:
        choices = get_args(annotation)
        return type(choices[0]), False, choices
    return annotation, False, ()


def _kind(base: Any) -> str:
    # L'ordre compte : bool hérite d'int, datetime hérite de date.
    if base is bool:
        return "boolean"
    if base is int:
        return "integer"
    if base is float:
        return "number"
    if base is str:
        return "string"
    if isinstance(base, type) and issubclass(base, datetime):
        return "timestamp"
    if base is date:
        return "date"
    if getattr(base, "__name__", "") == "AwareDatetime":
        return "timestamp"
    raise TypeError(f"type de champ non pris en charge : {base!r}")


def columns_of(model: type[CanonicalRecord]) -> list[Column]:
    columns = []
    for name, field in model.model_fields.items():
        constraints: list[Any] = list(field.metadata)
        base, nullable, choices = _unwrap(field.annotation, constraints)
        useful = tuple(
            c
            for c in constraints
            if isinstance(
                c,
                (
                    annotated_types.Ge,
                    annotated_types.Gt,
                    annotated_types.Le,
                    annotated_types.MinLen,
                ),
            )
            or getattr(c, "pattern", None)
        )
        columns.append(Column(name, _kind(base), nullable, useful, choices))
    return columns


def arrow_schema(model: type[CanonicalRecord]) -> pa.Schema:
    return pa.schema(
        [pa.field(c.name, ARROW_TYPES[c.kind], nullable=c.nullable) for c in columns_of(model)]
    )


def restore_types(frame: pd.DataFrame, model: type[CanonicalRecord]) -> pd.DataFrame:
    """Après lecture Parquet : les entiers facultatifs restent entiers."""
    for column in columns_of(model):
        if column.kind == "integer" and column.nullable:
            frame[column.name] = frame[column.name].astype("Int64")
    return frame
