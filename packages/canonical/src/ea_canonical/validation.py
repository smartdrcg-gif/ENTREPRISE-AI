"""Validation des tables : schémas Pandera dérivés des modèles, puis cohérence d'ensemble."""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache

import annotated_types
import pandas as pd
import pandera.pandas as pa
from pandas.api import types as pdt

from .base import TOLERANCE, CanonicalRecord, Rule
from .entities import ENTITIES
from .types import Column, columns_of


@dataclass(frozen=True)
class Issue:
    table: str
    check: str
    rows: int
    examples: str = ""

    def __str__(self) -> str:
        detail = f" (ex. {self.examples})" if self.examples else ""
        return f"{self.table} : {self.check} — {self.rows} ligne(s){detail}"


class CanonicalValidationError(ValueError):
    def __init__(self, issues: list[Issue]) -> None:
        self.issues = issues
        listing = "\n".join(f"  - {issue}" for issue in issues[:20])
        super().__init__(f"{len(issues)} anomalie(s) de conformité canonique :\n{listing}")


def _has_type(kind: str):
    def check(series: pd.Series) -> bool:
        values = series.dropna()
        if values.empty:
            return True
        dtype = series.dtype
        if kind == "string":
            return pdt.infer_dtype(values, skipna=True) == "string"
        if kind == "boolean":
            return pdt.is_bool_dtype(dtype)
        if kind == "integer":
            return pdt.is_integer_dtype(dtype)
        if kind == "number":
            return pdt.is_float_dtype(dtype) or pdt.is_integer_dtype(dtype)
        if kind == "date":
            return pdt.is_datetime64_dtype(dtype) and (values == values.dt.normalize()).all()
        return isinstance(dtype, pd.DatetimeTZDtype) and str(dtype.tz) == "UTC"

    return check


def _constraint_checks(column: Column) -> list[pa.Check]:
    checks = []
    for item in column.constraints:
        if isinstance(item, annotated_types.Ge):
            checks.append(pa.Check.ge(item.ge))
        elif isinstance(item, annotated_types.Gt):
            checks.append(pa.Check.gt(item.gt))
        elif isinstance(item, annotated_types.Le):
            checks.append(pa.Check.le(item.le))
        elif isinstance(item, annotated_types.MinLen):
            checks.append(
                pa.Check(
                    lambda s, n=item.min_length: s.str.len() >= n,
                    name=f"longueur >= {item.min_length}",
                )
            )
        else:
            checks.append(pa.Check.str_matches(item.pattern))
    if column.choices:
        checks.append(pa.Check.isin(list(column.choices)))
    if column.kind == "number":
        checks.append(
            pa.Check(lambda s: ~s.isin([float("inf"), float("-inf")]), name="valeur finie")
        )
    return checks


def _rule_check(rule: Rule) -> pa.Check:
    def check(frame: pd.DataFrame) -> pd.Series:
        empty = frame[list(rule.columns)].isna().any(axis=1)
        result = pd.Series(True, index=frame.index)
        filled = frame[~empty]
        if len(filled):
            result.loc[filled.index] = rule.check(filled)
        return result

    return pa.Check(check, name=rule.name, error=rule.name)


@cache
def type_schema(model: type[CanonicalRecord]) -> pa.DataFrameSchema:
    """Colonnes présentes, bien typées, et vides seulement si c'est permis."""
    return pa.DataFrameSchema(
        {
            c.name: pa.Column(
                dtype=None,
                nullable=c.nullable,
                checks=[pa.Check(_has_type(c.kind), name=f"type {c.kind}")],
            )
            for c in columns_of(model)
        },
        strict=True,
        name=model.table,
    )


@cache
def value_schema(model: type[CanonicalRecord]) -> pa.DataFrameSchema:
    """Bornes, formats, règles entre colonnes et unicité de la clé."""
    return pa.DataFrameSchema(
        {
            c.name: pa.Column(dtype=None, nullable=c.nullable, checks=_constraint_checks(c))
            for c in columns_of(model)
        },
        checks=[_rule_check(rule) for rule in model.all_rules()],
        unique=list(model.key),
        report_duplicates="all",
        strict=True,
        name=model.table,
    )


def _issues_from(table: str, error: pa.errors.SchemaErrors) -> list[Issue]:
    cases = error.failure_cases
    cases = cases.assign(column=cases["column"].fillna("").astype(str))
    issues = []
    for (column, check), group in cases.groupby(["column", "check"], dropna=False, sort=True):
        label = f"{column} : {check}" if column else str(check)
        examples = ", ".join(str(v) for v in group["failure_case"].head(3))
        issues.append(Issue(table, label, len(group), examples))
    return issues


def validate_table(name: str, frame: pd.DataFrame) -> list[Issue]:
    model = ENTITIES.get(name)
    if model is None:
        return [Issue(name, "table inconnue du modèle canonique", len(frame))]
    # Les types d'abord : les contrôles de valeurs supposent des colonnes bien typées.
    for schema in (type_schema(model), value_schema(model)):
        if frame.empty and schema is not None:
            missing = set(schema.columns) ^ set(frame.columns)
            return [Issue(name, f"colonnes : {sorted(missing)}", 0)] if missing else []
        try:
            schema.validate(frame, lazy=True)
        except pa.errors.SchemaErrors as error:
            return _issues_from(name, error)
    return []


def _check_references(tables: Mapping[str, pd.DataFrame]) -> list[Issue]:
    issues = []
    for name, frame in tables.items():
        for column, (target, target_column) in ENTITIES[name].references.items():
            values = frame[column].dropna()
            if values.empty:
                continue
            known = tables[target][target_column] if target in tables else pd.Series(dtype=object)
            orphans = values[~values.isin(known)]
            if len(orphans):
                examples = ", ".join(orphans.astype(str).unique()[:3])
                issues.append(Issue(name, f"{column} absent de {target}", len(orphans), examples))
    return issues


def _check_balanced_entries(tables: Mapping[str, pd.DataFrame]) -> list[Issue]:
    lines = tables.get("entry_line")
    if lines is None or lines.empty:
        return []
    totals = lines.groupby("entry_id")[["debit_usd", "credit_usd"]].sum()
    gaps = totals[(totals["debit_usd"] - totals["credit_usd"]).abs() > TOLERANCE]
    if gaps.empty:
        return []
    examples = ", ".join(gaps.index[:3])
    return [Issue("entry_line", "écriture déséquilibrée", len(gaps), examples)]


def validate_dataset(tables: Mapping[str, pd.DataFrame], tenant_id: str) -> None:
    """Lève CanonicalValidationError si le jeu de données n'est pas conforme."""
    issues = [issue for name, frame in tables.items() for issue in validate_table(name, frame)]
    if not issues:
        for name, frame in tables.items():
            foreign = frame["tenant_id"] != tenant_id
            if foreign.any():
                issues.append(Issue(name, "enregistrement d'un autre tenant", int(foreign.sum())))
        issues += _check_references(tables)
        issues += _check_balanced_entries(tables)
    if issues:
        raise CanonicalValidationError(issues)
