"""Ingestion : source -> raw -> conversion -> contrôle -> quarantaine / canonique.

Chaque ligne lue se retrouve soit dans le canonique, soit en quarantaine avec son
motif. Relancer l'import après correction du mapping rejoue les rejets.
"""

import hashlib
import io
import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
from ea_canonical import SCHEMA_VERSION
from ea_canonical.base import TOLERANCE
from ea_canonical.entities import ENTITIES
from ea_canonical.types import Column, columns_of
from ea_canonical.zones import DataLake
from pydantic import ValidationError

from .base import BaseConnector, ConnectorError
from .mapping import EntityMapping, Mapping

TRUE_WORDS = {"1", "true", "oui", "yes", "vrai", "o", "y"}
FALSE_WORDS = {"0", "false", "non", "no", "faux", "n"}


@dataclass(frozen=True)
class EntityReport:
    entity: str
    object: str
    read: int
    published: int
    quarantined: int
    excluded: int  # écartées par le filtre
    reasons: dict[str, int]


def _missing(value: Any) -> bool:
    if value is None or (isinstance(value, str) and not value.strip()):
        return True
    return bool(pd.api.types.is_scalar(value) and pd.isna(value))


def _number(value: Any) -> float:
    if isinstance(value, str):
        text = re.sub("[   ]", "", value)
        if "," in text and "." in text:
            # Le dernier signe rencontré sépare les décimales.
            thousands = "," if text.rfind(".") > text.rfind(",") else "."
            text = text.replace(thousands, "")
        return float(text.replace(",", "."))
    return float(value)


def convert(value: Any, column: Column, zone: ZoneInfo) -> Any:
    """Valeur source vers le type canonique ; ValueError si c'est impossible."""
    if _missing(value):
        return None
    if column.kind == "string":
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        return str(value).strip()
    if column.kind == "integer":
        number = _number(value)
        if not number.is_integer():
            raise ValueError("nombre entier attendu")
        return int(number)
    if column.kind == "number":
        return _number(value)
    if column.kind == "boolean":
        word = str(value).strip().lower()
        if word in TRUE_WORDS | FALSE_WORDS:
            return word in TRUE_WORDS
        raise ValueError("oui ou non attendu")
    if isinstance(value, (int, float)):
        raise ValueError("date attendue, nombre reçu")
    day_first = isinstance(value, str) and bool(re.match(r"\s*\d{1,2}[/.-]\d{1,2}[/.-]", value))
    moment = pd.to_datetime(value, dayfirst=day_first)
    if column.kind == "date":
        if moment.tzinfo is not None:
            moment = moment.tz_convert(zone)
        return moment.date()
    if moment.tzinfo is None:
        moment = moment.tz_localize(zone)
    return moment.tz_convert("UTC").to_pydatetime()


def _record(row: dict, entity: str, spec: EntityMapping, zone: ZoneInfo) -> dict:
    values: dict[str, Any] = {}
    for column in columns_of(ENTITIES[entity]):
        origin = spec.columns.get(column.name)
        if origin is None:
            continue
        raw = origin.constant if origin.source is None else row.get(origin.source)
        if origin.values is not None and not _missing(raw):
            key = str(int(raw)) if isinstance(raw, float) and raw.is_integer() else str(raw)
            if key not in origin.values:
                raise ValueError(f"{column.name} : valeur sans correspondance « {key} »")
            raw = origin.values[key]
        try:
            values[column.name] = convert(raw, column, zone)
        except (ValueError, TypeError, OverflowError) as error:
            raise ValueError(f"{column.name} : conversion impossible ({error})") from error
    if "amount_original" in ENTITIES[entity].model_fields:
        if values.get("currency") == "USD" and values.get("fx_rate") is None:
            values["fx_rate"] = 1.0
        amount, rate = values.get("amount_original"), values.get("fx_rate")
        # Jamais de taux supposé pour une autre devise que l'USD.
        if values.get("amount_usd") is None and amount is not None and rate:
            values["amount_usd"] = amount / rate
    return values


def _reason(error: ValidationError) -> str:
    first = error.errors()[0]
    where = ".".join(map(str, first["loc"]))
    return f"{where} : {first['msg']}" if where else first["msg"]


class _Ingestion:
    def __init__(self, mapping: Mapping, tenant_id: str, ingested_at: datetime) -> None:
        self.mapping = mapping
        self.tenant_id = tenant_id
        self.ingested_at = ingested_at
        self.zone = ZoneInfo(mapping.timezone)
        self.accepted: dict[str, list[dict]] = {}
        self.rejected: dict[str, list[dict]] = {}
        self.read: dict[str, int] = {}

    def reject(self, entity: str, record: dict | str, reason: str) -> None:
        text = (
            record
            if isinstance(record, str)
            else json.dumps(record, ensure_ascii=False, default=str)
        )
        self.rejected.setdefault(entity, []).append({"reason": reason, "record": text})

    def transform(self, entity: str, spec: EntityMapping, rows: list[dict]) -> None:
        model = ENTITIES[entity]
        unique: dict[tuple, dict] = {}
        self.read[entity] = len(rows)
        for row in rows:
            try:
                values = _record(row, entity, spec, self.zone)
                identifier = "/".join(str(values.get(k)) for k in model.key)
                record = model.model_validate(
                    values
                    | {
                        "tenant_id": self.tenant_id,
                        "source_system": self.mapping.source_system,
                        "source_record_id": identifier,
                        "schema_version": SCHEMA_VERSION,
                        "ingested_at": self.ingested_at,
                    }
                ).model_dump()
            except ValidationError as error:
                self.reject(entity, row, _reason(error))
                continue
            except ValueError as error:
                self.reject(entity, row, str(error))
                continue
            key = tuple(record[k] for k in model.key)
            if key in unique:
                # La dernière occurrence l'emporte.
                self.reject(entity, unique[key], "doublon de clé")
            unique[key] = record
        self.accepted[entity] = list(unique.values())

    def check_references(self) -> None:
        """Écarte les orphelins, jusqu'à ce que plus rien ne change."""
        changed = True
        while changed:
            changed = False
            for entity, rows in self.accepted.items():
                for column, (target, target_column) in ENTITIES[entity].references.items():
                    known = {r[target_column] for r in self.accepted.get(target, [])}
                    kept = []
                    for row in rows:
                        if row[column] is None or row[column] in known:
                            kept.append(row)
                        else:
                            self.reject(entity, row, f"{column} absent de {target}")
                            changed = True
                    self.accepted[entity] = rows = kept
            changed |= self._check_balance()

    def _check_balance(self) -> bool:
        lines = self.accepted.get("entry_line", [])
        totals: dict[str, float] = {}
        for line in lines:
            entry = line["entry_id"]
            totals[entry] = totals.get(entry, 0.0) + line["debit_usd"] - line["credit_usd"]
        unbalanced = {entry for entry, gap in totals.items() if abs(gap) > TOLERANCE}
        for line in lines:
            if line["entry_id"] in unbalanced:
                self.reject("entry_line", line, "écriture déséquilibrée")
        if unbalanced:
            self.accepted["entry_line"] = [r for r in lines if r["entry_id"] not in unbalanced]
        return bool(unbalanced)

    def frames(self) -> dict[str, pd.DataFrame]:
        tables = {}
        for entity, rows in self.accepted.items():
            data = {}
            for column in columns_of(ENTITIES[entity]):
                values = [r[column.name] for r in rows]
                if column.kind == "date":
                    series = pd.to_datetime(pd.Series(values, dtype=object))
                elif column.kind == "timestamp":
                    series = pd.to_datetime(pd.Series(values, dtype=object), utc=True)
                elif column.kind == "integer":
                    series = pd.Series(values, dtype="Int64" if column.nullable else "int64")
                elif column.kind == "number":
                    series = pd.Series(values, dtype="float64")
                elif column.kind == "boolean":
                    series = pd.Series(values, dtype="boolean" if column.nullable else "bool")
                else:
                    series = pd.Series(values, dtype=object)
                data[column.name] = series
            tables[entity] = pd.DataFrame(data)
        return tables


def _extract(connector: BaseConnector, spec: EntityMapping) -> pd.DataFrame:
    """Ne lit que les colonnes mappées."""
    mapped = {m.source for m in spec.columns.values() if m.source is not None}
    columns = sorted(mapped | set(spec.where))
    if not mapped:
        raise ConnectorError(f"{spec.object} : aucune colonne source mappée")
    batches = list(connector.extract(spec.object, columns))
    return pd.concat(batches, ignore_index=True) if batches else pd.DataFrame(columns=columns)


def _archive(lake: DataLake, source_system: str, entity: str, frame: pd.DataFrame) -> None:
    """Copie brute en texte, sans interprétation ; un contenu identique est gardé une fois."""
    buffer = io.BytesIO()
    frame.astype("string").to_parquet(buffer, index=False)
    content = buffer.getvalue()
    batch = f"{entity}-{hashlib.sha256(content).hexdigest()[:16]}"
    if not (lake.raw / source_system / batch).exists():
        lake.write_raw(source_system, batch, {"data.parquet": content})


def ingest(
    connector: BaseConnector, mapping: Mapping, lake: DataLake, replace: bool = False
) -> list[EntityReport]:
    if mapping.status != "approved":
        raise ValueError("le mapping doit d'abord être relu et approuvé")
    if mapping.source_system != connector.source_system:
        raise ValueError("le mapping vise une autre source")
    dropped = set(lake.canonical_tables()) - set(mapping.entities)
    if dropped and not replace:
        raise ValueError(
            f"la zone canonique contient d'autres tables ({', '.join(sorted(dropped)[:5])}) ; "
            "elle serait remplacée : confirmer avec --replace"
        )
    run = _Ingestion(mapping, lake.tenant_id, datetime.now(UTC))
    excluded: dict[str, int] = {}
    for entity, spec in mapping.entities.items():
        frame = _extract(connector, spec)
        _archive(lake, mapping.source_system, entity, frame)
        kept = frame
        for column, allowed in spec.where.items():
            kept = kept[kept[column].astype(str).isin([str(v) for v in allowed])]
        excluded[entity] = len(frame) - len(kept)
        run.transform(entity, spec, kept.to_dict("records"))
    run.check_references()
    lake.publish_canonical(run.frames())

    quarantine = lake.path / "quarantine"
    quarantine.mkdir(parents=True, exist_ok=True)
    for entity in mapping.entities:
        path = quarantine / f"{entity}.parquet"
        if entity in run.rejected:
            pd.DataFrame(run.rejected[entity]).to_parquet(path, index=False)
        else:
            path.unlink(missing_ok=True)
    reports = []
    for entity, spec in mapping.entities.items():
        rejected = run.rejected.get(entity, [])
        reasons: dict[str, int] = {}
        for item in rejected:
            reasons[item["reason"]] = reasons.get(item["reason"], 0) + 1
        reports.append(
            EntityReport(
                entity,
                spec.object,
                run.read[entity] + excluded[entity],
                len(run.accepted[entity]),
                len(rejected),
                excluded[entity],
                dict(sorted(reasons.items(), key=lambda item: -item[1])[:5]),
            )
        )
    return reports
