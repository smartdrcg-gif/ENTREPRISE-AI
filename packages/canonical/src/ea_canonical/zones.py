"""Zones de stockage d'un tenant : raw, canonical, analytics (Parquet sur disque).

- raw : copies des sources telles que reçues, jamais réécrites ;
- canonical : uniquement des tables validées, publiées en un seul bloc ;
- analytics : tables dérivées, reconstructibles à partir de canonical.
"""

import re
import shutil
from collections.abc import Mapping
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .entities import ENTITIES
from .types import arrow_schema, restore_types
from .validation import validate_dataset

_SAFE_NAME = re.compile(r"^[A-Za-z0-9_-]+(\.[A-Za-z0-9_-]+)*$")


def _safe(name: str) -> str:
    """Refuse tout nom qui sortirait de la zone (chemin, « .. »)."""
    if not _SAFE_NAME.match(name):
        raise ValueError(f"nom non autorisé : {name!r}")
    return name


def _replace_folder(staging: Path, target: Path) -> None:
    previous = target.with_name(f".{target.name}.previous")
    shutil.rmtree(previous, ignore_errors=True)
    if target.exists():
        target.rename(previous)
    staging.rename(target)
    shutil.rmtree(previous, ignore_errors=True)


def _fresh_staging(target: Path) -> Path:
    staging = target.with_name(f".{target.name}.staging")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    return staging


class DataLake:
    def __init__(self, root: str | Path, tenant_id: str) -> None:
        self.tenant_id = _safe(tenant_id)
        self.path = Path(root) / self.tenant_id
        self.raw = self.path / "raw"
        self.canonical = self.path / "canonical"
        self.analytics = self.path / "analytics"

    # --- raw ----------------------------------------------------------------

    def write_raw(self, source_system: str, batch_id: str, files: Mapping[str, bytes]) -> Path:
        """Dépose un lot brut ; un lot déjà reçu ne peut pas être réécrit."""
        target = self.raw / _safe(source_system) / _safe(batch_id)
        if target.exists():
            raise FileExistsError(f"lot brut déjà présent : {source_system}/{batch_id}")
        names = [_safe(name) for name in files]
        staging = _fresh_staging(target)
        for name in names:
            (staging / name).write_bytes(files[name])
        staging.rename(target)
        return target

    # --- canonical ------------------------------------------------------------

    def publish_canonical(self, tables: Mapping[str, pd.DataFrame], csv: bool = False) -> Path:
        """Valide puis remplace l'ensemble de la zone ; rien n'est écrit en cas d'échec."""
        validate_dataset(tables, self.tenant_id)
        staging = _fresh_staging(self.canonical)
        for name, frame in tables.items():
            schema = arrow_schema(ENTITIES[name])
            table = pa.Table.from_pandas(frame[schema.names], schema=schema, preserve_index=False)
            pq.write_table(table.replace_schema_metadata(None), staging / f"{name}.parquet")
            if csv:
                frame.to_csv(staging / f"{name}.csv", index=False, lineterminator="\n")
        _replace_folder(staging, self.canonical)
        return self.canonical

    def canonical_tables(self) -> list[str]:
        return sorted(path.stem for path in self.canonical.glob("*.parquet"))

    def read_canonical(self, name: str, columns: list[str] | None = None) -> pd.DataFrame:
        if name not in ENTITIES:
            raise KeyError(f"table inconnue du modèle canonique : {name}")
        table = pq.read_table(self.canonical / f"{name}.parquet", columns=columns)
        frame = table.to_pandas(date_as_object=False)
        return frame if columns else restore_types(frame, ENTITIES[name])

    # --- analytics ------------------------------------------------------------

    def publish_analytics(self, tables: Mapping[str, pd.DataFrame]) -> Path:
        staging = _fresh_staging(self.analytics)
        for name, frame in tables.items():
            table = pa.Table.from_pandas(frame, preserve_index=False)
            for index, field in enumerate(table.schema):
                if pa.types.is_timestamp(field.type) and field.type.tz is None:
                    column = table.column(index).cast(pa.date32())
                    table = table.set_column(index, pa.field(field.name, pa.date32()), column)
            pq.write_table(table.replace_schema_metadata(None), staging / f"{_safe(name)}.parquet")
        _replace_folder(staging, self.analytics)
        return self.analytics

    def read_analytics(self, name: str) -> pd.DataFrame:
        path = self.analytics / f"{_safe(name)}.parquet"
        return pq.read_table(path).to_pandas(date_as_object=False)
