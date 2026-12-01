"""Dossier de fichiers CSV, Excel ou Parquet (dossier surveillé).

Un objet est un fichier, ou `fichier.xlsx#Feuille` pour un classeur.
"""

import csv
from collections.abc import Iterator
from pathlib import Path

import openpyxl
import pandas as pd
import pyarrow.parquet as pq

from ..base import BaseConnector, ColumnInfo, ConnectorError, ObjectInfo

SUFFIXES = {".csv", ".xlsx", ".parquet"}
SAMPLE_ROWS = 1000


def _csv_options(path: Path) -> dict:
    """Encodage et séparateur, détectés sur le début du fichier."""
    head = path.read_bytes()[:65536]
    try:
        head.decode("utf-8-sig")
        encoding = "utf-8-sig"
    except UnicodeDecodeError as error:
        # Une coupure au milieu d'un caractère en fin d'extrait n'est pas une erreur.
        encoding = "utf-8-sig" if error.start > len(head) - 4 else "cp1252"
    first = head.decode(encoding, errors="replace").splitlines()[:20]
    try:
        separator = csv.Sniffer().sniff("\n".join(first), delimiters=";,\t|").delimiter
    except csv.Error:
        separator = ","
    return {"encoding": encoding, "sep": separator}


def _kind(series: pd.Series) -> str:
    types = pd.api.types
    if types.is_bool_dtype(series):
        return "boolean"
    if types.is_integer_dtype(series):
        return "integer"
    if types.is_float_dtype(series):
        return "number"
    if isinstance(series.dtype, pd.DatetimeTZDtype):
        return "timestamp"
    if types.is_datetime64_dtype(series):
        values = series.dropna()
        return "date" if (values == values.dt.normalize()).all() else "timestamp"
    return "string"


class FileConnector(BaseConnector):
    def __init__(self, folder: str | Path, source_system: str) -> None:
        self.folder = Path(folder).resolve()
        self.source_system = source_system

    def connect(self) -> None:
        if not self.folder.is_dir():
            raise ConnectorError(f"dossier introuvable : {self.folder}")

    def test_connection(self) -> bool:
        return self.folder.is_dir()

    def close(self) -> None:
        pass

    def _files(self) -> list[Path]:
        return sorted(
            p
            for p in self.folder.iterdir()
            if p.is_file() and p.suffix.lower() in SUFFIXES and not p.name.startswith("~$")
        )

    def _locate(self, name: str) -> tuple[Path, str | None]:
        file_name, _, sheet = name.partition("#")
        # Seuls les fichiers listés dans le dossier sont accessibles.
        path = next((p for p in self._files() if p.name == file_name), None)
        if path is None:
            raise ConnectorError(f"fichier inconnu : {file_name}")
        return path, sheet or None

    def discover(self) -> list[ObjectInfo]:
        found = []
        for path in self._files():
            suffix = path.suffix.lower()
            if suffix == ".xlsx":
                book = openpyxl.load_workbook(path, read_only=True, data_only=True)
                try:
                    for sheet in book.worksheets:
                        rows = max(sheet.max_row - 1, 0) if sheet.max_row else None
                        found.append(ObjectInfo(f"{path.name}#{sheet.title}", "sheet", rows))
                finally:
                    book.close()
            elif suffix == ".parquet":
                rows = pq.read_metadata(path).num_rows
                found.append(ObjectInfo(path.name, "parquet", rows))
            else:
                found.append(ObjectInfo(path.name, "csv"))
        return found

    def _load(self, name: str, nrows: int | None = None) -> pd.DataFrame:
        path, sheet = self._locate(name)
        try:
            suffix = path.suffix.lower()
            if suffix == ".csv":
                return pd.read_csv(path, nrows=nrows, **_csv_options(path))
            if suffix == ".xlsx":
                return pd.read_excel(path, sheet_name=sheet or 0, nrows=nrows, engine="openpyxl")
            frame = pd.read_parquet(path)
            return frame.head(nrows) if nrows else frame
        except (ValueError, OSError, UnicodeDecodeError) as error:
            raise ConnectorError(f"lecture impossible de {name} : {error}") from error

    def get_schema(self, name: str) -> list[ColumnInfo]:
        """Types déduits des premières lignes."""
        sample = self._load(name, SAMPLE_ROWS)
        return [
            ColumnInfo(str(c), _kind(sample[c]), bool(sample[c].isna().any()))
            for c in sample.columns
        ]

    def extract(
        self, name: str, columns: list[str] | None = None, batch_size: int = 50_000
    ) -> Iterator[pd.DataFrame]:
        frame = self._load(name)
        unknown = set(columns or []) - set(map(str, frame.columns))
        if unknown:
            raise ConnectorError(f"colonnes inconnues dans {name} : {sorted(unknown)}")
        frame = frame[columns] if columns else frame
        for start in range(0, len(frame), batch_size):
            yield frame.iloc[start : start + batch_size].reset_index(drop=True)

    def get_changes(
        self, name: str, cursor_column: str, since: object, batch_size: int = 50_000
    ) -> Iterator[pd.DataFrame]:
        for batch in self.extract(name, None, batch_size):
            if cursor_column not in batch.columns:
                raise ConnectorError(f"colonne de suivi inconnue : {cursor_column}")
            values = batch[cursor_column]
            if isinstance(since, pd.Timestamp):
                values = pd.to_datetime(values, errors="coerce")
            changed = batch[values > since]
            if len(changed):
                yield changed.reset_index(drop=True)
