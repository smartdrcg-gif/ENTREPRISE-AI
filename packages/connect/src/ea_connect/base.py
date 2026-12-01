"""Contrat commun des connecteurs (SPEC section 7). Tous sont en lecture seule."""

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass

import pandas as pd


class ConnectorError(RuntimeError):
    """Erreur de connexion ou de lecture ; son message ne contient aucun secret."""


@dataclass(frozen=True)
class ColumnInfo:
    name: str
    type: str  # string, integer, number, boolean, date, timestamp, other
    nullable: bool = True
    primary_key: bool = False
    references: str | None = None  # « table.colonne »


@dataclass(frozen=True)
class ObjectInfo:
    """Une table, une vue, un fichier ou une feuille."""

    name: str
    kind: str
    rows: int | None = None


class BaseConnector(ABC):
    source_system: str

    @abstractmethod
    def connect(self) -> None: ...

    @abstractmethod
    def test_connection(self) -> bool: ...

    @abstractmethod
    def discover(self) -> list[ObjectInfo]:
        """Les objets disponibles, avec leur nombre de lignes quand il est connu."""

    @abstractmethod
    def get_schema(self, name: str) -> list[ColumnInfo]: ...

    @abstractmethod
    def extract(
        self, name: str, columns: list[str] | None = None, batch_size: int = 50_000
    ) -> Iterator[pd.DataFrame]: ...

    @abstractmethod
    def get_changes(
        self, name: str, cursor_column: str, since: object, batch_size: int = 50_000
    ) -> Iterator[pd.DataFrame]:
        """Lignes dont `cursor_column` dépasse `since`."""

    @abstractmethod
    def close(self) -> None: ...

    def __enter__(self) -> "BaseConnector":
        self.connect()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
