"""Éléments partagés par les processus : configuration, contexte, journal des tables."""

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from .config import SimulationConfig
from .context import Context
from .entities import Entities


class Recorder:
    """Accumule les lignes des tables de faits, colonne par colonne."""

    def __init__(self) -> None:
        self.tables: dict[str, dict[str, list[Any]]] = defaultdict(lambda: defaultdict(list))

    def add(self, table: str, **row: Any) -> None:
        columns = self.tables[table]
        for name, value in row.items():
            columns[name].append(value)

    def count(self, table: str) -> int:
        columns = self.tables.get(table)
        return len(next(iter(columns.values()))) if columns else 0


@dataclass
class World:
    config: SimulationConfig
    context: Context
    entities: Entities
    records: Recorder = field(default_factory=Recorder)
    _sequences: dict[str, int] = field(default_factory=lambda: defaultdict(int))

    def new_id(self, prefix: str) -> str:
        self._sequences[prefix] += 1
        return f"{prefix}-{self._sequences[prefix]:07d}"
