"""Rôles, permissions et journal d'audit."""

import json
import threading
from datetime import UTC, datetime
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict


class AccessDenied(PermissionError):
    pass


class AccessPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    roles: dict[str, list[str]]
    anomaly_families: dict[str, list[str]]

    def allows(self, role: str, tool: str) -> bool:
        return tool in self.roles.get(role, [])

    def families(self, role: str) -> list[str]:
        return self.anomaly_families.get(role, [])


def load_policy(path: str | Path) -> AccessPolicy:
    with open(path, encoding="utf-8") as handle:
        return AccessPolicy.model_validate(yaml.safe_load(handle))


class AuditLog:
    """Une ligne JSON par appel d'outil, ajoutée à la fin du fichier."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def record(self, **entry: object) -> None:
        line = json.dumps(
            {"at": datetime.now(UTC).isoformat(timespec="milliseconds"), **entry},
            ensure_ascii=False,
            default=str,
        )
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(line + "\n")
