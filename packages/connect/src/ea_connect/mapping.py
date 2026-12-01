"""Mapping versionné d'une source vers le modèle canonique.

Une proposition ne sert à rien tant qu'un humain ne l'a pas approuvée. Chaque
enregistrement crée une nouvelle version ; aucune n'est réécrite.
"""

import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from ea_canonical.entities import ENTITIES
from pydantic import BaseModel, ConfigDict, Field, model_validator

# Champs ajoutés par l'ingestion : ils ne se mappent pas.
SYSTEM_FIELDS = ("tenant_id", "source_system", "source_record_id", "schema_version", "ingested_at")
Confidence = Annotated[float, Field(ge=0, le=1)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FieldMapping(Strict):
    """Soit une colonne source (avec table de correspondance facultative), soit une constante."""

    source: str | None = None
    constant: Any = None
    values: dict[str, Any] | None = None
    confidence: Confidence | None = None

    @model_validator(mode="after")
    def _one_origin(self) -> "FieldMapping":
        if (self.source is None) == (self.constant is None):
            raise ValueError("indiquer soit `source`, soit `constant`")
        if self.values is not None and self.source is None:
            raise ValueError("`values` exige une colonne `source`")
        return self


class EntityMapping(Strict):
    object: str
    columns: dict[str, FieldMapping]
    # Colonne source -> valeurs retenues ; les autres lignes ne sont pas importées.
    where: dict[str, list[Any]] = Field(default_factory=dict)
    confidence: Confidence | None = None
    missing_required: list[str] = Field(default_factory=list)


class Mapping(Strict):
    source_system: Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]+$")]
    version: Annotated[int, Field(ge=1)] = 1
    status: Literal["proposed", "approved"] = "proposed"
    approved_by: str | None = None
    approved_at: str | None = None
    timezone: str = "Africa/Kinshasa"
    entities: dict[str, EntityMapping]

    @model_validator(mode="after")
    def _known_targets(self) -> "Mapping":
        for name, entity in self.entities.items():
            if name not in ENTITIES:
                raise ValueError(f"entité canonique inconnue : {name}")
            fields = set(ENTITIES[name].model_fields) - set(SYSTEM_FIELDS)
            unknown = set(entity.columns) - fields
            if unknown:
                raise ValueError(f"{name} : champs inconnus {sorted(unknown)}")
        if self.status == "approved" and not self.approved_by:
            raise ValueError("un mapping approuvé doit nommer qui l'a approuvé")
        return self


def required_fields(entity: str) -> list[str]:
    return [
        name
        for name, field in ENTITIES[entity].model_fields.items()
        if field.is_required() and name not in SYSTEM_FIELDS
    ]


def load_mapping(path: str | Path) -> Mapping:
    with open(path, encoding="utf-8") as handle:
        return Mapping.model_validate(yaml.safe_load(handle))


def _versions(folder: Path) -> list[int]:
    found = [re.fullmatch(r"v(\d+)\.yaml", p.name) for p in folder.glob("v*.yaml")]
    return [int(m.group(1)) for m in found if m]


def save_mapping(mapping: Mapping, root: str | Path) -> Path:
    """Écrit <root>/<source>/vNNN.yaml avec le numéro de version suivant."""
    folder = Path(root) / mapping.source_system
    folder.mkdir(parents=True, exist_ok=True)
    version = max(_versions(folder), default=0) + 1
    numbered = mapping.model_copy(update={"version": version})
    path = folder / f"v{version:03d}.yaml"
    text = yaml.safe_dump(
        numbered.model_dump(exclude_none=True), allow_unicode=True, sort_keys=False
    )
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    return path


def approve(path: str | Path, approver: str, root: str | Path) -> Path:
    """Valide une proposition relue : crée une nouvelle version approuvée."""
    mapping = load_mapping(path)
    if not approver.strip():
        raise ValueError("indiquer le nom de la personne qui approuve")
    incomplete = {
        name: sorted(set(required_fields(name)) - set(entity.columns) - _derivable(entity))
        for name, entity in mapping.entities.items()
    }
    incomplete = {name: fields for name, fields in incomplete.items() if fields}
    if incomplete:
        details = "; ".join(f"{n} : {', '.join(f)}" for n, f in incomplete.items())
        raise ValueError(f"champs obligatoires non renseignés — {details}")
    approved = mapping.model_dump() | {
        "status": "approved",
        "approved_by": approver.strip(),
        "approved_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    for entity in approved["entities"].values():
        entity["missing_required"] = []
    return save_mapping(Mapping.model_validate(approved), root)


def _derivable(entity: EntityMapping) -> set[str]:
    """Champs que l'ingestion sait calculer à partir des autres."""
    derived = set()
    if "amount_original" in entity.columns:
        derived.add("amount_usd")
        currency = entity.columns.get("currency")
        if currency is not None and currency.constant == "USD":
            derived.add("fx_rate")
    return derived
