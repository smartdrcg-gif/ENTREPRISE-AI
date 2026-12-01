"""Réglages de la détection, lus dans un fichier YAML."""

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

AtLeastOne = Annotated[int, Field(ge=1)]
Share = Annotated[float, Field(ge=0, le=1)]
Positive = Annotated[float, Field(gt=0)]
Method = Literal["statistical", "isolation_forest"]

FAMILIES = ("expense", "site_activity", "absence", "stock", "supplier", "churn")


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Family(Strict):
    method: Method
    threshold: Positive
    merge_gap_days: AtLeastOne
    tolerance_days: Annotated[int, Field(ge=0)]


class Forest(Strict):
    trees: AtLeastOne
    alert_quantile: Annotated[float, Field(gt=0.5, lt=1)]
    min_training_rows: AtLeastOne


class Severity(Strict):
    weight_strength: Share
    impact_reference_days: Positive
    medium: Annotated[int, Field(ge=0, le=100)]
    high: Annotated[int, Field(ge=0, le=100)]


class AnomalyConfig(Strict):
    seed: Annotated[int, Field(ge=0)]
    warmup_days: AtLeastOne
    history_days: AtLeastOne
    families: dict[str, Family]
    isolation_forest: Forest
    severity: Severity

    @model_validator(mode="after")
    def _every_family(self) -> "AnomalyConfig":
        if set(self.families) != set(FAMILIES):
            raise ValueError(f"familles attendues : {', '.join(FAMILIES)}")
        return self


def load_config(path: str | Path) -> AnomalyConfig:
    with open(path, encoding="utf-8") as handle:
        return AnomalyConfig.model_validate(yaml.safe_load(handle))
