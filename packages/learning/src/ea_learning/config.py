"""Configuration d'entraînement, lue dans un fichier YAML."""

from pathlib import Path
from typing import Annotated

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

AtLeastOne = Annotated[int, Field(ge=1)]
Level = Annotated[float, Field(gt=0, lt=1)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Calendar(Strict):
    holidays: list[tuple[int, int]]  # (mois, jour)


class Backtest(Strict):
    folds: Annotated[int, Field(ge=2)]
    validation_folds: AtLeastOne
    fold_days: AtLeastOne

    @model_validator(mode="after")
    def _keep_a_test_fold(self) -> "Backtest":
        if self.validation_folds >= self.folds:
            raise ValueError("il faut au moins une fenêtre de test après la validation")
        return self


class Intervals(Strict):
    coverage: Annotated[list[Level], Field(min_length=1)]


class Task(Strict):
    horizons: Annotated[list[AtLeastOne], Field(min_length=1)]
    origin_stride: AtLeastOne
    horizon_buckets: Annotated[list[AtLeastOne], Field(min_length=1)]

    @model_validator(mode="after")
    def _buckets_cover_horizons(self) -> "Task":
        if sorted(self.horizon_buckets) != self.horizon_buckets:
            raise ValueError("horizon_buckets doit être croissant")
        if max(self.horizons) > self.horizon_buckets[-1]:
            raise ValueError("horizon_buckets ne couvre pas tous les horizons")
        return self


class LearningConfig(Strict):
    seed: Annotated[int, Field(ge=0)]
    calendar: Calendar
    backtest: Backtest
    intervals: Intervals
    tasks: dict[str, Task]
    models: dict[str, dict[str, float | int]]


def load_config(path: str | Path) -> LearningConfig:
    with open(path, encoding="utf-8") as handle:
        return LearningConfig.model_validate(yaml.safe_load(handle))
