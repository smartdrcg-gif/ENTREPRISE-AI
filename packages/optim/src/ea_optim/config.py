"""Règles, coûts et réglages du solveur, lus dans un fichier YAML."""

from pathlib import Path
from typing import Annotated

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

AtLeastOne = Annotated[int, Field(ge=1)]
NonNegative = Annotated[float, Field(ge=0)]
Positive = Annotated[float, Field(gt=0)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Rules(Strict):
    hours_per_day: Annotated[int, Field(ge=1, le=12)]
    max_overtime_hours_per_day: Annotated[int, Field(ge=0, le=12)]
    max_weekly_hours: AtLeastOne
    contract_days_per_week: Annotated[int, Field(ge=1, le=7)]
    max_consecutive_days: Annotated[int, Field(ge=1, le=13)]
    overtime_budget_hours_per_employee_week: NonNegative | None

    @model_validator(mode="after")
    def _contract_fits_week(self) -> "Rules":
        if self.contract_days_per_week * self.hours_per_day > self.max_weekly_hours:
            raise ValueError("la durée contractuelle dépasse le maximum hebdomadaire")
        return self


class Costs(Strict):
    monthly_hours: Positive
    overtime_multiplier: Positive
    delay_penalty: NonNegative
    unfinished_penalty: NonNegative
    missing_skill_penalty_usd: NonNegative
    short_day_penalty_usd: NonNegative
    fairness_overtime_usd: NonNegative
    fairness_sunday_usd: NonNegative


class Workload(Strict):
    availability_history_days: AtLeastOne
    usual_rest_history_days: AtLeastOne


class Solver(Strict):
    time_limit: Positive
    workers: AtLeastOne


class PlanningConfig(Strict):
    seed: Annotated[int, Field(ge=0)]
    weeks: Annotated[int, Field(ge=1, le=8)]
    rules: Rules
    costs: Costs
    workload: Workload
    solver: Solver


def load_config(path: str | Path) -> PlanningConfig:
    with open(path, encoding="utf-8") as handle:
        return PlanningConfig.model_validate(yaml.safe_load(handle))
