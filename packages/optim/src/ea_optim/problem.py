"""Description d'un problème de planning pour une équipe, et mesure d'un planning."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import PlanningConfig


@dataclass(frozen=True)
class Team:
    """Les personnes d'un service sur un site, et la charge à couvrir.

    Matrices personnes × jours ; l'horizon commence un lundi et couvre des semaines
    entières.
    """

    site_id: str
    department_id: str
    employees: list[str]
    hourly_cost: np.ndarray  # coût d'une heure normale, USD
    skills: dict[str, np.ndarray]  # compétence -> personnes qui la détiennent
    dates: pd.DatetimeIndex
    demand: np.ndarray  # heures nouvelles attendues par jour
    available: np.ndarray  # faux : jour de fermeture ou congé
    usual_rest: np.ndarray  # jour de repos habituel (0 = lundi), -1 s'il n'y en a pas
    worked_before: np.ndarray  # personnes × derniers jours précédant l'horizon
    initial_backlog: float
    absence_rate: float

    def __post_init__(self) -> None:
        n, days = len(self.employees), len(self.dates)
        if days % 7 or self.dates[0].day_of_week != 0:
            raise ValueError("l'horizon doit commencer un lundi et couvrir des semaines entières")
        if self.available.shape != (n, days) or self.demand.shape != (days,):
            raise ValueError("dimensions incohérentes")
        if (self.demand < 0).any() or not 0 <= self.absence_rate < 1:
            raise ValueError("charge ou taux d'absence invalide")

    @property
    def name(self) -> str:
        return f"{self.site_id}/{self.department_id}"

    @property
    def weeks(self) -> list[slice]:
        return [slice(start, start + 7) for start in range(0, len(self.dates), 7)]

    def required_days(self, config: PlanningConfig) -> np.ndarray:
        """Jours dus par personne et par semaine."""
        possible = np.stack([self.available[:, w].sum(axis=1) for w in self.weeks], axis=1)
        return np.minimum(possible, config.rules.contract_days_per_week)

    def overtime_rate(self, config: PlanningConfig) -> np.ndarray:
        return self.hourly_cost * config.costs.overtime_multiplier


@dataclass(frozen=True)
class Plan:
    works: np.ndarray  # personnes × jours, booléen
    overtime: np.ndarray  # personnes × jours, heures


@dataclass(frozen=True)
class Metrics:
    overtime_hours: float
    overtime_cost_usd: float
    delayed_hour_days: float  # somme journalière du travail en attente
    final_backlog_hours: float
    missing_skill_days: int
    short_days: int
    max_overtime_per_person: float
    total_cost_usd: float  # heures sup et pénalités : ce que l'on minimise


def capacity(team: Team, plan: Plan, config: PlanningConfig) -> np.ndarray:
    """Heures disponibles par jour, absences habituelles déduites."""
    regular = plan.works.sum(axis=0) * config.rules.hours_per_day * (1 - team.absence_rate)
    return regular + plan.overtime.sum(axis=0)


def backlog(team: Team, available_hours: np.ndarray) -> np.ndarray:
    pending = team.initial_backlog
    result = np.empty(len(team.dates))
    for day, (new, hours) in enumerate(zip(team.demand, available_hours, strict=True)):
        pending = max(0.0, pending + new - hours)
        result[day] = pending
    return result


def measure(team: Team, plan: Plan, config: PlanningConfig) -> Metrics:
    costs = config.costs
    rates = team.overtime_rate(config)
    waiting = backlog(team, capacity(team, plan, config))
    open_days = team.available.any(axis=0)
    missing = sum(
        int((open_days & ~plan.works[holders].any(axis=0)).sum())
        for holders in team.skills.values()
    )
    planned = np.stack([plan.works[:, w].sum(axis=1) for w in team.weeks], axis=1)
    short = int(np.clip(team.required_days(config) - planned, 0, None).sum())
    overtime_cost = float(rates @ plan.overtime.sum(axis=1))
    average = float(rates.mean())
    sundays = plan.works[:, team.dates.day_of_week == 6].sum(axis=1)
    per_person = plan.overtime.sum(axis=1)
    total = (
        overtime_cost
        + average * costs.delay_penalty * float(waiting.sum())
        + average * costs.unfinished_penalty * float(waiting[-1])
        + costs.missing_skill_penalty_usd * missing
        + costs.short_day_penalty_usd * short
        + costs.fairness_overtime_usd * float(per_person.max())
        + costs.fairness_sunday_usd * float(sundays.max())
    )
    return Metrics(
        overtime_hours=float(plan.overtime.sum()),
        overtime_cost_usd=overtime_cost,
        delayed_hour_days=float(waiting.sum()),
        final_backlog_hours=float(waiting[-1]),
        missing_skill_days=missing,
        short_days=short,
        max_overtime_per_person=float(per_person.max()),
        total_cost_usd=float(total),
    )


def violations(team: Team, plan: Plan, config: PlanningConfig) -> list[str]:
    """Règles dures non respectées ; une liste vide signifie que le planning est valide."""
    rules = config.rules
    found = []
    if (plan.works & ~team.available).any():
        found.append("travail un jour de fermeture ou de congé")
    if (plan.overtime[~plan.works] > 1e-6).any():
        found.append("heures supplémentaires un jour non travaillé")
    if (plan.overtime > rules.max_overtime_hours_per_day + 1e-6).any():
        found.append("dépassement du maximum journalier d'heures supplémentaires")
    required = team.required_days(config)
    budget = rules.overtime_budget_hours_per_employee_week
    for number, week in enumerate(team.weeks):
        if (plan.works[:, week].sum(axis=1) > required[:, number]).any():
            found.append(f"plus de jours que dus, semaine {number + 1}")
        extra = plan.overtime[:, week].sum(axis=1)
        hours = plan.works[:, week].sum(axis=1) * rules.hours_per_day + extra
        if (hours > rules.max_weekly_hours + 1e-6).any():
            found.append(f"durée hebdomadaire dépassée, semaine {number + 1}")
        if budget is not None and extra.sum() > budget * len(team.employees) + 1e-6:
            found.append(f"budget d'heures supplémentaires dépassé, semaine {number + 1}")
    history = team.worked_before.shape[1]
    sequence = np.concatenate([team.worked_before, plan.works], axis=1).astype(int)
    window = rules.max_consecutive_days + 1
    for start in range(sequence.shape[1] - window + 1):
        # Seules les fenêtres touchant l'horizon peuvent être corrigées.
        if (
            start + window > history
            and (sequence[:, start : start + window].sum(1) == window).any()
        ):
            found.append("trop de jours travaillés d'affilée")
            break
    return found
