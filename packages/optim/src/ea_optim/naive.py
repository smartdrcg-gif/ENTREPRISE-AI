"""Planning de comparaison : les habitudes actuelles et des heures sup au fil de l'eau."""

import numpy as np

from .config import PlanningConfig
from .problem import Plan, Team


def usual_days(team: Team, config: PlanningConfig) -> np.ndarray:
    """Chacun travaille ses jours dus et garde, si possible, son repos habituel."""
    works = np.zeros_like(team.available)
    required = team.required_days(config)
    weekday = team.dates.day_of_week.to_numpy()
    history = team.worked_before.shape[1]
    limit = config.rules.max_consecutive_days
    for person in range(len(team.employees)):
        run = 0
        for value in team.worked_before[person, max(0, history - limit) :]:
            run = run + 1 if value else 0
        for number, week in enumerate(team.weeks):
            days = np.arange(week.start, week.stop)[team.available[person, week]]
            # Le jour de repos habituel est écarté en premier, puis les derniers jours.
            order = sorted(days, key=lambda d: (weekday[d] == team.usual_rest[person], d))
            chosen = set(order[: required[person, number]])
            for day in range(week.start, week.stop):
                if day in chosen and run == limit:
                    spare = [d for d in days if d > day and d not in chosen]
                    chosen.discard(day)
                    if spare:
                        chosen.add(spare[0])
                run = run + 1 if day in chosen else 0
                works[person, day] = day in chosen
    return works


def reactive_overtime(team: Team, works: np.ndarray, config: PlanningConfig) -> Plan:
    """Heures sup décidées le jour même, réparties entre les présents, dans les règles."""
    rules = config.rules
    overtime = np.zeros(works.shape)
    budget = rules.overtime_budget_hours_per_employee_week
    pending = team.initial_backlog
    for week in team.weeks:
        weekly_room = rules.max_weekly_hours - works[:, week].sum(axis=1) * rules.hours_per_day
        weekly_room = weekly_room.astype(float)
        team_room = np.inf if budget is None else budget * len(team.employees)
        for day in range(week.start, week.stop):
            on_duty = np.flatnonzero(works[:, day])
            regular = len(on_duty) * rules.hours_per_day * (1 - team.absence_rate)
            need = max(0.0, pending + team.demand[day] - regular)
            limits = np.minimum(rules.max_overtime_hours_per_day, weekly_room[on_duty])
            possible = min(need, float(limits.sum()) * (1 - team.absence_rate), team_room)
            if possible > 0:
                # Les moins sollicités de la semaine d'abord, à parts égales.
                remaining = possible
                order = np.argsort(-weekly_room[on_duty], kind="stable")
                for rank, index in enumerate(order):
                    share = min(remaining / (len(order) - rank), limits[index])
                    overtime[on_duty[index], day] = share
                    remaining -= share
            done = float(overtime[:, day].sum())
            weekly_room -= overtime[:, day]
            team_room -= done
            pending = max(0.0, pending + team.demand[day] - regular - done)
    return Plan(works, overtime)


def naive_plan(team: Team, config: PlanningConfig) -> Plan:
    return reactive_overtime(team, usual_days(team, config), config)
