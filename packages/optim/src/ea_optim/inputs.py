"""Construit les problèmes de chaque équipe à partir du modèle canonique."""

from dataclasses import replace

import numpy as np
import pandas as pd
from ea_learning.source import Source

from .config import PlanningConfig
from .problem import Team


def planning_origin(last_known: pd.Timestamp) -> pd.Timestamp:
    """Dernier dimanche connu : l'horizon commence le lundi qui suit."""
    return last_known - pd.Timedelta(days=(last_known.day_of_week + 1) % 7)


def closed_days(
    source: Source, dates: pd.DatetimeIndex, holidays: list[tuple[int, int]]
) -> np.ndarray:
    """Jours fériés, et jours de semaine jamais travaillés ces huit dernières semaines."""
    recent = source["shift"]
    recent = recent[recent["date"] > source.days[-1] - pd.Timedelta(days=56)]
    worked = set(recent["date"].dt.day_of_week)
    off = set(holidays)
    return np.array([d.day_of_week not in worked or (d.month, d.day) in off for d in dates])


def build_teams(
    source: Source,
    employees: pd.DataFrame,
    employee_skills: pd.DataFrame,
    demand: pd.DataFrame,
    config: PlanningConfig,
    holidays: list[tuple[int, int]],
    leave: pd.DataFrame | None = None,
) -> list[Team]:
    """`demand` : date, site_id, department_id, hours, sur des semaines entières.

    Seules les données de `source`, qui s'arrête avant l'horizon, sont utilisées.
    """
    dates = pd.DatetimeIndex(sorted(demand["date"].unique()))
    last = source.days[-1]
    if dates[0] <= last:
        raise ValueError("l'horizon doit suivre les données connues")
    closed = closed_days(source, dates, holidays)
    hourly = source["contract"].set_index("employee_id")["amount_usd"] / config.costs.monthly_hours
    shifts = source["shift"]
    absences = source["absence"]
    workload = source["workload_day"]
    history = config.rules.max_consecutive_days
    recent_days = pd.date_range(end=last, periods=history, freq="D")
    rest_start = last - pd.Timedelta(days=config.workload.usual_rest_history_days)
    availability_start = last - pd.Timedelta(days=config.workload.availability_history_days)

    teams = []
    for (site, department), wanted in demand.groupby(["site_id", "department_id"], sort=True):
        members = employees[
            (employees["site_id"] == site)
            & (employees["department_id"] == department)
            & (employees["hire_date"] <= dates[-1])
            & ~(employees["end_date"].notna() & (employees["end_date"] < dates[0]))
        ]["employee_id"]
        members = sorted(members)
        if not members:
            raise ValueError(f"aucune personne dans l'équipe {site}/{department}")
        mine = shifts[shifts["employee_id"].isin(members)]

        planned = mine[mine["date"] > availability_start]
        missed = absences[
            absences["employee_id"].isin(members) & (absences["date"] > availability_start)
        ]
        rate = min(0.5, len(missed) / len(planned)) if len(planned) else 0.0

        worked = (
            mine[mine["date"].isin(recent_days)]
            .assign(worked=True)
            .pivot_table(index="employee_id", columns="date", values="worked", aggfunc="any")
            .reindex(index=members, columns=recent_days)
            .eq(True)
            .to_numpy()
        )

        recent = mine[mine["date"] > rest_start]
        open_dates = pd.DatetimeIndex(sorted(shifts.loc[shifts["date"] > rest_start, "date"]
                                             .unique()))  # fmt: skip
        usual = np.full(len(members), -1)
        for index, member in enumerate(members):
            own = set(recent.loc[recent["employee_id"] == member, "date"])
            off = [d.day_of_week for d in open_dates if d not in own]
            if off:
                usual[index] = np.bincount(off, minlength=7).argmax()

        available = np.tile(~closed, (len(members), 1))
        if leave is not None:
            for row in leave[leave["employee_id"].isin(members)].itertuples():
                available[members.index(row.employee_id), dates == row.date] = False

        links = employee_skills[employee_skills["employee_id"].isin(members)]
        skills = {
            skill: np.isin(members, group["employee_id"])
            for skill, group in links.groupby("skill_id", sort=True)
        }

        hours = wanted.set_index("date")["hours"].reindex(dates).fillna(0).to_numpy()
        pending = workload[
            (workload["site_id"] == site)
            & (workload["department_id"] == department)
            & (workload["date"] == last)
        ]["backlog_hours"].sum()
        teams.append(
            Team(
                site_id=site,
                department_id=department,
                employees=members,
                hourly_cost=hourly.reindex(members).to_numpy(float),
                skills=skills,
                dates=dates,
                demand=np.where(closed, 0.0, hours),
                available=available,
                usual_rest=usual,
                worked_before=worked,
                initial_backlog=float(pending),
                absence_rate=float(rate),
            )
        )
    return teams


def with_demand(team: Team, actual: pd.DataFrame) -> Team:
    """La même équipe face à la charge réellement observée, pour rejouer un planning."""
    mine = actual[
        (actual["site_id"] == team.site_id) & (actual["department_id"] == team.department_id)
    ]
    hours = mine.set_index("date")["new_hours"].reindex(team.dates)
    if hours.isna().any():
        raise ValueError("charge réelle incomplète sur la période")
    return replace(team, demand=hours.to_numpy(float))
