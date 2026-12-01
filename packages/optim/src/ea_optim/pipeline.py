"""Prévoir la charge, optimiser le planning, comparer. Rien n'est appliqué automatiquement."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
from ea_canonical.zones import DataLake
from ea_learning.config import LearningConfig
from ea_learning.forecast import WorkloadForecast, forecast_workload
from ea_learning.source import Source, load_source

from .config import PlanningConfig
from .inputs import build_teams, planning_origin, with_demand
from .naive import naive_plan, reactive_overtime
from .problem import Metrics, Team, measure
from .report import render
from .solver import Solution, limits, solve


@dataclass(frozen=True)
class TeamResult:
    team: Team
    solution: Solution
    optimized: Metrics
    usual: Metrics
    limits: list[str]
    # Mêmes jours travaillés rejoués sur la charge réelle, si elle est connue.
    replay_optimized: Metrics | None
    replay_usual: Metrics | None


@dataclass(frozen=True)
class Planning:
    origin: pd.Timestamp
    forecast: WorkloadForecast
    teams: list[TeamResult]

    def schedule(self) -> pd.DataFrame:
        rows = []
        for result in self.teams:
            team, plan = result.team, result.solution.plan
            for person, employee in enumerate(team.employees):
                for day, date in enumerate(team.dates):
                    if plan.works[person, day]:
                        rows.append(
                            {
                                "date": date.date(),
                                "site_id": team.site_id,
                                "department_id": team.department_id,
                                "employee_id": employee,
                                "overtime_hours": round(float(plan.overtime[person, day]), 1),
                                "status": "proposition",
                            }
                        )
        return pd.DataFrame(rows).sort_values(
            ["date", "site_id", "department_id", "employee_id"], ignore_index=True
        )


def plan_team(team: Team, config: PlanningConfig, actual: pd.DataFrame | None = None) -> TeamResult:
    solution = solve(team, config)
    usual = naive_plan(team, config)
    replay_optimized = replay_usual = None
    if actual is not None:
        real = with_demand(team, actual)
        replay_optimized = measure(
            real, reactive_overtime(real, solution.plan.works, config), config
        )
        replay_usual = measure(real, reactive_overtime(real, usual.works, config), config)
    return TeamResult(
        team=team,
        solution=solution,
        optimized=measure(team, solution.plan, config),
        usual=measure(team, usual, config),
        limits=limits(team, solution.plan, config),
        replay_optimized=replay_optimized,
        replay_usual=replay_usual,
    )


def plan(
    source: Source,
    employees: pd.DataFrame,
    employee_skills: pd.DataFrame,
    config: PlanningConfig,
    learning: LearningConfig,
    origin: pd.Timestamp | None = None,
    leave: pd.DataFrame | None = None,
) -> Planning:
    """Planning des semaines suivant `origin`, avec les seules données connues à cette date."""
    last = source.days[-1] if origin is None else pd.Timestamp(origin)
    if not source.days[0] <= last <= source.days[-1]:
        raise ValueError("date de départ en dehors des données")
    origin = planning_origin(last)
    known = source.until(origin)
    horizon = 7 * config.weeks
    forecast = forecast_workload(known, learning, horizon)
    teams = build_teams(
        known,
        employees,
        employee_skills,
        forecast.frame,
        config,
        learning.calendar.holidays,
        leave,
    )
    actual = None
    if origin + pd.Timedelta(days=horizon) <= source.days[-1]:
        actual = source["workload_day"]
    return Planning(origin, forecast, [plan_team(team, config, actual) for team in teams])


def plan_tenant(
    data_dir: str | Path,
    config: PlanningConfig,
    learning: LearningConfig,
    out_dir: str | Path,
    report_file: str | Path,
    origin: str | None = None,
    leave_file: str | Path | None = None,
) -> Planning:
    data_dir = Path(data_dir).resolve()
    lake = DataLake(data_dir.parent, data_dir.name)
    metadata_file = data_dir / "metadata.json"
    metadata = (
        json.loads(metadata_file.read_text(encoding="utf-8")) if metadata_file.exists() else {}
    )
    source = load_source(lake)
    employees = lake.read_canonical("employee")
    for column in ("hire_date", "end_date"):
        employees[column] = pd.to_datetime(employees[column])
    leave = None
    if leave_file:
        leave = pd.read_csv(leave_file, parse_dates=["date"])
        if not {"employee_id", "date"} <= set(leave.columns):
            raise ValueError("le fichier de congés doit avoir les colonnes employee_id et date")
        unknown = set(leave["employee_id"]) - set(employees["employee_id"])
        if unknown:
            raise ValueError(f"employés inconnus dans les congés : {sorted(unknown)[:5]}")

    planning = plan(
        source,
        employees,
        lake.read_canonical("employee_skill"),
        config,
        learning,
        origin,
        leave,
    )
    out = Path(out_dir) / lake.tenant_id
    out.mkdir(parents=True, exist_ok=True)
    planning.schedule().to_csv(out / "schedule.csv", index=False, lineterminator="\n")
    summary = [
        {
            "team": r.team.name,
            "status": r.solution.status,
            "gap": r.solution.gap,
            "optimized": asdict(r.optimized),
            "usual": asdict(r.usual),
            "replay_optimized": asdict(r.replay_optimized) if r.replay_optimized else None,
            "replay_usual": asdict(r.replay_usual) if r.replay_usual else None,
            "limits": r.limits,
        }
        for r in planning.teams
    ]
    text = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    (out / "summary.json").write_text(text, encoding="utf-8", newline="\n")

    report = Path(report_file)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        render(lake.tenant_id, bool(metadata.get("synthetic", False)), planning),
        encoding="utf-8",
        newline="\n",
    )
    return planning
