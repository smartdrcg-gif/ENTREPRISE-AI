"""Charge de travail, plannings, absences, heures supplémentaires et pointages."""

from dataclasses import dataclass
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from ..anomalies import AnomalyPlan
from ..rng import stream
from ..world import World


@dataclass(frozen=True)
class Team:
    """Un service sur un site."""

    site: int
    site_id: str
    department_id: str
    members: np.ndarray
    hours_per_unit: float
    fixed_hours: float


class WorkforceProcess:
    def __init__(self, world: World) -> None:
        self.world = world
        config = world.config
        work = config.workforce
        employees = world.entities.employees
        sites = world.entities.sites
        self.employee_ids = employees["employee_id"].to_numpy()
        self.rest_day = employees["rest_weekday"].to_numpy()
        self.teams: list[Team] = []
        for dept in world.entities.departments.itertuples():
            weights = sites["size_weight"].to_numpy().copy()
            if dept.head_office_only:
                weights[1:] = 0
            for site, site_id in enumerate(sites["site_id"]):
                if not weights[site]:
                    continue
                members = np.flatnonzero(
                    (employees["site_id"] == site_id)
                    & (employees["department_id"] == dept.department_id)
                )
                fixed = dept.fixed_hours_per_day * weights[site] / weights.sum()
                self.teams.append(
                    Team(site, site_id, dept.department_id, members, dept.hours_per_unit, fixed)
                )
        self.backlog = np.zeros(len(self.teams))
        rng = stream(config.seed, "absences")
        shape = (world.context.n_days, len(employees))
        self.absence_draw = rng.random(shape)
        reasons = list(work.absence_reasons)
        p = np.array([work.absence_reasons[r] for r in reasons])
        self.reason = rng.choice(reasons, shape, p=p / p.sum())
        self.zone = ZoneInfo(config.timezone)
        # Heures supplémentaires cumulées depuis la dernière paie.
        self.month_overtime = np.zeros(len(employees))

    def step(self, t: int, units_sold: np.ndarray, plan: AnomalyPlan) -> None:
        world = self.world
        work = world.config.workforce
        context = world.context
        day = context.dates[t]
        site_open = bool(context.is_open[t])
        local = day.to_pydatetime().replace(hour=work.shift_start_hour, tzinfo=self.zone)
        start = pd.Timestamp(local).tz_convert("UTC")
        outages = {a.entity_index: a.parameter for a in plan.of_type("machine_or_system_outage", t)}
        surges = {a.entity_id: a.parameter for a in plan.of_type("abnormal_absenteeism", t)}
        seasonal = work.absence_month_factors.get(int(context.month[t]), 1.0)
        # La charge fixe baisse les jours de faible activité et disparaît à la fermeture.
        weekly = world.config.demand.weekly_pattern[context.weekday[t]]
        fixed_share = min(1.0, weekly) if site_open else 0.0

        for k, team in enumerate(self.teams):
            scheduled = team.members[self.rest_day[team.members] != context.weekday[t]]
            if not site_open:
                scheduled = scheduled[:0]
            rate = surges.get(
                f"{team.site_id}/{team.department_id}", work.base_absence_rate * seasonal
            )
            absent = self.absence_draw[t, scheduled] < rate
            present = scheduled[~absent]
            self._record_schedule(t, start, team, scheduled, absent)

            volume = int(units_sold[team.site])
            new_hours = volume * team.hours_per_unit + (fixed_share * team.fixed_hours)
            carried = float(self.backlog[k])
            needed = new_hours + carried
            factor = outages.get(team.site, 1.0)
            capacity = len(present) * work.hours_per_day * factor
            # Une panne réduit aussi le travail réalisable en heures supplémentaires.
            overtime_cap = len(present) * work.max_overtime_hours_per_day * factor
            overtime = min(max(0.0, needed - capacity), overtime_cap)
            processed = min(needed, capacity + overtime)
            self.backlog[k] = needed - processed

            if len(present):
                each = overtime / len(present)
                self.month_overtime[present] += each
                end = start + pd.Timedelta(hours=work.hours_per_day + each)
                for employee in present.tolist():
                    world.records.add(
                        "timesheets",
                        employee_id=self.employee_ids[employee],
                        date=day,
                        site_id=team.site_id,
                        department_id=team.department_id,
                        start_at=start,
                        end_at=end.floor("s"),
                        regular_hours=work.hours_per_day,
                        overtime_hours=each,
                    )
            world.records.add(
                "workload_daily",
                date=day,
                site_id=team.site_id,
                department_id=team.department_id,
                units_sold=volume,
                new_hours=new_hours,
                backlog_in_hours=carried,
                hours_needed=needed,
                scheduled_employees=len(scheduled),
                present_employees=len(present),
                capacity_hours=capacity,
                overtime_hours=overtime,
                processed_hours=processed,
                backlog_hours=float(self.backlog[k]),
            )

    def _record_schedule(
        self, t: int, start: pd.Timestamp, team: Team, scheduled: np.ndarray, absent: np.ndarray
    ) -> None:
        world = self.world
        day = world.context.dates[t]
        end = start + pd.Timedelta(hours=world.config.workforce.hours_per_day)
        for employee, is_absent in zip(scheduled.tolist(), absent.tolist(), strict=True):
            employee_id = self.employee_ids[employee]
            world.records.add(
                "shifts",
                employee_id=employee_id,
                date=day,
                site_id=team.site_id,
                department_id=team.department_id,
                planned_start_at=start,
                planned_end_at=end,
            )
            if is_absent:
                world.records.add(
                    "absences",
                    employee_id=employee_id,
                    date=day,
                    reason=str(self.reason[t, employee]),
                )
