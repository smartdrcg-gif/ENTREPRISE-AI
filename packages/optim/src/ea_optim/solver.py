"""Modèle CP-SAT : qui travaille quel jour, avec combien d'heures supplémentaires.

CP-SAT ne manipule que des entiers : les heures sont exprimées en centièmes et les
coûts en dix-millièmes d'USD.
"""

from dataclasses import dataclass

import numpy as np
from ortools.sat.python import cp_model

from .config import PlanningConfig
from .naive import naive_plan
from .problem import Plan, Team, measure, violations

SCALE = 100  # centièmes d'heure
MONEY = 10_000  # unités de coût par USD


@dataclass(frozen=True)
class Solution:
    plan: Plan
    status: str  # optimal, faisable ou habituel
    objective_usd: float
    # Écart maximal à l'optimum du modèle, en part de son coût ; None si inconnu.
    gap: float | None


def _gap(cost: float, bound: float) -> float:
    return max(0.0, cost - bound) / cost if cost > 0 else 0.0


def solve(team: Team, config: PlanningConfig) -> Solution:
    rules, costs = config.rules, config.costs
    people, days = team.available.shape
    model = cp_model.CpModel()

    works = [[model.new_bool_var(f"x{e}_{d}") for d in range(days)] for e in range(people)]
    max_extra = rules.max_overtime_hours_per_day * SCALE
    extra = [
        [model.new_int_var(0, max_extra, f"o{e}_{d}") for d in range(days)] for e in range(people)
    ]
    for e in range(people):
        for d in range(days):
            if not team.available[e, d]:
                model.add(works[e][d] == 0)
            model.add(extra[e][d] <= max_extra * works[e][d])

    required = team.required_days(config)
    short_days = []
    budget = rules.overtime_budget_hours_per_employee_week
    for number, week in enumerate(team.weeks):
        span = range(week.start, week.stop)
        for e in range(people):
            due = int(required[e, number])
            short = model.new_int_var(0, due, f"s{e}_{number}")
            model.add(sum(works[e][d] for d in span) + short == due)
            short_days.append(short)
            model.add(
                sum(works[e][d] * rules.hours_per_day * SCALE + extra[e][d] for d in span)
                <= rules.max_weekly_hours * SCALE
            )
        if budget is not None:
            model.add(
                sum(extra[e][d] for e in range(people) for d in span)
                <= int(budget * people * SCALE)
            )

    window = rules.max_consecutive_days + 1
    history = team.worked_before.shape[1]
    for e in range(people):
        sequence = [int(v) for v in team.worked_before[e]] + works[e]
        # Seules les fenêtres qui touchent l'horizon sont contraintes.
        for start in range(max(0, history - window + 1), len(sequence) - window + 1):
            part = sequence[start : start + window]
            past = sum(v for v in part if isinstance(v, int))
            chosen = [v for v in part if not isinstance(v, int)]
            model.add(sum(chosen) <= max(0, window - 1 - past))

    # Travail en attente, report d'un jour sur l'autre.
    effective = int(rules.hours_per_day * (1 - team.absence_rate) * SCALE)
    demand = np.round(team.demand * SCALE).astype(int)
    ceiling = int(round(team.initial_backlog * SCALE) + demand.sum()) + 1
    waiting = [model.new_int_var(0, ceiling, f"b{d}") for d in range(days)]
    previous = int(round(team.initial_backlog * SCALE))
    for d in range(days):
        capacity = sum(works[e][d] * effective + extra[e][d] for e in range(people))
        model.add(waiting[d] >= previous + int(demand[d]) - capacity)
        previous = waiting[d]

    shortages = []
    open_days = team.available.any(axis=0)
    for skill, holders in team.skills.items():
        for d in np.flatnonzero(open_days):
            missing = model.new_bool_var(f"m{skill}_{d}")
            model.add(sum(works[e][d] for e in np.flatnonzero(holders)) + missing >= 1)
            shortages.append(missing)

    most_extra = model.new_int_var(0, max_extra * days, "max_overtime")
    most_sundays = model.new_int_var(0, days // 7, "max_sundays")
    sundays = [d for d in range(days) if team.dates[d].day_of_week == 6]
    for e in range(people):
        model.add(most_extra >= sum(extra[e]))
        model.add(most_sundays >= sum(works[e][d] for d in sundays))

    # Coût d'un centième d'heure supplémentaire.
    rate = np.round(team.overtime_rate(config) * MONEY / SCALE).astype(int)
    average = float(team.overtime_rate(config).mean()) * MONEY / SCALE
    delay = round(average * costs.delay_penalty)
    unfinished = round(average * costs.unfinished_penalty)
    model.minimize(
        sum(int(rate[e]) * extra[e][d] for e in range(people) for d in range(days))
        + delay * sum(waiting)
        + unfinished * waiting[-1]
        + round(costs.missing_skill_penalty_usd * MONEY) * sum(shortages)
        + round(costs.short_day_penalty_usd * MONEY) * sum(short_days)
        + round(costs.fairness_overtime_usd * MONEY / SCALE) * most_extra
        + round(costs.fairness_sunday_usd * MONEY) * most_sundays
    )

    # Le planning habituel sert de point de départ au solveur.
    usual = naive_plan(team, config)
    for e in range(people):
        for d in range(days):
            model.add_hint(works[e][d], bool(usual.works[e, d]))
            model.add_hint(extra[e][d], int(usual.overtime[e, d] * SCALE))

    solver = cp_model.CpSolver()
    parameters = solver.parameters
    parameters.random_seed = config.seed
    parameters.num_workers = config.solver.workers
    # Recherche entrelacée et temps déterministe : même entrée, même résultat.
    parameters.interleave_search = True
    parameters.max_deterministic_time = config.solver.time_limit
    status = solver.solve(model)

    best: Solution | None = None
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        plan = Plan(
            works=np.array([[solver.boolean_value(v) for v in row] for row in works]),
            overtime=np.array([[solver.value(v) for v in row] for row in extra]) / SCALE,
        )
        best = Solution(
            plan,
            "optimal" if status == cp_model.OPTIMAL else "faisable",
            measure(team, plan, config).total_cost_usd,
            _gap(solver.objective_value, solver.best_objective_bound),
        )
    elif status == cp_model.INFEASIBLE:
        raise ValueError(f"{team.name} : aucune solution ne respecte les règles")

    # Ne jamais proposer moins bien que l'habitude quand celle-ci respecte les règles.
    if not violations(team, usual, config):
        usual_cost = measure(team, usual, config).total_cost_usd
        if best is None or usual_cost < best.objective_usd - 1e-6:
            gap = None
            if best:
                gap = _gap(usual_cost * MONEY, solver.best_objective_bound)
            return Solution(usual, "habituel", usual_cost, gap)
    if best is None:
        raise ValueError(f"{team.name} : aucune solution trouvée dans le temps imparti")
    return best


def limits(team: Team, plan: Plan, config: PlanningConfig) -> list[str]:
    """Les contraintes qui bornent la solution, pour pouvoir l'expliquer."""
    rules = config.rules
    metrics = measure(team, plan, config)
    if not (
        metrics.overtime_hours > 0.05
        or metrics.delayed_hour_days > 0.05
        or metrics.missing_skill_days
        or metrics.short_days
    ):
        return []
    found = []
    open_days = team.available.any(axis=0)
    extra = plan.overtime
    full = open_days & (plan.works.sum(axis=0) == team.available.sum(axis=0))
    if full.any():
        found.append(f"toute l'équipe disponible est mobilisée {int(full.sum())} jour(s)")
    at_daily = int((extra >= rules.max_overtime_hours_per_day - 0.05).sum())
    if rules.max_overtime_hours_per_day and at_daily:
        found.append(f"maximum journalier d'heures sup atteint {at_daily} fois")
    for number, week in enumerate(team.weeks):
        hours = plan.works[:, week].sum(1) * rules.hours_per_day + extra[:, week].sum(1)
        saturated = int((hours >= rules.max_weekly_hours - 0.05).sum())
        if saturated:
            found.append(f"semaine {number + 1} : {saturated} personne(s) à la durée maximale")
        budget = rules.overtime_budget_hours_per_employee_week
        if budget is not None and extra[:, week].sum() >= budget * len(team.employees) - 0.5:
            found.append(f"semaine {number + 1} : budget d'heures supplémentaires épuisé")
    if metrics.final_backlog_hours > 0.5:
        found.append(
            f"{metrics.final_backlog_hours:.0f} h restent à faire à la fin : effectif insuffisant"
        )
    if metrics.missing_skill_days:
        found.append(f"compétence absente {metrics.missing_skill_days} fois")
    if metrics.short_days:
        found.append(f"{metrics.short_days} jour(s) dû(s) non planifié(s) pour respecter le repos")
    return found
