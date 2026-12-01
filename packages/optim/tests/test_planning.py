"""Scénarios construits, dont la bonne réponse est connue."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ea_optim.config import PlanningConfig, load_config
from ea_optim.naive import naive_plan
from ea_optim.problem import Plan, Team, measure, violations
from ea_optim.solver import limits, solve

ROOT = Path(__file__).resolve().parents[3]
MONDAY = pd.Timestamp("2025-03-03")


def settings(**changes) -> PlanningConfig:
    data = load_config(ROOT / "configs" / "planning.yaml").model_dump()
    data["solver"] = {"time_limit": 5.0, "workers": 8}
    for key, value in changes.items():
        section, name = key.split("__")
        data[section][name] = value
    return PlanningConfig.model_validate(data)


def make_team(demand, people=4, weeks=1, **changes) -> Team:
    days = 7 * weeks
    daily = np.tile(demand, weeks) if len(demand) == 7 else np.asarray(demand)
    team = Team(
        site_id="SIT-1",
        department_id="DEP-1",
        employees=[f"E{i}" for i in range(people)],
        hourly_cost=np.full(people, 2.0),
        skills={},
        dates=pd.date_range(MONDAY, periods=days),
        demand=daily.astype(float),
        available=np.ones((people, days), dtype=bool),
        usual_rest=np.zeros(people, dtype=int),  # tout le monde se repose le lundi
        worked_before=np.zeros((people, 6), dtype=bool),
        initial_backlog=0.0,
        absence_rate=0.0,
    )
    return replace(team, **changes)


# Pic le lundi, creux le dimanche ; 6 jours dus par personne.
MONDAY_PEAK = [32, 32, 32, 32, 32, 32, 0]


def test_rest_days_move_away_from_the_peak():
    team = make_team(MONDAY_PEAK)
    config = settings()
    usual = measure(team, naive_plan(team, config), config)
    solution = solve(team, config)
    best = measure(team, solution.plan, config)
    assert usual.overtime_hours + usual.delayed_hour_days > 0
    assert best.overtime_hours == 0 and best.delayed_hour_days == 0
    assert not solution.plan.works[:, 6].any()
    assert solution.status == "optimal"
    assert violations(team, solution.plan, config) == []
    assert limits(team, solution.plan, config) == []


def test_excess_work_uses_overtime_within_limits():
    team = make_team([40] * 7)
    config = settings()
    solution = solve(team, config)
    assert violations(team, solution.plan, config) == []
    assert solution.plan.overtime.sum() > 0
    assert solution.plan.overtime.max() <= config.rules.max_overtime_hours_per_day


def test_impossible_load_is_reported_not_hidden():
    team = make_team([100] * 7)
    config = settings()
    solution = solve(team, config)
    result = measure(team, solution.plan, config)
    assert violations(team, solution.plan, config) == []
    assert result.final_backlog_hours > 100
    assert any("effectif insuffisant" in text for text in limits(team, solution.plan, config))


def test_overtime_budget_is_a_hard_limit():
    team = make_team([40] * 7)
    config = settings(rules__overtime_budget_hours_per_employee_week=2.0)
    for plan in (solve(team, config).plan, naive_plan(team, config)):
        assert plan.overtime.sum() <= 8 + 1e-6
        assert violations(team, plan, config) == []
    assert any("budget" in t for t in limits(team, solve(team, config).plan, config))


def test_weekly_hours_limit():
    team = make_team([60] * 7)
    config = settings(rules__max_weekly_hours=50)
    plan = solve(team, config).plan
    hours = plan.works.sum(axis=1) * 8 + plan.overtime.sum(axis=1)
    assert hours.max() <= 50 + 1e-6


def test_leave_and_closed_days_are_respected():
    available = np.ones((4, 7), dtype=bool)
    available[:, 6] = False
    available[0, :3] = False
    team = make_team(MONDAY_PEAK, available=available)
    config = settings()
    for plan in (solve(team, config).plan, naive_plan(team, config)):
        assert not (plan.works & ~available).any()
        assert violations(team, plan, config) == []
        assert plan.works[0].sum() == 3


def test_consecutive_days_include_history():
    worked = np.zeros((4, 6), dtype=bool)
    worked[0] = True  # six jours d'affilée avant l'horizon
    team = make_team(MONDAY_PEAK, worked_before=worked)
    config = settings()
    for plan in (solve(team, config).plan, naive_plan(team, config)):
        assert not plan.works[0, 0]
        assert violations(team, plan, config) == []


def test_conflicting_rest_costs_a_day_instead_of_failing():
    """Repos du lundi puis jeudi fermé : six jours dus seraient plus de six d'affilée."""
    available = np.ones((4, 14), dtype=bool)
    available[:, 7 + 3] = False
    worked = np.ones((4, 6), dtype=bool)
    team = make_team([20] * 14, weeks=2, available=available, worked_before=worked)
    config = settings()
    solution = solve(team, config)
    assert violations(team, solution.plan, config) == []
    result = measure(team, solution.plan, config)
    assert result.short_days > 0
    assert any("repos" in text for text in limits(team, solution.plan, config))


def test_required_skill_is_covered_every_open_day():
    holders = np.array([True, True, False, False])
    team = make_team(MONDAY_PEAK, skills={"conduite": holders})
    config = settings()
    solution = solve(team, config)
    assert measure(team, solution.plan, config).missing_skill_days == 0
    assert solution.plan.works[holders].any(axis=0).all()


def test_overtime_is_shared_fairly():
    team = make_team([36] * 7)
    config = settings()
    per_person = solve(team, config).plan.overtime.sum(axis=1)
    assert per_person.max() - per_person.min() <= 3


def test_optimized_never_worse_than_usual():
    rng = np.random.default_rng(0)
    config = settings()
    for _ in range(4):
        team = make_team(rng.uniform(5, 45, 14), people=5, weeks=2, absence_rate=0.05)
        usual = measure(team, naive_plan(team, config), config)
        solution = solve(team, config)
        assert violations(team, solution.plan, config) == []
        assert measure(team, solution.plan, config).total_cost_usd <= usual.total_cost_usd + 1e-6


def test_same_input_same_plan():
    team = make_team([36, 20, 40, 10, 44, 30, 5], people=5, absence_rate=0.04)
    config = settings()
    first, second = solve(team, config).plan, solve(team, config).plan
    np.testing.assert_array_equal(first.works, second.works)
    np.testing.assert_allclose(first.overtime, second.overtime)


def test_violations_detects_broken_plans():
    team = make_team(MONDAY_PEAK)
    config = settings()
    everything = Plan(np.ones((4, 7), dtype=bool), np.full((4, 7), 5.0))
    found = " ".join(violations(team, everything, config))
    assert "journalier" in found and "hebdomadaire" in found and "d'affilée" in found


def test_invalid_inputs_are_refused():
    with pytest.raises(ValueError, match="lundi"):
        make_team(MONDAY_PEAK, dates=pd.date_range("2025-03-04", periods=7))
    with pytest.raises(ValueError, match="maximum hebdomadaire"):
        settings(rules__max_weekly_hours=40)
