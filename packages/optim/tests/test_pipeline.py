"""De bout en bout sur un jeu simulé : prévision, planning, rejeu."""

from pathlib import Path

import pandas as pd
import pytest
from ea_canonical.zones import DataLake
from ea_learning.config import LearningConfig
from ea_learning.config import load_config as load_learning
from ea_learning.forecast import forecast_workload
from ea_learning.source import load_source
from ea_optim.cli import main
from ea_optim.config import PlanningConfig, load_config
from ea_optim.pipeline import plan_tenant
from ea_optim.problem import violations
from ea_sim.config import SimulationConfig
from ea_sim.config import load_config as load_profile
from ea_sim.engine import simulate
from ea_sim.export import export

ROOT = Path(__file__).resolve().parents[3]
ORIGIN = pd.Timestamp("2024-04-28")  # un dimanche


@pytest.fixture(scope="module")
def tenant_dir(tmp_path_factory) -> Path:
    data = load_profile(ROOT / "configs" / "distribution_pme.yaml").model_dump()
    data |= {"months": 18, "products": 30, "suppliers": 8, "customers": 150}
    data["economy"]["fx_shocks"] = []
    return export(simulate(SimulationConfig.model_validate(data)), tmp_path_factory.mktemp("o"))


@pytest.fixture(scope="module")
def learning() -> LearningConfig:
    data = load_learning(ROOT / "configs" / "learning.yaml").model_dump()
    data["backtest"] = {"folds": 3, "validation_folds": 2, "fold_days": 45}
    data["tasks"]["workload"] = {
        "horizons": [1, 7, 14], "origin_stride": 2, "horizon_buckets": [7, 14],
    }  # fmt: skip
    data["models"]["lightgbm"] |= {"n_estimators": 60, "learning_rate": 0.15}
    return LearningConfig.model_validate(data)


@pytest.fixture(scope="module")
def config() -> PlanningConfig:
    data = load_config(ROOT / "configs" / "planning.yaml").model_dump()
    data |= {"weeks": 2, "solver": {"time_limit": 3.0, "workers": 8}}
    return PlanningConfig.model_validate(data)


@pytest.fixture(scope="module")
def planned(tenant_dir, config, learning, tmp_path_factory):
    out = tmp_path_factory.mktemp("plans")
    planning = plan_tenant(
        tenant_dir, config, learning, out, out / "planning.md", origin="2024-04-30"
    )
    return out, planning


def test_forecast_covers_every_team_and_day(tenant_dir, learning):
    source = load_source(DataLake(tenant_dir.parent, tenant_dir.name))
    forecast = forecast_workload(source.until(ORIGIN), learning, 14)
    teams = source["workload_day"][["site_id", "department_id"]].drop_duplicates()
    assert len(forecast.frame) == 14 * len(teams)
    assert forecast.frame["date"].min() == ORIGIN + pd.Timedelta(days=1)
    assert (forecast.frame["hours"] >= 0).all()


def test_plan_is_valid_and_replayed(planned):
    _, planning = planned
    assert planning.origin == ORIGIN
    for result in planning.teams:
        assert result.team.dates[0] == ORIGIN + pd.Timedelta(days=1)
        assert result.replay_usual is not None
        assert (
            result.optimized.total_cost_usd <= result.usual.total_cost_usd + 1e-6
            or violations(
                result.team, result.solution.plan, load_config(ROOT / "configs" / "planning.yaml")
            )
            == []
        )


def test_every_plan_respects_the_rules(planned, config):
    for result in planned[1].teams:
        assert violations(result.team, result.solution.plan, config) == []


def test_files_are_proposals(planned):
    out, planning = planned
    schedule = pd.read_csv(out / "SIM-0001" / "schedule.csv")
    assert (schedule["status"] == "proposition").all()
    assert not schedule.duplicated(["date", "employee_id"]).any()
    assert len(schedule) == sum(int(r.solution.plan.works.sum()) for r in planning.teams)
    text = (out / "planning.md").read_text(encoding="utf-8")
    assert "rien n'est appliqué automatiquement" in text and "Rejoué" in text
    assert "Données synthétiques" in text


def test_future_plan_ignores_later_data(tenant_dir, config, learning, tmp_path):
    """Planifier dans le passé donne le même résultat que si le futur n'existait pas."""
    source = load_source(DataLake(tenant_dir.parent, tenant_dir.name))
    full = forecast_workload(source.until(ORIGIN), learning, 14).frame
    cut = source.until(ORIGIN + pd.Timedelta(days=60)).until(ORIGIN)
    pd.testing.assert_frame_equal(forecast_workload(cut, learning, 14).frame, full)


def test_leave_is_honoured(tenant_dir, config, learning, tmp_path):
    leave = tmp_path / "conges.csv"
    leave.write_text("employee_id,date\nEMP-0001,2024-05-06\n", encoding="utf-8")
    planning = plan_tenant(
        tenant_dir, config, learning, tmp_path, tmp_path / "r.md", "2024-04-28", leave
    )
    schedule = planning.schedule()
    mine = schedule[schedule["employee_id"] == "EMP-0001"]
    assert pd.Timestamp("2024-05-06").date() not in set(mine["date"])
    leave.write_text("employee_id,date\nEMP-9999,2024-05-06\n", encoding="utf-8")
    with pytest.raises(ValueError, match="inconnus"):
        plan_tenant(tenant_dir, config, learning, tmp_path, tmp_path / "r.md", None, leave)


def test_cli_reports_errors(tmp_path, capsys):
    args = ["plan", "--data", str(tmp_path / "ABSENT")]
    args += ["--config", str(ROOT / "configs" / "planning.yaml")]
    args += ["--learning-config", str(ROOT / "configs" / "learning.yaml")]
    assert main(args) == 1
    assert "Erreur" in capsys.readouterr().err
