"""Une installation complète en miniature : données, modèles entraînés, configurations."""

import shutil
from pathlib import Path

import pytest
import yaml
from ea_learning.cli import train
from ea_learning.config import load_config as load_learning
from ea_predict.factory import open_gateway, open_service
from ea_predict.service import TenantService
from ea_sim.config import SimulationConfig
from ea_sim.config import load_config as load_profile
from ea_sim.engine import simulate
from ea_sim.export import export

ROOT = Path(__file__).resolve().parents[3]


def build_installation(root: Path) -> Path:
    """Retourne le dossier du tenant ; les configurations sont réduites pour la vitesse."""
    shutil.copytree(ROOT / "configs", root / "configs")
    learning = yaml.safe_load((root / "configs" / "learning.yaml").read_text(encoding="utf-8"))
    learning["backtest"] = {"folds": 3, "validation_folds": 2, "fold_days": 45}
    small = {"horizons": [1, 7, 14], "origin_stride": 5, "horizon_buckets": [7, 14, 90]}
    learning["tasks"] = {
        "sales": small,
        "workload": small | {"origin_stride": 2},
        "cash": {"horizons": [30, 60], "origin_stride": 2, "horizon_buckets": [30, 60, 90]},
    }
    for name in ("lightgbm", "lightgbm_small"):
        learning["models"][name] |= {"n_estimators": 50, "learning_rate": 0.15}
    (root / "configs" / "learning.yaml").write_text(yaml.safe_dump(learning), encoding="utf-8")

    planning = yaml.safe_load((root / "configs" / "planning.yaml").read_text(encoding="utf-8"))
    planning["solver"] = {"time_limit": 2.0, "workers": 8}
    (root / "configs" / "planning.yaml").write_text(yaml.safe_dump(planning), encoding="utf-8")

    profile = load_profile(root / "configs" / "distribution_pme.yaml").model_dump()
    profile |= {"months": 18, "products": 20, "suppliers": 6, "customers": 120}
    profile["economy"]["fx_shocks"] = []
    data = export(simulate(SimulationConfig.model_validate(profile)), root / "data" / "synthetic")
    train(
        data,
        load_learning(root / "configs" / "learning.yaml"),
        ["sales", "workload", "cash"],
        root / "data" / "models",
        root / "reports" / "learning.md",
        None,
    )
    return data


@pytest.fixture(scope="session")
def installation(tmp_path_factory) -> tuple[Path, Path]:
    root = tmp_path_factory.mktemp("installation")
    return root, build_installation(root)


@pytest.fixture(scope="session")
def service(installation) -> TenantService:
    root, data = installation
    return open_service(data, root)


@pytest.fixture
def direction(service):
    return open_gateway(service, "direction", "test")
