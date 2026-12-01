from pathlib import Path

import pytest
from ea_learning.config import LearningConfig, load_config
from ea_learning.source import Source, load_source
from ea_sim.config import SimulationConfig
from ea_sim.config import load_config as load_profile
from ea_sim.engine import simulate
from ea_sim.export import export

ROOT = Path(__file__).resolve().parents[3]


def small_config() -> LearningConfig:
    """Configuration réduite pour des tests rapides."""
    data = load_config(ROOT / "configs" / "learning.yaml").model_dump()
    data["backtest"] = {"folds": 3, "validation_folds": 2, "fold_days": 45}
    data["tasks"] = {
        "sales": {"horizons": [1, 7, 14], "origin_stride": 5, "horizon_buckets": [7, 14]},
        "workload": {"horizons": [1, 7, 14], "origin_stride": 2, "horizon_buckets": [7, 14]},
        "cash": {"horizons": [30, 60], "origin_stride": 2, "horizon_buckets": [30, 60]},
    }
    for name in ("lightgbm", "lightgbm_small"):
        # Peu d'arbres : un pas plus grand évite un sous-apprentissage artificiel.
        data["models"][name] |= {"n_estimators": 60, "learning_rate": 0.15}
    return LearningConfig.model_validate(data)


@pytest.fixture(scope="session")
def config() -> LearningConfig:
    return small_config()


@pytest.fixture(scope="session")
def tenant_dir(tmp_path_factory) -> Path:
    """Jeu synthétique de 18 mois, écrit comme le ferait `ea-sim`."""
    data = load_profile(ROOT / "configs" / "distribution_pme.yaml").model_dump()
    data |= {"months": 18, "products": 30, "suppliers": 8, "customers": 150}
    data["economy"]["fx_shocks"] = []
    root = tmp_path_factory.mktemp("learning")
    return export(simulate(SimulationConfig.model_validate(data)), root)


@pytest.fixture(scope="session")
def source(tenant_dir) -> Source:
    from ea_canonical.zones import DataLake

    return load_source(DataLake(tenant_dir.parent, tenant_dir.name))
