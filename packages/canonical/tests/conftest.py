from pathlib import Path

import pytest
from ea_canonical.zones import DataLake
from ea_sim.canonical_export import to_canonical
from ea_sim.config import SimulationConfig, load_config
from ea_sim.engine import simulate
from ea_sim.export import export

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="session")
def simulation():
    """Profil de distribution réduit à 8 mois."""
    data = load_config(ROOT / "configs" / "distribution_pme.yaml").model_dump()
    data["months"] = 8
    data["economy"]["fx_shocks"] = []
    return simulate(SimulationConfig.model_validate(data))


@pytest.fixture(scope="session")
def canonical(simulation):
    return to_canonical(simulation)


@pytest.fixture(scope="session")
def lake(simulation, tmp_path_factory) -> DataLake:
    root = tmp_path_factory.mktemp("lake")
    export(simulation, root)
    return DataLake(root, simulation.config.tenant_id)
