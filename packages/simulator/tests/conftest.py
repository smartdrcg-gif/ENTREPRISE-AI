import pytest
from ea_sim.config import SimulationConfig, load_config
from ea_sim.engine import SimulationResult, simulate
from sim_helpers import CONFIGS, with_changes


@pytest.fixture(scope="session")
def base_config() -> SimulationConfig:
    return load_config(CONFIGS / "distribution_pme.yaml")


@pytest.fixture(scope="session")
def short_config(base_config) -> SimulationConfig:
    """Profil réduit à 12 mois, pour des tests rapides."""
    return with_changes(base_config, months=12, economy__fx_shocks=[])


@pytest.fixture(scope="session")
def result(base_config) -> SimulationResult:
    """Profil de distribution complet (36 mois)."""
    return simulate(base_config)


@pytest.fixture(scope="session")
def tables(result):
    return result.tables
