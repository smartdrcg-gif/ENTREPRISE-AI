"""Aides partagées par les tests du simulateur."""

from pathlib import Path

from ea_sim.config import SimulationConfig

ROOT = Path(__file__).resolve().parents[3]
CONFIGS = ROOT / "configs"


def with_changes(config: SimulationConfig, **changes) -> SimulationConfig:
    """Copie validée d'une configuration ; `section__cle` modifie une valeur imbriquée."""
    data = config.model_dump()
    for key, value in changes.items():
        *path, last = key.split("__")
        node = data
        for part in path:
            node = node[part]
        node[last] = value
    return SimulationConfig.model_validate(data)
