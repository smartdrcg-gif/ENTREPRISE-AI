import numpy as np
import pytest
from ea_sim.config import SimulationConfig, load_config
from ea_sim.context import build_context
from ea_sim.entities import build_entities, largest_remainder
from pydantic import ValidationError
from sim_helpers import CONFIGS, with_changes


@pytest.mark.parametrize("name", ["distribution_pme", "industrie_moyenne"])
def test_profiles_are_valid(name):
    assert load_config(CONFIGS / f"{name}.yaml").months == 36


def test_unknown_key_is_rejected(base_config):
    with pytest.raises(ValidationError):
        SimulationConfig.model_validate(base_config.model_dump() | {"inconnu": 1})


def test_channel_shares_must_sum_to_one(base_config):
    with pytest.raises(ValidationError):
        with_changes(base_config, payments__channels={"cash": 0.5})


def test_calendar_and_fx(base_config):
    context = build_context(base_config)
    assert context.n_days == 1096
    assert not context.is_open[context.index_of("2023-06-30")]
    assert (context.fx > 0).all()
    shock = context.index_of("2024-09-15")
    assert context.fx[shock] / context.fx[shock - 1] > 1.09


def test_largest_remainder_keeps_total():
    assert largest_remainder(45, np.array([0.3, 0.45, 0.15, 0.1])).sum() == 45


def test_entities_are_consistent(base_config):
    e = build_entities(base_config)
    assert len(e.employees) == base_config.employees
    assert len(e.products) == base_config.products
    assert len(e.customers) == base_config.customers
    assert set(e.products["supplier_id"]) <= set(e.suppliers["supplier_id"])
    assert set(e.customers["site_id"]) == set(e.sites["site_id"])
    assert set(e.employee_skills["skill_id"]) <= set(e.skills["skill_id"])
    assert (e.products["unit_cost_usd"] < e.products["base_price_usd"]).all()
