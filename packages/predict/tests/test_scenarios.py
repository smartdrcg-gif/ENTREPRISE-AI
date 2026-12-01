import json

import pandas as pd
import pytest
from ea_predict.access import AccessDenied
from ea_predict.factory import open_gateway


def _best_customer(service) -> str:
    sales = service.source["sales_order"]
    recent = sales[sales["date"] > service.last_day - pd.Timedelta(days=90)]
    return recent.groupby("customer_id")["amount_usd"].sum().idxmax()


def test_replenishment_proposal(direction):
    data = direction.call("optimize_replenishment", {"limit": 5})["data"]
    assert "aucune commande n'est envoyée" in data["status"]
    assert data["lines_to_order"] > 0 and len(data["most_urgent"]) <= 5
    assert data["total_cost_usd"] == pytest.approx(
        sum(data["payments_by_month_usd"].values()), abs=3
    )
    stock = [line["days_of_stock"] for line in data["most_urgent"]]
    assert stock == sorted(stock)


def test_replenishment_budget(direction):
    full = direction.call("optimize_replenishment")["data"]
    budget = round(full["total_cost_usd"] / 2)
    limited = direction.call("optimize_replenishment", {"budget_usd": budget})["data"]
    assert limited["total_cost_usd"] <= budget + 1
    assert limited["units_not_funded"] > 0
    with pytest.raises(ValueError, match="budget"):
        direction.call("optimize_replenishment", {"budget_usd": 10, "site_id": "SIT-0001"})


def test_customer_loss(direction, service):
    data = direction.call(
        "simulate_scenario", {"type": "customer_loss", "customer_id": _best_customer(service)}
    )["data"]
    assert data["difference"]["revenue_usd"] < 0
    assert data["difference"]["gross_margin_usd"] < 0
    assert 0 < data["share_of_revenue_pct"] < 100
    assert data["assumptions"] and "ni une prévision" in data["note"]


def test_fx_shock_direction(direction):
    def run(change):
        arguments = {"type": "fx_shock", "change_pct": change}
        return direction.call("simulate_scenario", arguments)["data"]["difference"]

    up, none = run(20), run(0)
    assert up["cdf_cash_value_usd"] <= 0 and up["revenue_usd"] < 0
    assert up["cdf_base_salaries_usd"] <= 0
    assert all(value == 0 for value in none.values())


def test_hiring_reduces_overtime_but_costs_salaries(direction):
    arguments = {
        "type": "hire",
        "site_id": "SIT-0001",
        "department_id": "DEP-LOGISTIQUE",
        "count": 3,
        "horizon_days": 14,
    }
    data = direction.call("simulate_scenario", arguments)["data"]
    assert data["difference"]["headcount"] == 3
    assert data["difference"]["overtime_hours"] <= 0.5
    assert data["difference"]["delayed_hour_days"] <= 0.5
    assert data["difference"]["overtime_plus_new_salaries_usd"] > 0
    assert "NOUVEAU" not in json.dumps(data)


@pytest.mark.parametrize(
    "arguments",
    [
        {"type": "customer_loss"},
        {"type": "fx_shock"},
        {"type": "hire", "site_id": "SIT-0001"},
        {"type": "customer_loss", "customer_id": "CUS-9999"},
        {"type": "hire", "site_id": "SIT-0001", "department_id": "DEP-INCONNU"},
        {"type": "magie"},
    ],
)
def test_incomplete_or_unknown_scenarios(direction, arguments):
    with pytest.raises(ValueError):
        direction.call("simulate_scenario", arguments)


def test_new_tools_follow_roles(service):
    with pytest.raises(AccessDenied):
        open_gateway(service, "finance", "test").call("optimize_replenishment")
    with pytest.raises(AccessDenied):
        open_gateway(service, "exploitation", "test").call("simulate_scenario", {})
