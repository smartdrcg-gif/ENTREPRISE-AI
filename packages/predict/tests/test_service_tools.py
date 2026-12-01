import json

import pytest
from ea_predict.access import AccessDenied
from ea_predict.factory import open_gateway
from ea_predict.tools import TOOLS, ConfirmationRequired


def _audit(service) -> list[dict]:
    path = service.paths.audit / f"{service.tenant_id}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_kpis_match_canonical_data(direction, service):
    result = direction.call("get_business_kpis")
    assert result["synthetic_data"] is True and result["tenant_id"] == "SIM-0001"
    data = result["data"]
    sales = service.source["sales_line"]
    expected = sales[sales["date"].between(data["start"], data["end"])]["amount_usd"].sum()
    assert data["indicators"]["revenue_usd"]["value"] == pytest.approx(expected, abs=0.01)
    assert "change_pct" in data["indicators"]["revenue_usd"]


def test_financial_summary_is_consistent(direction):
    data = direction.call("get_financial_summary")["data"]
    assert data["result_usd"] == pytest.approx(data["income_usd"] - data["expense_usd"], abs=0.02)
    assert data["customer_receivables_usd"] >= 0
    assert {c["currency"] for c in data["cash_by_currency"]} == {"USD", "CDF"}


@pytest.mark.parametrize("metric", ["revenue", "cash_flow"])
def test_variance_decomposition_adds_up(direction, metric):
    data = direction.call(
        "explain_variance",
        {
            "metric": metric,
            "start": "2024-05-01",
            "end": "2024-05-31",
            "reference_start": "2024-04-01",
            "reference_end": "2024-04-30",
        },
    )["data"]
    assert sum(data["effects_usd"].values()) == pytest.approx(data["change_usd"], abs=0.5)


def test_sales_forecast_with_intervals(direction, service):
    data = direction.call("forecast_sales", {"days": 21})["data"]
    assert len(data["daily"]) == 21 and len(data["weekly_units"]) == 3
    assert data["daily"][0]["date"] > str(service.last_day.date())
    assert all(0 <= d["low"] <= d["units"] <= d["high"] for d in data["daily"])
    assert data["total_units"] == pytest.approx(sum(d["units"] for d in data["daily"]), abs=3)
    assert data["model"]["code"] == "AI-COM-001"


def test_sales_forecast_scopes(direction):
    site = direction.call("forecast_sales", {"days": 7, "site_id": "SIT-0001"})["data"]
    total = direction.call("forecast_sales", {"days": 7})["data"]
    assert 0 < site["total_units"] < total["total_units"]
    one = direction.call(
        "forecast_sales", {"days": 7, "site_id": "SIT-0001", "product_id": "PRD-0001"}
    )["data"]
    assert one["total_units"] <= site["total_units"]
    for arguments, message in [
        ({"product_id": "PRD-0001"}, "préciser le site"),
        ({"site_id": "SIT-9999"}, "site inconnu"),
    ]:
        with pytest.raises(ValueError, match=message):
            direction.call("forecast_sales", arguments)


def test_cash_and_workload_forecasts(direction, service):
    cash = direction.call("forecast_cashflow", {"horizon_days": 45})["data"]
    assert [p["horizon_days"] for p in cash["positions"]] == [30, 45]
    assert all(p["low_usd"] <= p["cash_usd"] <= p["high_usd"] for p in cash["positions"])
    assert cash["model"]["warnings"]
    work = direction.call("forecast_workload", {"days": 14})["data"]
    assert len(work["teams"]) == 6
    assert all(t["total_hours"] > 0 for t in work["teams"])


def test_anomalies_respect_role(service):
    manager = open_gateway(service, "exploitation", "test")
    found = manager.call("detect_anomalies", {"start": "2023-07-01", "limit": 50})["data"]
    assert found["total"] > 0
    allowed = set(manager.policy.families("exploitation"))
    assert {a["family"] for a in found["alerts"]} <= allowed
    finance = open_gateway(service, "finance", "test")
    other = finance.call("detect_anomalies", {"start": "2023-07-01", "limit": 50})["data"]
    assert "absence" not in {a["family"] for a in other["alerts"]}


def test_schedule_is_a_proposal_without_personal_data(direction):
    data = direction.call("optimize_staff_schedule", {"weeks": 1})["data"]
    assert "rien n'est appliqué" in data["status"]
    assert "EMP-" not in json.dumps(data)


@pytest.mark.parametrize(
    ("role", "tool"),
    [
        ("lecteur", "get_financial_summary"),
        ("finance", "optimize_staff_schedule"),
        ("exploitation", "forecast_cashflow"),
        ("direction", "delete_everything"),
    ],
)
def test_permissions_are_enforced_and_logged(service, role, tool):
    gateway = open_gateway(service, role, "test")
    with pytest.raises(AccessDenied):
        gateway.call(tool)
    last = _audit(service)[-1]
    assert (last["role"], last["tool"], last["status"]) == (role, tool, "denied")


def test_invalid_arguments_are_refused(direction, service):
    for tool, arguments in [
        ("forecast_sales", {"days": 500}),
        ("forecast_sales", {"site_id": "../../etc"}),
        ("get_business_kpis", {"inconnu": 1}),
        ("get_business_kpis", {"start": "1990-01-01", "end": "1990-02-01"}),
    ]:
        with pytest.raises(ValueError):
            direction.call(tool, arguments)
    assert _audit(service)[-1]["status"] in ("invalid", "error")


def test_write_needs_human_confirmation(direction, service):
    arguments = {"recommendation_id": "ALT-00001", "verdict": "false_positive"}
    path = service.paths.feedback / "SIM-0001.jsonl"
    path.unlink(missing_ok=True)
    with pytest.raises(ConfirmationRequired):
        direction.call("submit_recommendation_feedback", arguments)
    # Le modèle ne peut pas se confirmer lui-même par un argument.
    with pytest.raises(ValueError):
        direction.call("submit_recommendation_feedback", arguments | {"confirmed": True})
    assert not path.exists()
    direction.call("submit_recommendation_feedback", arguments, confirmed=True)
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["verdict"] == "false_positive" and record["tenant_id"] == "SIM-0001"


def test_only_one_tool_writes():
    assert [t.name for t in TOOLS.values() if t.risk == "write"] == [
        "submit_recommendation_feedback"
    ]


def test_unknown_role_is_refused(service):
    with pytest.raises(ValueError, match="rôle inconnu"):
        open_gateway(service, "root", "test")
