import pytest
from ea_predict.api import create_app
from ea_predict.tools import TOOLS
from fastapi.testclient import TestClient

# Jetons de test, valables uniquement dans ces tests en mémoire.
DIRECTION = "test-only-direction-token-000000"
READER = "test-only-reader-token-000000000"


@pytest.fixture(scope="module")
def client(service):
    return TestClient(create_app(service, {DIRECTION: "direction", READER: "lecteur"}))


def _auth(token):
    return {"Authorization": f"Bearer {token}"}


def test_health_is_public_but_tools_are_not(client):
    assert client.get("/v1/health").json() == {"status": "ok"}
    assert client.get("/v1/tools").status_code == 401
    assert client.post("/v1/get_business_kpis", json={}).status_code == 401
    wrong = _auth("x" * 32)
    assert client.post("/v1/get_business_kpis", json={}, headers=wrong).status_code == 401


def test_without_configured_token_everything_is_refused(service):
    empty = TestClient(create_app(service, {}))
    assert empty.get("/v1/tools", headers=_auth(DIRECTION)).status_code == 401


def test_short_token_is_rejected(service):
    with pytest.raises(ValueError, match="au moins"):
        create_app(service, {"court": "direction"})


def test_each_tool_has_a_typed_route(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert {f"/v1/{name}" for name in TOOLS} <= set(paths)


def test_call_and_role_limits(client):
    answer = client.post("/v1/get_business_kpis", json={}, headers=_auth(DIRECTION))
    assert answer.status_code == 200
    assert answer.json()["data"]["indicators"]["revenue_usd"]["value"] > 0
    assert [t["name"] for t in client.get("/v1/tools", headers=_auth(READER)).json()] == [
        "get_business_kpis"
    ]
    denied = client.post("/v1/get_financial_summary", json={}, headers=_auth(READER))
    assert denied.status_code == 403


def test_validation_errors(client):
    for body in ({"days": 0}, {"inconnu": 1}, {"site_id": "SIT-9999"}):
        answer = client.post("/v1/forecast_sales", json=body, headers=_auth(DIRECTION))
        assert answer.status_code == 422, body


def test_write_requires_confirmation_header(client):
    body = {"recommendation_id": "ALT-00002", "verdict": "relevant"}
    url = "/v1/submit_recommendation_feedback"
    assert client.post(url, json=body, headers=_auth(DIRECTION)).status_code == 428
    confirmed = _auth(DIRECTION) | {"X-Confirm": "yes"}
    assert client.post(url, json=body, headers=confirmed).status_code == 200


def test_context_describes_the_session(client):
    assert client.get("/v1/context").status_code == 401
    context = client.get("/v1/context", headers=_auth(READER))
    assert context.headers["cache-control"] == "no-store"
    data = context.json()
    assert data["role"] == "lecteur" and data["tools"] == ["get_business_kpis"]
    assert data["synthetic"] is True and data["sites"] and data["departments"]


def test_interface_is_served_with_protective_headers(service, tmp_path):
    (tmp_path / "index.html").write_text("<title>Interface</title>", encoding="utf-8")
    served = TestClient(create_app(service, {DIRECTION: "direction"}, tmp_path))
    page = served.get("/")
    assert page.status_code == 200 and "Interface" in page.text
    assert "default-src 'self'" in page.headers["content-security-policy"]
    # L'interface ne masque ni l'API ni son contrôle d'accès.
    assert served.get("/v1/tools").status_code == 401
    assert served.get("/..%2f..%2fpyproject.toml").status_code == 404
