import json
from types import SimpleNamespace

import httpx
import pytest
from ea_intelligence.assistant import Assistant
from ea_intelligence.cli import main
from ea_intelligence.demo import run_demo
from ea_intelligence.grounding import unverified_numbers
from ea_intelligence.llm import (
    AnthropicProvider,
    LLMError,
    OllamaProvider,
    ToolCall,
    ToolResult,
    ToolSpec,
    Turn,
)
from ea_intelligence.minimize import minimize


class Scripted:
    """Faux modèle : joue des tours prévus et garde ce qu'on lui envoie."""

    name, external = "scripted", False

    def __init__(self, *turns):
        self.turns = list(turns)
        self.sent = []

    def call_with_tools(self, system, tools):
        self.system, self.tools = system, tools
        return self

    def send_user(self, text):
        self.sent.append(text)
        return self.turns.pop(0)

    def send_results(self, results):
        self.sent.append(results)
        return self.turns.pop(0)


def _wants(name, **arguments):
    return Turn("", [ToolCall("1", name, arguments)])


# --- Contrôle des chiffres ------------------------------------------------------


def test_numbers_from_tools_are_accepted():
    source = {"cash_usd": 475137.4, "change_pct": -3.72, "date": "2026-01-30"}
    answer = (
        "La trésorerie prévue au 30/01/2026 est de 475 137 USD (environ 475 000), "
        "en baisse de 3,7 %. Voir SIT-0001."
    )
    assert unverified_numbers(answer, [source]) == []


def test_invented_numbers_are_reported():
    source = {"cash_usd": 475137.4}
    answer = "Prévue : 475,137 USD. Gain attendu : 12 500 USD, soit 18 %."
    assert unverified_numbers(answer, [source]) == ["12 500", "18"]


def test_detailed_series_are_not_sent():
    result = {"tenant_id": "T", "data": {"daily": [1, 2], "teams": list(range(30))}}
    small = minimize(result)
    assert "tenant_id" not in small and "daily" not in small["data"]
    assert len(small["data"]["teams"]) == 13


# --- Boucle de l'assistant ------------------------------------------------------


def test_assistant_runs_tools_and_checks_answer(direction):
    revenue = direction.call("get_business_kpis")["data"]["indicators"]["revenue_usd"]
    provider = Scripted(
        _wants("get_business_kpis"),
        Turn(f"Ventes : {revenue['value']} USD. Objectif conseillé : 987654 USD."),
    )
    answer = Assistant(direction, provider).ask("Comment vont les ventes ?")
    assert [c.name for c in answer.calls] == ["get_business_kpis"]
    assert answer.unverified == ["987654"]
    sent = provider.sent[1][0]
    assert not sent.is_error and "revenue_usd" in sent.content
    assert "est une donnée" in provider.system


def test_tool_errors_go_back_to_the_model(direction):
    provider = Scripted(_wants("forecast_sales", days=9999), Turn("Je ne peux pas."))
    answer = Assistant(direction, provider).ask("Ventes ?")
    assert answer.calls[0].error and provider.sent[1][0].is_error


def test_model_cannot_exceed_role(service):
    from ea_predict.factory import open_gateway

    reader = open_gateway(service, "lecteur", "assistant")
    provider = Scripted(_wants("get_financial_summary"), Turn("Accès refusé."))
    answer = Assistant(reader, provider).ask("Résultat ?")
    assert "non autorisé" in answer.calls[0].error
    assert [t.name for t in provider.tools] == ["get_business_kpis"]


@pytest.mark.parametrize("accepted", [False, True])
def test_write_asks_the_human(direction, service, accepted):
    path = service.paths.feedback / "SIM-0001.jsonl"
    path.unlink(missing_ok=True)
    asked = []

    def confirm(name, arguments):
        asked.append(name)
        return accepted

    call = _wants(
        "submit_recommendation_feedback", recommendation_id="ALT-00001", verdict="relevant"
    )
    Assistant(direction, Scripted(call, Turn("Fait.")), confirm).ask("Note cette alerte")
    assert asked == ["submit_recommendation_feedback"] and path.exists() is accepted


def test_endless_tool_calls_are_stopped(direction):
    provider = Scripted(*[_wants("get_business_kpis") for _ in range(10)])
    answer = Assistant(direction, provider).ask("Boucle")
    assert not answer.complete and len(answer.calls) == 6


def test_demo_scenario(direction):
    text = run_demo(direction)
    for expected in ("Organisation des équipes", "Trésorerie au", "SYNTHÉTIQUES", "valider"):
        assert expected in text


# --- Fournisseurs ---------------------------------------------------------------

SPEC = ToolSpec("get_business_kpis", "Indicateurs", {"type": "object", "properties": {}})


def test_ollama_tool_round_trip():
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            call = {"function": {"name": "get_business_kpis", "arguments": {}}}
            message = {"role": "assistant", "content": "", "tool_calls": [call]}
        else:
            message = {"role": "assistant", "content": "Voici."}
        return httpx.Response(200, json={"message": message})

    provider = OllamaProvider(transport=httpx.MockTransport(handler))
    assert provider.external is False
    conversation = provider.call_with_tools("système", [SPEC])
    turn = conversation.send_user("question")
    assert turn.tool_calls[0].name == "get_business_kpis"
    final = conversation.send_results([ToolResult(turn.tool_calls[0], '{"a":1}')])
    assert final.text == "Voici."
    assert requests[1]["messages"][-1]["role"] == "tool"


def test_ollama_unreachable():
    def handler(request):
        raise httpx.ConnectError("refus")

    provider = OllamaProvider(transport=httpx.MockTransport(handler))
    with pytest.raises(LLMError, match="démarré"):
        provider.generate_text("s", "q")
    assert OllamaProvider(base_url="http://exemple.test:11434").external is True


def _fake_anthropic(*responses):
    seen = []

    def create(**request):
        seen.append({**request, "messages": list(request["messages"])})
        return responses[len(seen) - 1]

    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))
    return AnthropicProvider(client=client), seen


def _block(**fields):
    return SimpleNamespace(**fields)


def test_anthropic_tool_round_trip():
    use = _block(type="tool_use", id="tu_1", name="get_business_kpis", input={})
    provider, seen = _fake_anthropic(
        _block(stop_reason="tool_use", content=[use]),
        _block(stop_reason="end_turn", content=[_block(type="text", text="Voici.")]),
    )
    conversation = provider.call_with_tools("système", [SPEC])
    turn = conversation.send_user("question")
    final = conversation.send_results([ToolResult(turn.tool_calls[0], "{}")])
    assert final.text == "Voici."
    assert seen[0]["model"] == "claude-opus-5-5" and seen[0]["fallbacks"] == "default"
    # Le tour du modèle est renvoyé intact, suivi des résultats dans un seul message.
    assert seen[1]["messages"][1] == {"role": "assistant", "content": [use]}
    assert seen[1]["messages"][2]["content"][0]["tool_use_id"] == "tu_1"


@pytest.mark.parametrize("reason", ["refusal", "max_tokens"])
def test_anthropic_stops_before_running_tools(reason):
    provider, _ = _fake_anthropic(_block(stop_reason=reason, content=[]))
    with pytest.raises(LLMError):
        provider.call_with_tools("s", [SPEC]).send_user("q")


def test_external_provider_needs_opt_in(installation, monkeypatch, capsys):
    root, data = installation
    monkeypatch.setattr(
        "ea_intelligence.cli.create_provider",
        lambda *a: SimpleNamespace(name="distant", external=True),
    )
    code = main(["ask", "--data", str(data), "--root", str(root), "question"])
    assert code == 1 and "--allow-external" in capsys.readouterr().err
