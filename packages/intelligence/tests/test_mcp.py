"""Le serveur MCP interrogé par un vrai client, en mémoire puis en sous-processus."""

import json
import sys

import anyio
from ea_intelligence.mcp_server import create_server
from ea_predict.factory import open_gateway
from mcp import Client
from mcp.client.stdio import StdioServerParameters, stdio_client


def _run(server, scenario):
    async def main():
        async with Client(server) as client:
            return await scenario(client)

    return anyio.run(main)


def test_lists_read_tools_for_the_role(service):
    async def scenario(client):
        return (await client.list_tools()).tools

    tools = _run(create_server(open_gateway(service, "direction", "mcp")), scenario)
    names = {t.name for t in tools}
    assert "forecast_cashflow" in names and "submit_recommendation_feedback" not in names
    assert all(t.annotations.read_only_hint for t in tools)
    limited = _run(create_server(open_gateway(service, "lecteur", "mcp")), scenario)
    assert [t.name for t in limited] == ["get_business_kpis"]


def test_calls_and_refusals(service):
    async def scenario(client):
        ok = await client.call_tool("get_business_kpis", {})
        denied = await client.call_tool("get_financial_summary", {})
        write = await client.call_tool(
            "submit_recommendation_feedback",
            {"recommendation_id": "ALT-1", "verdict": "relevant"},
        )
        return ok, denied, write

    path = service.paths.feedback / "SIM-0001.jsonl"
    path.unlink(missing_ok=True)
    ok, denied, write = _run(create_server(open_gateway(service, "lecteur", "mcp")), scenario)
    assert not ok.is_error
    assert json.loads(ok.content[0].text)["tool"] == "get_business_kpis"
    assert denied.is_error and "non autorisé" in denied.content[0].text
    assert write.is_error and not path.exists()


def test_stdio_server_process(installation):
    root, data = installation
    command = StdioServerParameters(
        command=sys.executable,
        args=["-m", "ea_intelligence.cli", "mcp", "--data", str(data), "--root", str(root)],
    )

    async def main():
        async with Client(stdio_client(command)) as client:
            tools = (await client.list_tools()).tools
            result = await client.call_tool("get_business_kpis", {})
            return len(tools), result.is_error

    count, failed = anyio.run(main)
    assert count == 10 and not failed
