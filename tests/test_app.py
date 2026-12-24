import asyncio
import json
import tomllib
import uuid
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

import agent_service
import app as app_mod
from datadog_logs import DatadogLogs, DatadogReader
from run_logging import RunLog, ToolCallRecorder

ROOT = Path(__file__).resolve().parent.parent
AGENT_KEY, LOGS_KEY, DD_API = "agent-key-123456", "logs-key-123456", "0123456789abcdef0123456789abcdef"
MCP_HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}


class ScriptedModel(FakeMessagesListChatModel):
    def bind_tools(self, *a, **k):
        return self


def scripted(*messages):
    return lambda **_: ScriptedModel(responses=list(messages))


@pytest.fixture
def shipped(monkeypatch):
    """App wired with keys set and a Datadog sink whose HTTP calls are captured."""
    for k, v in {"AGENT_API_KEY": AGENT_KEY, "LOGS_API_KEY": LOGS_KEY, "DD_API_KEY": DD_API,
                 "GROQ_API_KEY": "gsk_fakefakefakefakefakefake"}.items():
        monkeypatch.setenv(k, v)
    posted = []
    sink = DatadogLogs("mcp-langchain-agent", transport=httpx.MockTransport(
        lambda r: posted.append(json.loads(r.content)) or httpx.Response(202)))
    monkeypatch.setattr(app_mod, "datadog", sink)
    monkeypatch.setattr(app_mod, "run_log", RunLog(sink))
    return posted


@pytest.fixture
def client(shipped):
    return TestClient(app_mod.app)


def rpc(client, method, params=None, key=AGENT_KEY, version="1.0"):
    headers = {"X-API-Key": key} if key else {}
    if version:
        headers["A2A-Version"] = version
    return client.post("/a2a", headers=headers, json={"jsonrpc": "2.0", "id": 1, "method": method,
                                                      "params": params or {}}).json()


def user_msg(text, **extra):
    return {"message": {"messageId": str(uuid.uuid4()), "role": "ROLE_USER",
                        "parts": [{"text": text}], **extra}}


@pytest.fixture
def fake_agent(monkeypatch):
    """Replace the LLM loop; still records a tool call through the real callback."""
    async def run(text, callbacks):
        tool = uuid.uuid4()
        await callbacks[0].on_tool_start({"name": "add"}, "{'a': 2, 'b': 3, 'api_key': 'SECRETVALUE123'}",
                                         run_id=tool, name="add")
        await callbacks[0].on_tool_end("5", run_id=tool)
        if "boom" in text:
            raise RuntimeError("boom with password=hunter22")
        return "The answer is 5, mail bob@example.com"
    monkeypatch.setattr(agent_service, "run_agent", run)


# ---- A2A discovery -----------------------------------------------------------
def test_agent_card(client, monkeypatch):
    monkeypatch.setenv("PUBLIC_BASE_URL", "https://agent.example.com/")
    card = client.get("/.well-known/agent-card.json").json()  # public: no key
    assert card["supportedInterfaces"] == [{"url": "https://agent.example.com/a2a",
                                            "protocolBinding": "JSONRPC", "protocolVersion": "1.0"}]
    for field in ("name", "description", "version", "capabilities", "defaultInputModes",
                  "defaultOutputModes", "skills"):
        assert field in card
    assert {s["id"] for s in card["skills"]} == {"math"}
    assert all({"id", "name", "description", "tags"} <= set(s) for s in card["skills"])
    assert card["securitySchemes"]["apiKey"]["apiKeySecurityScheme"]["name"] == "X-API-Key"
    assert AGENT_KEY not in json.dumps(card)


def test_card_url_follows_vercel_environment(client, monkeypatch):
    url = lambda: client.get("/.well-known/agent-card.json").json()["supportedInterfaces"][0]["url"]
    monkeypatch.setenv("VERCEL_URL", "proj-abc.vercel.app")
    assert url() == "https://proj-abc.vercel.app/a2a"
    monkeypatch.setenv("VERCEL_ENV", "production")
    monkeypatch.setenv("VERCEL_PROJECT_PRODUCTION_URL", "agent.example.com")
    assert url() == "https://agent.example.com/a2a"


# ---- A2A invocation + logging ------------------------------------------------
def test_send_message_returns_completed_task(client, fake_agent):
    task = rpc(client, "SendMessage", user_msg("what is 2+3"))["result"]["task"]
    assert task["status"]["state"] == "TASK_STATE_COMPLETED"
    assert task["artifacts"][0]["parts"][0]["text"] == "The answer is 5, mail bob@example.com"
    assert task["metadata"]["agentId"] == "mcp-langchain-agent" and task["metadata"]["runId"]
    assert rpc(client, "GetTask", {"id": task["id"]})["result"]["id"] == task["id"]
    assert rpc(client, "CancelTask", {"id": task["id"]})["error"]["code"] == -32002  # already terminal


def test_run_is_shipped_to_datadog_with_required_fields(client, fake_agent, shipped):
    task = rpc(client, "SendMessage", user_msg("mail jane@example.com"))["result"]["task"]
    events = [e for batch in shipped for e in batch]
    assert [e["event"] for e in events] == ["run.started", "run.finished"]
    fin = events[-1]
    assert fin["agent_id"] == "mcp-langchain-agent" and fin["run_id"] == task["metadata"]["runId"]
    assert fin["task_id"] == task["id"] and fin["run_status"] == "success"
    assert fin["started_at"] and fin["timestamp"] and fin["duration_ms"] is not None and fin["error"] is None
    run = fin["run"]
    assert run["finished_at"] and run["tool_calls"][0]["tool_name"] == "add"
    assert run["tool_calls"][0]["status"] == "success" and run["tool_calls"][0]["duration_ms"] is not None
    blob = json.dumps(events)
    for leak in ("jane@example.com", "SECRETVALUE123", "bob@example.com", DD_API):
        assert leak not in blob


def test_failed_run_logs_error_and_fails_task(client, fake_agent, shipped):
    task = rpc(client, "SendMessage", user_msg("boom"))["result"]["task"]
    assert task["status"]["state"] == "TASK_STATE_FAILED" and "hunter22" not in json.dumps(task)
    fin = [e for b in shipped for e in b][-1]
    assert fin["run_status"] == "error" and fin["status"] == "error"
    assert fin["error"]["type"] == "RuntimeError" and "hunter22" not in json.dumps(fin)


def test_timeout_is_recorded(client, monkeypatch, shipped):
    async def slow(text, callbacks):
        await asyncio.sleep(5)
    monkeypatch.setattr(agent_service, "run_agent", slow)
    monkeypatch.setattr(app_mod, "AGENT_TIMEOUT", 0.05)
    task = rpc(client, "SendMessage", user_msg("slow"))["result"]["task"]
    assert task["status"]["state"] == "TASK_STATE_FAILED"
    assert [e for b in shipped for e in b][-1]["run_status"] == "timeout"


def test_a2a_errors(client):
    assert rpc(client, "GetTask", {"id": "nope"})["error"]["code"] == -32001
    assert rpc(client, "Bogus")["error"]["code"] == -32601
    for m in ("SendStreamingMessage", "ListTasks"):
        assert rpc(client, m)["error"]["code"] == -32004
    assert rpc(client, "CreateTaskPushNotificationConfig")["error"]["code"] == -32003
    assert rpc(client, "SendMessage", user_msg("x"), version="0.3")["error"]["code"] == -32009
    bad_role = {"message": {"messageId": "m", "role": "ROLE_AGENT", "parts": [{"text": "x"}]}}
    assert rpc(client, "SendMessage", bad_role)["error"]["code"] == -32602
    no_text = {"message": {"messageId": "m", "role": "ROLE_USER", "parts": [{"url": "http://x"}]}}
    assert rpc(client, "SendMessage", no_text)["error"]["code"] == -32005
    h = {"X-API-Key": AGENT_KEY}
    assert client.post("/a2a", content="{bad", headers={**h, "content-type": "application/json"}).json()["error"]["code"] == -32700
    assert client.post("/a2a", json=[1], headers=h).json()["error"]["code"] == -32600


# ---- MCP: discover and execute tools over HTTP ---------------------------------
def mcp(client, method, params=None, key=AGENT_KEY):
    headers = {**MCP_HEADERS, **({"X-API-Key": key} if key else {})}
    return client.post("/mcp", headers=headers,
                       json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}})


def test_mcp_discovers_and_runs_tools(client):
    init = mcp(client, "initialize", {"protocolVersion": "2025-03-26", "capabilities": {},
                                      "clientInfo": {"name": "external-app", "version": "1"}})
    assert init.status_code == 200 and init.json()["result"]["serverInfo"]["name"] == "agent-tools"
    tools = mcp(client, "tools/list").json()["result"]["tools"]
    names = {t["name"] for t in tools}
    assert names == {"add", "subtract", "multiply", "divide"}
    assert all(t["description"] and t["inputSchema"]["properties"] for t in tools if t["name"] == "add")
    out = mcp(client, "tools/call", {"name": "multiply", "arguments": {"a": 6, "b": 7}}).json()["result"]
    assert out["content"][0]["text"] == "42" and not out.get("isError")


def test_mcp_is_secured(client):
    assert mcp(client, "tools/list", key=None).status_code == 401
    assert mcp(client, "tools/list", key="wrong").status_code == 401
    assert client.get("/mcp").status_code == 405


def test_a_tool_group_that_fails_to_load_is_skipped(monkeypatch):
    monkeypatch.setattr(agent_service, "_cache", None)
    monkeypatch.setattr(agent_service, "SERVER_MODULES", {"math": "mathServer", "broken": "no_such_module"})
    try:
        groups = agent_service.tool_server()[1]
        assert list(groups) == ["math"] and {t["name"] for t in groups["math"]} >= {"add", "divide"}
    finally:
        agent_service._cache = None  # rebuilt with the real module list for later tests


# ---- the real agent loop over in-memory MCP (only the LLM is scripted) --------
def test_real_agent_calls_mcp_tool_and_logs_it(shipped, monkeypatch):
    monkeypatch.setattr(agent_service, "ChatGroq", scripted(
        AIMessage(content="", tool_calls=[{"name": "add", "args": {"a": 2, "b": 3}, "id": "c1"}]),
        AIMessage(content="The sum is 5")))
    record, output = asyncio.run(app_mod.execute("what is 2+3", task_id="t-1", context_id="c-1"))
    assert output == "The sum is 5" and record["status"] == "success"
    assert [c["tool_name"] for c in record["tool_calls"]] == ["add"]
    fin = [e for b in shipped for e in b][-1]
    assert fin["task_id"] == "t-1" and fin["tools_used"] == ["add"]


def test_model_failure_reports_root_cause(shipped, monkeypatch):
    class Boom(ScriptedModel):
        def _generate(self, *a, **k):
            raise PermissionError("invalid key gsk_abcdefghijklmnopqrstuvwx")
    monkeypatch.setattr(agent_service, "ChatGroq", lambda **_: Boom(responses=[AIMessage(content="x")]))
    record, output = asyncio.run(app_mod.execute("hi"))
    assert output is None and record["status"] == "error"
    assert record["error"]["type"] == "PermissionError" and "gsk_abcdef" not in json.dumps(record)


# ---- logs retrieval ----------------------------------------------------------
def logs_reader(monkeypatch, events, calls=None):
    monkeypatch.setenv("DD_APP_KEY", "app-key-0123456789")

    def handler(req):
        if calls is not None:
            calls.append(json.loads(req.content))
        return httpx.Response(200, json={"data": [{"attributes": {"attributes": e}} for e in events]})
    monkeypatch.setattr(app_mod, "reader", DatadogReader("mcp-langchain-agent",
                                                         transport=httpx.MockTransport(handler)))


def test_logs_are_read_from_datadog(client, monkeypatch):
    calls = []
    logs_reader(monkeypatch, [{"event": "run.finished", "run": {"run_id": "r1", "status": "success"}}], calls)
    h = {"X-API-Key": LOGS_KEY}
    assert client.get("/logs", headers=h, params={"status": "success", "limit": 3}).json() == \
        {"runs": [{"run_id": "r1", "status": "success"}]}
    assert '@run_status:"success"' in calls[0]["filter"]["query"]
    assert client.get("/logs/r1", headers=h).json()["run_id"] == "r1"


def test_logs_404_and_datadog_failure(client, monkeypatch):
    h = {"X-API-Key": LOGS_KEY}
    logs_reader(monkeypatch, [])
    assert client.get("/logs/missing", headers=h).status_code == 404
    monkeypatch.setattr(app_mod, "reader", DatadogReader(
        "svc", transport=httpx.MockTransport(lambda r: httpx.Response(500))))
    r = client.get("/logs", headers=h)
    assert r.status_code == 502 and "app-key" not in r.text and DD_API not in r.text


def test_logs_unavailable_without_datadog_search_keys(client):
    assert client.get("/logs", headers={"X-API-Key": LOGS_KEY}).status_code == 503


# ---- security: fail closed ---------------------------------------------------
def test_endpoints_require_their_keys(client):
    assert client.post("/a2a", json={}).status_code == 401
    assert client.get("/logs").status_code == 401
    assert client.get("/logs", headers={"X-API-Key": AGENT_KEY}).status_code == 401  # keys are not interchangeable
    assert client.post("/a2a", json={}, headers={"X-API-Key": LOGS_KEY}).status_code == 401


def test_unconfigured_keys_close_the_endpoints(client, monkeypatch):
    monkeypatch.delenv("AGENT_API_KEY")
    monkeypatch.delenv("LOGS_API_KEY")
    assert client.post("/a2a", json={}, headers={"X-API-Key": "anything"}).status_code == 503
    assert client.get("/logs", headers={"X-API-Key": "anything"}).status_code == 503
    assert mcp(client, "tools/list", key="anything").status_code == 503
    assert client.get("/.well-known/agent-card.json").status_code == 200  # discovery stays public


def test_health_exposes_booleans_only(client):
    body = client.get("/health").json()
    assert body["groq_configured"] is True and body["datadog_ingest"] is True and body["datadog_search"] is False
    text = json.dumps(body)
    for secret in (AGENT_KEY, LOGS_KEY, DD_API, "gsk_fake"):
        assert secret not in text


# ---- deployment files ----------------------------------------------------------
def test_deployment_files_are_minimal_and_consistent():
    assert json.loads((ROOT / "vercel.json").read_text())["framework"] == "fastapi"
    py = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert py["tool"]["vercel"]["entrypoint"] == "app:app"
    deps = " ".join(py["project"]["dependencies"])
    assert "fastapi" in deps and "duckduckgo" not in deps and "mcp>=1.30.0,<2" in deps
    for removed in ("sqlalchemy", "psycopg", "langgraph"):
        assert removed not in deps
    for obsolete in ("render.yaml", "requirements.txt", "api.py", "client.py", "main.py",
                     "datadog_sink.py", "datadog_reader.py", "taskstore.py", "weatherServer.py",
                     "databaseServer.py", "webSearchServer.py", "wikipediaServer.py", "summarizeServer.py"):
        assert not (ROOT / obsolete).exists(), obsolete
    ignore = (ROOT / ".vercelignore").read_text().split()
    assert {".env", ".venv", "tests"} <= set(ignore)
