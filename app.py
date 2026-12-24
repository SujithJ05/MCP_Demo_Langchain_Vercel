"""FastAPI application: the single Vercel entrypoint (`app`).

  GET  /.well-known/agent-card.json   A2A discovery (public)
  POST /a2a                           A2A: invoke the agent (SendMessage)
  POST /mcp                           MCP: discover (tools/list) and run (tools/call) tools
  GET  /logs, /logs/{run_id}          run logs, read from Datadog
  GET  /health                        configuration check (public, booleans only)

/a2a and /mcp need X-API-Key == AGENT_API_KEY; /logs needs X-API-Key == LOGS_API_KEY.
A missing key variable disables the endpoint (503): nothing is open by default.
"""
from __future__ import annotations

import asyncio
import logging
import os
import secrets
from typing import Literal

from dotenv import load_dotenv

load_dotenv()  # local development only; on Vercel the variables come from project settings

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402
from starlette.responses import Response  # noqa: E402

import agent_service as agent  # noqa: E402
from a2a import E_PARSE, A2AService, RpcError, agent_card  # noqa: E402
from datadog_logs import DatadogLogs, DatadogReader, ReaderError  # noqa: E402
from mcp_gateway import McpEndpoint  # noqa: E402
from redaction import install_log_redaction  # noqa: E402
from run_logging import RunLog, ToolCallRecorder  # noqa: E402

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
install_log_redaction()
logger = logging.getLogger("agent.app")

AGENT_TIMEOUT = float(os.getenv("AGENT_TIMEOUT_SECONDS", "90"))

datadog = DatadogLogs(service=agent.AGENT_ID)
reader = DatadogReader(service=agent.AGENT_ID)
run_log = RunLog(datadog)

app = FastAPI(title=agent.AGENT_NAME, description=agent.AGENT_DESCRIPTION, version=agent.AGENT_VERSION)


# ---------------------------------------------------------------- auth ------
def check_key(env_var: str, provided: str | None) -> tuple[int, str] | None:
    """None if allowed, else (status, detail). Fails closed when the key is not configured."""
    expected = os.getenv(env_var)
    if not expected:
        return 503, f"{env_var} is not configured"
    if not provided or not secrets.compare_digest(provided, expected):
        return 401, "Missing or invalid X-API-Key"
    return None


def require_key(env_var: str):
    def dependency(x_api_key: str | None = Header(default=None)) -> None:
        denied = check_key(env_var, x_api_key)
        if denied:
            raise HTTPException(status_code=denied[0], detail=denied[1])
    return dependency


def _authorize_mcp(request: Request) -> Response | None:
    denied = check_key("AGENT_API_KEY", request.headers.get("x-api-key"))
    return JSONResponse({"detail": denied[1]}, status_code=denied[0]) if denied else None


app.add_route("/mcp", McpEndpoint(_authorize_mcp), methods=["POST"])


# ----------------------------------------------------------- execution ------
async def execute(text: str, task_id: str | None = None,
                  context_id: str | None = None) -> tuple[dict, str | None]:
    """Run the agent once and log it. Returns (run_record, raw_output)."""
    record = run_log.start(agent.AGENT_ID, text, task_id=task_id, context_id=context_id)
    try:
        output = await asyncio.wait_for(
            agent.run_agent(text, [ToolCallRecorder(record)]), timeout=AGENT_TIMEOUT)
        run_log.finish(record, "success", output=output)
        return record, output
    except asyncio.TimeoutError:
        run_log.finish(record, "timeout", error=TimeoutError(f"Run exceeded {AGENT_TIMEOUT:.0f}s"))
    except asyncio.CancelledError:
        run_log.finish(record, "canceled")
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception("Run %s failed", record["run_id"])
        run_log.finish(record, "error", error=exc)
    finally:
        # The instance is frozen once the response is sent: ship this run's logs now.
        await datadog.flush()
    return record, None


a2a = A2AService(execute)


def public_base(request: Request) -> str:
    """URL advertised in the Agent Card. Vercel system variables need
    'Automatically expose System Environment Variables' enabled in project settings."""
    if os.getenv("PUBLIC_BASE_URL"):
        return os.environ["PUBLIC_BASE_URL"].rstrip("/")
    if os.getenv("VERCEL_ENV") == "production" and os.getenv("VERCEL_PROJECT_PRODUCTION_URL"):
        return "https://" + os.environ["VERCEL_PROJECT_PRODUCTION_URL"]
    if os.getenv("VERCEL_URL"):
        return "https://" + os.environ["VERCEL_URL"]
    return str(request.base_url).rstrip("/")


# ------------------------------------------------------------ endpoints -----
@app.get("/health")
async def health():
    return {"status": "ok",
            "groq_configured": bool(os.getenv("GROQ_API_KEY")),
            "agent_api_key_configured": bool(os.getenv("AGENT_API_KEY")),
            "logs_api_key_configured": bool(os.getenv("LOGS_API_KEY")),
            "datadog_ingest": datadog.enabled,
            "datadog_search": reader.enabled,
            "tools": [t["name"] for tools in agent.tool_server()[1].values() for t in tools]}


@app.get("/.well-known/agent-card.json")
async def get_agent_card(request: Request):
    """A2A Agent Card (public)."""
    return agent_card(public_base(request))


@app.post("/a2a", dependencies=[Depends(require_key("AGENT_API_KEY"))])
async def a2a_endpoint(request: Request):
    """A2A JSON-RPC endpoint."""
    try:
        payload = await request.json()
    except ValueError:
        return JSONResponse({"jsonrpc": "2.0", "id": None,
                             "error": RpcError(E_PARSE, "Parse error").to_dict()})
    return JSONResponse(await a2a.handle(payload, request.headers.get("A2A-Version")))


def _require_search() -> None:
    if not reader.enabled:
        raise HTTPException(503, "Log retrieval is not configured (DD_API_KEY, DD_APP_KEY, DD_SITE)")


@app.get("/logs", dependencies=[Depends(require_key("LOGS_API_KEY"))])
async def list_logs(
    status: Literal["success", "error", "timeout", "canceled"] | None = None,
    task_id: str | None = None,
    since: str | None = Query(None, description="Datadog time: ISO-8601, epoch ms, or e.g. now-1d"),
    limit: int = Query(50, ge=1, le=500),
):
    """Run records from Datadog, newest first."""
    _require_search()
    try:
        runs = await reader.list_runs(status=status, task_id=task_id, since=since, limit=limit)
    except ReaderError as exc:
        raise HTTPException(502, str(exc)) from None
    return {"runs": runs}


@app.get("/logs/{run_id}", dependencies=[Depends(require_key("LOGS_API_KEY"))])
async def get_log(run_id: str):
    """One run record from Datadog (logs can take up to a minute to become searchable)."""
    _require_search()
    try:
        record = await reader.get_run(run_id)
    except ReaderError as exc:
        raise HTTPException(502, str(exc)) from None
    if record is None:
        raise HTTPException(404, "Run not found")
    return record
