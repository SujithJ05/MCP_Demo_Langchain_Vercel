# MCP LangChain Agent on Vercel

A LangChain agent (Groq) whose tools are MCP servers, hosted as one FastAPI app on Vercel:

| Tool group | Tools | Source |
|---|---|---|
| `math` | `add`, `subtract`, `multiply`, `divide` | `mathServer.py` |

An external application can:

| Goal | Endpoint | Auth |
|---|---|---|
| Discover the agent (A2A) | `GET /.well-known/agent-card.json` | public |
| Invoke the agent (A2A) | `POST /a2a`, method `SendMessage` | `X-API-Key: $AGENT_API_KEY` |
| Discover and run tools (MCP) | `POST /mcp` (streamable HTTP): `tools/list`, `tools/call` | `X-API-Key: $AGENT_API_KEY` |
| Retrieve run logs (from Datadog) | `GET /logs`, `GET /logs/{run_id}` | `X-API-Key: $LOGS_API_KEY` |

`GET /health` (public) reports which settings are configured, as booleans. A missing key variable disables its endpoints (503); nothing is open by default.

## How it fits Vercel's serverless model
- **No subprocesses or ports.** The MCP servers are imported in-process and merged into one MCP server. The agent uses it over MCP's in-memory transport; `/mcp` exposes the same server over HTTP (stateless, one transport per request).
- **No background work.** `SendMessage` runs the agent to completion and returns a finished task (`COMPLETED` or `FAILED`). Run logs are sent to Datadog before the response returns, because the instance is frozen afterwards.
- **No local log storage.** Datadog is the only store; the filesystem is never written.

## Logs
Per run: `agent_id`, `run_id`, `task_id`, `started_at`/`finished_at`/`duration_ms`, `status` (`success|error|timeout|canceled`), `tool_calls` (name, redacted input, status, timings, error) and `error`. Two Datadog events are sent per run, `run.started` and `run.finished`; the latter carries the whole record and is what `/logs` returns. Secrets and personal data (keys, tokens, passwords, emails, phone/card numbers) are redacted first; prompts, model replies and tool results are never logged (tool results by size only).

`GET /logs?status=&task_id=&since=&limit=` returns newest first. Logs become searchable in Datadog some seconds after a run. A run killed by the platform before finishing appears as `incomplete` in `/logs/{run_id}`.

## Environment variables
| Variable | Required | Purpose |
|---|---|---|
| `GROQ_API_KEY` | yes | model access |
| `GROQ_MODEL` | no | default `openai/gpt-oss-20b` |
| `AGENT_API_KEY` | yes | protects `/a2a`, `/mcp` |
| `LOGS_API_KEY` | yes | protects `/logs*` |
| `DD_API_KEY` | yes | ship run logs |
| `DD_SITE` | yes | Datadog site, e.g. `datadoghq.com`, `datadoghq.eu`, `us5.datadoghq.com` |
| `DD_APP_KEY` | yes, for `/logs` | Datadog application key, scope `logs_read_data` (the search API rejects an API key alone) |
| `AGENT_TIMEOUT_SECONDS` | no | per-run limit, default 90 (keep it below the function's max duration) |
| `PUBLIC_BASE_URL` | no | URL in the Agent Card; default is the Vercel deployment URL |

The tools need no API keys. Enable *Automatically expose System Environment Variables* in the Vercel project so `VERCEL_URL` / `VERCEL_PROJECT_PRODUCTION_URL` are available to build the Agent Card URL.

## Local testing
```bash
uv sync
# put the variables below in .env (loaded automatically for local runs)
uv run pytest                   # no network or real keys needed
uv run uvicorn app:app --reload # http://127.0.0.1:8000
```
```bash
curl localhost:8000/.well-known/agent-card.json
curl -X POST localhost:8000/a2a -H "X-API-Key: $AGENT_API_KEY" -H 'A2A-Version: 1.0' -H 'Content-Type: application/json' -d '{
  "jsonrpc":"2.0","id":1,"method":"SendMessage",
  "params":{"message":{"messageId":"m1","role":"ROLE_USER","parts":[{"text":"What is 12 multiplied by 7?"}]}}}'
curl -X POST localhost:8000/mcp -H "X-API-Key: $AGENT_API_KEY" -H 'Accept: application/json, text/event-stream' \
  -H 'Content-Type: application/json' -d '{"jsonrpc":"2.0","id":1,"method":"tools/list"}'
curl -H "X-API-Key: $LOGS_API_KEY" localhost:8000/logs
```

## Deploy to Vercel
1. In Datadog create an API key and an application key (scope `logs_read_data`); note your site.
2. Import the repo in Vercel (or run `vercel`). FastAPI is detected; the entrypoint is `app:app` (`pyproject.toml`), dependencies come from `pyproject.toml`/`uv.lock`, Python from `.python-version`.
3. Set the environment variables above for Production (mark keys *Sensitive*).
4. Under *Deployment Protection*, make sure the production domain is public (Standard Protection excludes production domains); otherwise external callers get a Vercel login page, including for the Agent Card. For a protected preview, send `x-vercel-protection-bypass: <secret>`.
5. Keep Fluid compute on (default), so a run can last up to 300 s.
6. Deploy, then check `GET /health`, the Agent Card URL, one `SendMessage`, and `GET /logs`.

## Airbnb
The Airbnb MCP server (`@openbnb/mcp-server-airbnb`) is a Node/TypeScript package that only speaks stdio, so it cannot run inside a Vercel Python function and is **not included**. To add it later, host it elsewhere behind a streamable-HTTP bridge and have the gateway proxy to that URL, or reimplement its two tools (`airbnb_search`, `airbnb_listing_details`) in Python. `SERVER_MODULES` in `agent_service.py` is where a new tool group is registered.

## Limitations
- `GetTask` / `CancelTask` only know tasks served by the same instance (memory is not shared between serverless instances); `ListTasks`, streaming and push notifications are not supported. The durable record of a run is its Datadog log.
- Each run adds one Datadog call to its response time.
- Datadog's search API is rate limited (about 300 requests/hour per organization).
