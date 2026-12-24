"""Structured execution log for one agent run, shipped to Datadog.

A run record:

    {"run_id", "agent_id", "task_id", "context_id", "status", "input", "output",
     "started_at", "finished_at", "duration_ms",
     "tool_calls": [{"call_id", "tool_name", "input", "output", "status",
                     "started_at", "finished_at", "duration_ms", "error"}],
     "error": {"type", "message"} | null}

status: running | success | error | timeout | canceled

Two Datadog events are emitted per run: `run.started` and `run.finished`; the
latter carries the complete record, which is what GET /logs reads back.
Everything is redacted first (see redaction.py). Prompts and model replies are
never logged; tool results are logged by size only (they can contain page content or personal data).
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from langchain_core.callbacks import AsyncCallbackHandler

from datadog_logs import DatadogLogs
from redaction import sanitize, scrub_obj

MAX_CHARS = 2000


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _ms(start: str, end: str) -> int:
    return int((datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds() * 1000)


def _clip(value: Any) -> str:
    text = sanitize(value if isinstance(value, str) else str(value))
    return text if len(text) <= MAX_CHARS else text[:MAX_CHARS] + "... [truncated]"


def _error(exc: BaseException) -> dict[str, str]:
    while isinstance(exc, BaseExceptionGroup) and exc.exceptions:  # MCP session task groups
        exc = exc.exceptions[0]
    return {"type": type(exc).__name__, "message": _clip(str(exc))}


class RunLog:
    def __init__(self, sink: DatadogLogs):
        self._sink = sink

    def start(self, agent_id: str, user_input: str, task_id: str | None = None,
              context_id: str | None = None) -> dict:
        record = {
            "run_id": str(uuid.uuid4()), "agent_id": agent_id, "task_id": task_id,
            "context_id": context_id, "status": "running", "input": _clip(user_input),
            "output": None, "started_at": now(), "finished_at": None, "duration_ms": None,
            "tool_calls": [], "error": None,
        }
        self._emit(record, "run.started", "info")
        return record

    def finish(self, record: dict, status: str, output: str | None = None,
               error: BaseException | None = None) -> None:
        record["status"] = status
        record["output"] = _clip(output) if output is not None else None
        record["finished_at"] = now()
        record["duration_ms"] = _ms(record["started_at"], record["finished_at"])
        if error is not None:
            record["error"] = _error(error)
        self._emit(record, "run.finished", "info" if status in ("success", "canceled") else "error")

    def _emit(self, record: dict, event: str, level: str) -> None:
        self._sink.emit(scrub_obj({
            "timestamp": now(), "status": level, "event": event,
            "message": f"agent run {record['status']}" if event == "run.finished" else "agent run started",
            "run_id": record["run_id"], "agent_id": record["agent_id"],
            "task_id": record["task_id"], "context_id": record["context_id"],
            "run_status": record["status"], "started_at": record["started_at"],
            "duration_ms": record["duration_ms"], "error": record["error"],
            "tools_used": sorted({c["tool_name"] for c in record["tool_calls"]}),
            "run": json.loads(json.dumps(record, default=str)),
        }))


class ToolCallRecorder(AsyncCallbackHandler):
    """LangChain callback that records each MCP tool call into the run record."""

    def __init__(self, record: dict):
        self._record = record
        self._calls: dict[UUID, dict] = {}

    async def on_tool_start(self, serialized: dict[str, Any], input_str: str, *,
                            run_id: UUID, **kwargs: Any) -> None:
        call = {"call_id": str(run_id),
                "tool_name": kwargs.get("name") or (serialized or {}).get("name") or "unknown",
                "input": _clip(input_str), "output": None, "status": "running",
                "started_at": now(), "finished_at": None, "duration_ms": None, "error": None}
        self._calls[run_id] = call
        self._record["tool_calls"].append(call)

    def _finish(self, run_id: UUID, status: str, output: str | None = None,
                error: BaseException | None = None) -> None:
        call = self._calls.get(run_id)
        if call:
            call.update(status=status, output=output, finished_at=now(),
                        error=_error(error) if error else None)
            call["duration_ms"] = _ms(call["started_at"], call["finished_at"])

    async def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        text = str(getattr(output, "content", output))
        self._finish(run_id, "success", output=f"[output omitted: {len(text)} chars]")

    async def on_tool_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._finish(run_id, "error", error=error)
