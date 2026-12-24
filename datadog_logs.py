"""Datadog: ship run logs (Logs HTTP API) and read them back (Logs Search API).

Environment (nothing is hardcoded):
  DD_API_KEY   ingestion key. Unset -> run logs are not shipped.
  DD_SITE      Datadog site, default "datadoghq.com" (e.g. datadoghq.eu, us5.datadoghq.com)
  DD_APP_KEY   application key with the `logs_read_data` scope; needed only for GET /logs

Serverless instances are frozen once the response is sent, so there is no
background worker: events are buffered and `await flush()` is called before the
response returns.
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
import socket
from typing import Any

import httpx

logger = logging.getLogger("agent.datadog")

_SITE_RE = re.compile(r"^[a-z0-9]([a-z0-9.-]*[a-z0-9])?$")


def _site() -> str | None:
    site = (os.getenv("DD_SITE") or "datadoghq.com").strip().lower()
    return site if _SITE_RE.match(site) else None


def _quote(value: str) -> str:
    """Quote a value for the Datadog query language (prevents query injection)."""
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


class DatadogLogs:
    """Buffered shipper to https://http-intake.logs.<site>/api/v2/logs"""

    def __init__(self, service: str, transport: httpx.AsyncBaseTransport | None = None):
        site = _site()
        self.api_key = os.getenv("DD_API_KEY", "").strip()
        self.enabled = bool(self.api_key and site)
        self.url = f"https://http-intake.logs.{site}/api/v2/logs"
        self.service = service
        self.tags = f"agent_id:{service},env:{os.getenv('VERCEL_ENV', 'local')}"
        self.hostname = os.getenv("VERCEL_URL") or socket.gethostname()
        self._transport = transport
        self._buffer: list[dict] = []
        self.sent = 0
        self.dropped = 0

    def emit(self, entry: dict[str, Any]) -> None:
        if self.enabled:
            self._buffer.append({**entry, "ddsource": "python", "service": self.service,
                                 "ddtags": self.tags, "hostname": self.hostname})

    async def flush(self) -> None:
        """Send everything buffered. Failures are logged and counted, never raised."""
        if not self._buffer:
            return
        batch, self._buffer = self._buffer, []
        headers = {"DD-API-KEY": self.api_key, "Content-Type": "application/json"}
        # A new client per flush: the event loop may differ between serverless invocations.
        async with httpx.AsyncClient(timeout=5, transport=self._transport) as client:
            for chunk in (batch[i:i + 1000] for i in range(0, len(batch), 1000)):
                for attempt in range(2):
                    try:
                        resp = await client.post(self.url, json=chunk, headers=headers)
                        code = resp.status_code
                    except httpx.HTTPError as exc:
                        code = type(exc).__name__  # type only: never log request details
                    if code in (200, 202):
                        self.sent += len(chunk)
                        break
                    if attempt == 0 and (code in (429, 500, 502, 503, 504) or isinstance(code, str)):
                        await asyncio.sleep(0.5)
                        continue
                    logger.warning("Datadog log delivery failed (%s); dropped %d entries", code, len(chunk))
                    self.dropped += len(chunk)
                    break


class ReaderError(Exception):
    """A Datadog search failed. The message never contains credentials."""


class DatadogReader:
    """Reads run records back via POST https://api.<site>/api/v2/logs/events/search"""

    def __init__(self, service: str, transport: httpx.AsyncBaseTransport | None = None):
        site = _site()
        self.api_key = os.getenv("DD_API_KEY", "").strip()
        self.app_key = os.getenv("DD_APP_KEY", "").strip()
        self.enabled = bool(self.api_key and self.app_key and site)
        self.url = f"https://api.{site}/api/v2/logs/events/search"
        self.service = service
        self._transport = transport

    async def _search(self, query: str, *, limit: int, sort: str, since: str | None) -> list[dict]:
        body = {"filter": {"query": query, "from": since or "now-7d", "to": "now"},
                "sort": sort, "page": {"limit": max(1, min(limit, 1000))}}
        headers = {"DD-API-KEY": self.api_key, "DD-APPLICATION-KEY": self.app_key,
                   "Content-Type": "application/json"}
        try:
            async with httpx.AsyncClient(timeout=10, transport=self._transport) as client:
                resp = await client.post(self.url, json=body, headers=headers)
        except httpx.HTTPError as exc:
            raise ReaderError(f"Datadog query failed ({type(exc).__name__})") from None
        if resp.status_code != 200:
            raise ReaderError(f"Datadog query failed (HTTP {resp.status_code})")
        return [item.get("attributes", {}).get("attributes") or {} for item in resp.json().get("data", [])]

    async def list_runs(self, *, status: str | None = None, task_id: str | None = None,
                        since: str | None = None, limit: int = 50) -> list[dict]:
        query = f"service:{_quote(self.service)} @event:run.finished"
        if status:
            query += f" @run_status:{_quote(status)}"
        if task_id:
            query += f" @task_id:{_quote(task_id)}"
        events = await self._search(query, limit=limit, sort="-timestamp", since=since)
        return [e["run"] for e in events if isinstance(e.get("run"), dict)]

    async def get_run(self, run_id: str) -> dict | None:
        events = await self._search(f"service:{_quote(self.service)} @run_id:{_quote(run_id)}",
                                    limit=10, sort="timestamp", since=None)
        runs = {e.get("event"): e["run"] for e in events if isinstance(e.get("run"), dict)}
        if "run.finished" in runs:
            return runs["run.finished"]
        if "run.started" in runs:  # the function was killed (e.g. platform timeout) before finishing
            return {**runs["run.started"], "status": "incomplete"}
        return None
