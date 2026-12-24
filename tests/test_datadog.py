import asyncio
import json

import httpx
import pytest

from datadog_logs import DatadogLogs, DatadogReader, ReaderError

API, APP = "0123456789abcdef0123456789abcdef", "fedcba9876543210fedcba9876543210"


def env(monkeypatch, **kw):
    for k, v in {"DD_API_KEY": API, "DD_APP_KEY": APP, **kw}.items():
        monkeypatch.setenv(k, v)


# ---- shipping ---------------------------------------------------------------
def ship(monkeypatch, handler, **kw):
    env(monkeypatch, **kw)
    sink = DatadogLogs("svc", transport=httpx.MockTransport(handler))
    sink.emit({"event": "run.finished", "run_id": "r1"})
    asyncio.run(sink.flush())
    return sink


def test_disabled_without_key():
    sink = DatadogLogs("svc")
    sink.emit({"event": "x"})
    assert not sink.enabled and sink._buffer == []


def test_flush_posts_to_site_intake_with_key_in_header_only(monkeypatch):
    seen = []
    sink = ship(monkeypatch, lambda r: seen.append(r) or httpx.Response(202), DD_SITE="datadoghq.eu")
    req = seen[0]
    assert str(req.url) == "https://http-intake.logs.datadoghq.eu/api/v2/logs"
    assert req.headers["DD-API-KEY"] == API
    body = json.loads(req.content)
    assert body[0]["run_id"] == "r1" and body[0]["service"] == "svc" and "agent_id:svc" in body[0]["ddtags"]
    assert API not in req.content.decode() and sink.sent == 1


def test_retries_once_on_server_error(monkeypatch):
    calls = []
    sink = ship(monkeypatch, lambda r: calls.append(1) or httpx.Response(503 if len(calls) == 1 else 202))
    assert len(calls) == 2 and sink.sent == 1 and sink.dropped == 0


def test_rejected_key_drops_without_retry(monkeypatch):
    calls = []
    sink = ship(monkeypatch, lambda r: calls.append(1) or httpx.Response(403))
    assert len(calls) == 1 and sink.dropped == 1


def test_invalid_site_is_refused(monkeypatch):
    env(monkeypatch, DD_SITE="evil.com/x?y=")
    assert not DatadogLogs("svc").enabled and not DatadogReader("svc").enabled


# ---- reading ----------------------------------------------------------------
def reader(monkeypatch, events, calls=None, status=200, **kw):
    env(monkeypatch, **kw)

    def handler(req):
        if calls is not None:
            calls.append((str(req.url), dict(req.headers), json.loads(req.content)))
        return httpx.Response(status, json={"data": [{"attributes": {"attributes": e}} for e in events]})
    return DatadogReader("svc", transport=httpx.MockTransport(handler))


def test_reader_needs_app_key(monkeypatch):
    monkeypatch.setenv("DD_API_KEY", API)
    assert not DatadogReader("svc").enabled


def test_list_runs_query_and_auth_headers(monkeypatch):
    calls = []
    rd = reader(monkeypatch, [{"event": "run.finished", "run": {"run_id": "r1"}}], calls, DD_SITE="datadoghq.eu")
    assert asyncio.run(rd.list_runs(status="error", task_id='t"1', limit=5)) == [{"run_id": "r1"}]
    url, headers, body = calls[0]
    assert url == "https://api.datadoghq.eu/api/v2/logs/events/search"
    assert headers["dd-api-key"] == API and headers["dd-application-key"] == APP
    q = body["filter"]["query"]
    assert 'service:"svc"' in q and "@event:run.finished" in q and '@run_status:"error"' in q
    assert '@task_id:"t\\"1"' in q  # quoted: no query injection
    assert body["sort"] == "-timestamp" and body["page"]["limit"] == 5


def test_get_run_finished_then_incomplete_then_missing(monkeypatch):
    done = reader(monkeypatch, [{"event": "run.started", "run": {"status": "running"}},
                                {"event": "run.finished", "run": {"status": "success"}}])
    assert asyncio.run(done.get_run("r"))["status"] == "success"
    killed = reader(monkeypatch, [{"event": "run.started", "run": {"run_id": "r", "status": "running"}}])
    assert asyncio.run(killed.get_run("r"))["status"] == "incomplete"
    assert asyncio.run(reader(monkeypatch, []).get_run("r")) is None


def test_search_error_never_leaks_keys(monkeypatch):
    rd = reader(monkeypatch, [], status=403)
    with pytest.raises(ReaderError) as e:
        asyncio.run(rd.list_runs())
    assert "403" in str(e.value) and API not in str(e.value) and APP not in str(e.value)
