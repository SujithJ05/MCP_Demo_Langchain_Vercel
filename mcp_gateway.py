"""MCP endpoint (streamable HTTP, stateless) so external applications can
discover tools (`tools/list`) and execute them (`tools/call`).

Stateless + JSON responses: every request gets its own transport and server run,
which is what serverless needs (no session kept between invocations). It does not
depend on ASGI lifespan, so it behaves the same on Vercel and locally.
"""
from __future__ import annotations

from typing import Callable

import anyio
from mcp.server.streamable_http import StreamableHTTPServerTransport
from starlette.requests import Request
from starlette.responses import Response
from starlette.types import Receive, Scope, Send

from agent_service import tool_server


class McpEndpoint:
    """ASGI app. `authorize(request)` returns an error Response, or None to allow."""

    def __init__(self, authorize: Callable[[Request], Response | None]):
        self._authorize = authorize

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        denied = self._authorize(Request(scope, receive))
        if denied is not None:
            await denied(scope, receive, send)
            return
        server = tool_server()[0]._mcp_server
        # Host-header (DNS-rebinding) checks are off: the endpoint is API-key protected
        # and its host is the deployment's public domain.
        transport = StreamableHTTPServerTransport(
            mcp_session_id=None, is_json_response_enabled=True, security_settings=None)

        async def run_server(*, task_status=anyio.TASK_STATUS_IGNORED):
            async with transport.connect() as (read, write):
                task_status.started()
                await server.run(read, write, server.create_initialization_options(), stateless=True)

        async with anyio.create_task_group() as tg:
            await tg.start(run_server)
            try:
                await transport.handle_request(scope, receive, send)
            finally:
                with anyio.CancelScope(shield=True):
                    await transport.terminate()
