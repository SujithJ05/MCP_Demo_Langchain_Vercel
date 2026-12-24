"""A2A (Agent2Agent) v1.0 server, JSON-RPC binding.  https://a2a-protocol.org/latest/specification/

Agent Card:  GET /.well-known/agent-card.json
Endpoint:    POST /a2a   methods: SendMessage, GetTask, CancelTask

On serverless hosting a request runs to completion before responding, so
SendMessage is always blocking and every task it returns is already terminal
(COMPLETED or FAILED). Everything else in A2A is answered with the proper A2A error:
streaming, push notifications, ListTasks, extended card, non-text parts.
Tasks are remembered in this instance's memory only (bounded), so GetTask/CancelTask
find a task only if the same instance served it; the durable record of every run
is the Datadog log.
"""
from __future__ import annotations

import uuid
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable

import agent_service as agent

A2A_VERSION = "1.0"
ERROR_DOMAIN = "a2a-protocol.org"
COMPLETED, FAILED = "TASK_STATE_COMPLETED", "TASK_STATE_FAILED"
MAX_TASKS = 100

# (code, reason)
E_PARSE, E_INVALID_REQUEST = (-32700, None), (-32600, None)
E_METHOD_NOT_FOUND, E_INVALID_PARAMS, E_INTERNAL = (-32601, None), (-32602, None), (-32603, None)
E_TASK_NOT_FOUND = (-32001, "TASK_NOT_FOUND")
E_TASK_NOT_CANCELABLE = (-32002, "TASK_NOT_CANCELABLE")
E_PUSH_UNSUPPORTED = (-32003, "PUSH_NOTIFICATION_NOT_SUPPORTED")
E_UNSUPPORTED_OP = (-32004, "UNSUPPORTED_OPERATION")
E_CONTENT_TYPE = (-32005, "CONTENT_TYPE_NOT_SUPPORTED")
E_EXT_CARD = (-32007, "EXTENDED_AGENT_CARD_NOT_CONFIGURED")
E_VERSION = (-32009, "VERSION_NOT_SUPPORTED")

# (user_text, task_id, context_id) -> (run_record, raw_output)
ExecuteFn = Callable[[str, str, str], Awaitable[tuple[dict, str | None]]]


class RpcError(Exception):
    def __init__(self, kind: tuple[int, str | None], message: str, **metadata: str):
        super().__init__(message)
        self.code, self.reason, self.message, self.metadata = kind[0], kind[1], message, metadata

    def to_dict(self) -> dict:
        err: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.reason:
            err["data"] = [{"@type": "type.googleapis.com/google.rpc.ErrorInfo",
                            "reason": self.reason, "domain": ERROR_DOMAIN, "metadata": self.metadata}]
        return err


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _agent_message(text: str, task_id: str, context_id: str) -> dict:
    return {"messageId": str(uuid.uuid4()), "role": "ROLE_AGENT", "taskId": task_id,
            "contextId": context_id, "parts": [{"text": text}]}


def agent_card(base_url: str, secured: bool = True) -> dict:
    """The Agent Card. One skill per tool group; tools themselves are discoverable over MCP at /mcp."""
    base = base_url.rstrip("/")
    groups = agent.tool_server()[1]
    card: dict[str, Any] = {
        "name": agent.AGENT_NAME,
        "description": agent.AGENT_DESCRIPTION,
        "version": agent.AGENT_VERSION,
        "supportedInterfaces": [{"url": f"{base}/a2a", "protocolBinding": "JSONRPC",
                                 "protocolVersion": A2A_VERSION}],
        "capabilities": {"streaming": False, "pushNotifications": False, "extendedAgentCard": False},
        "defaultInputModes": ["text/plain"],
        "defaultOutputModes": ["text/plain"],
        "skills": [{
            "id": group, "name": group.replace("_", " ").title(), "tags": [group, "mcp"],
            "description": "MCP tools: " + "; ".join(f"{t['name']} ({t['description']})" for t in tools),
        } for group, tools in groups.items()],
    }
    if secured:
        card["securitySchemes"] = {"apiKey": {"apiKeySecurityScheme": {
            "description": "API key sent in the X-API-Key header", "location": "header",
            "name": "X-API-Key"}}}
        card["securityRequirements"] = [{"schemes": {"apiKey": {"list": []}}}]
    return card


class A2AService:
    def __init__(self, execute: ExecuteFn):
        self._execute = execute
        self._tasks: "OrderedDict[str, dict]" = OrderedDict()

    async def handle(self, payload: Any, version_header: str | None) -> dict:
        """Process one JSON-RPC request object; returns the response object."""
        req_id = payload.get("id") if isinstance(payload, dict) else None
        try:
            if (not isinstance(payload, dict) or payload.get("jsonrpc") != "2.0"
                    or not isinstance(payload.get("method"), str) or "id" not in payload
                    or isinstance(req_id, (dict, list, bool))):
                raise RpcError(E_INVALID_REQUEST, "Invalid JSON-RPC 2.0 request")
            if version_header is not None and version_header.strip() != A2A_VERSION:
                raise RpcError(E_VERSION, f"A2A version '{version_header}' is not supported",
                               supported=A2A_VERSION)
            params = payload.get("params") or {}
            if not isinstance(params, dict):
                raise RpcError(E_INVALID_PARAMS, "params must be an object")
            method = payload["method"]
            if method == "SendMessage":
                result = await self._send_message(params)
            elif method == "GetTask":
                result = self._render(self._get(params.get("id")))
            elif method == "CancelTask":
                task = self._get(params.get("id"))
                raise RpcError(E_TASK_NOT_CANCELABLE, f"Task is already {task['state']}", taskId=task["id"])
            elif method in ("SendStreamingMessage", "SubscribeToTask", "ListTasks"):
                raise RpcError(E_UNSUPPORTED_OP, f"{method} is not supported by this agent")
            elif "PushNotificationConfig" in method:
                raise RpcError(E_PUSH_UNSUPPORTED, "Push notifications are not supported")
            elif method == "GetExtendedAgentCard":
                raise RpcError(E_EXT_CARD, "No extended agent card is configured")
            else:
                raise RpcError(E_METHOD_NOT_FOUND, f"Method not found: {method}")
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except RpcError as exc:
            return {"jsonrpc": "2.0", "id": req_id, "error": exc.to_dict()}
        except Exception:  # noqa: BLE001
            import logging
            logging.getLogger("agent.a2a").exception("A2A internal error")
            return {"jsonrpc": "2.0", "id": req_id, "error": RpcError(E_INTERNAL, "Internal error").to_dict()}

    def _get(self, task_id: Any) -> dict:
        task = self._tasks.get(task_id) if isinstance(task_id, str) else None
        if task is None:
            raise RpcError(E_TASK_NOT_FOUND, "Task not found", taskId=str(task_id))
        return task

    @staticmethod
    def _render(task: dict) -> dict:
        status: dict[str, Any] = {"state": task["state"], "timestamp": task["timestamp"]}
        if task["message"]:
            status["message"] = task["message"]
        out = {"id": task["id"], "contextId": task["contextId"], "status": status,
               "history": task["history"], "metadata": task["metadata"]}
        if task["artifacts"]:
            out["artifacts"] = task["artifacts"]
        return out

    async def _send_message(self, params: dict) -> dict:
        msg = params.get("message")
        if not isinstance(msg, dict):
            raise RpcError(E_INVALID_PARAMS, "message is required")
        if not isinstance(msg.get("messageId"), str) or not msg["messageId"]:
            raise RpcError(E_INVALID_PARAMS, "message.messageId is required")
        if msg.get("role") != "ROLE_USER":
            raise RpcError(E_INVALID_PARAMS, "message.role must be ROLE_USER")
        parts = msg.get("parts")
        if not isinstance(parts, list) or not parts or not all(isinstance(p, dict) for p in parts):
            raise RpcError(E_INVALID_PARAMS, "message.parts must be a non-empty array")
        text = "\n".join(p["text"] for p in parts if isinstance(p.get("text"), str))
        if not text.strip():
            raise RpcError(E_CONTENT_TYPE, "Only non-empty text parts are supported")
        if msg.get("taskId"):
            existing = self._get(msg["taskId"])  # -32001 if unknown
            raise RpcError(E_UNSUPPORTED_OP, f"Task is already {existing['state']}; start a new task",
                           taskId=existing["id"])

        task_id = str(uuid.uuid4())
        context_id = msg["contextId"] if isinstance(msg.get("contextId"), str) else str(uuid.uuid4())
        record, output = await self._execute(text, task_id, context_id)
        task = {"id": task_id, "contextId": context_id, "timestamp": _now(), "artifacts": [],
                "history": [{**msg, "taskId": task_id, "contextId": context_id}],
                "metadata": {"agentId": agent.AGENT_ID, "runId": record.get("run_id")}}
        if record.get("status") == "success":
            reply = _agent_message(output or "", task_id, context_id)
            task["artifacts"] = [{"artifactId": str(uuid.uuid4()), "name": "response",
                                  "parts": [{"text": output or ""}]}]
            task["state"] = COMPLETED
        else:
            kind = "timed out" if record.get("status") == "timeout" else \
                f"failed ({(record.get('error') or {}).get('type', 'error')})"
            reply = _agent_message(f"The agent run {kind}.", task_id, context_id)
            task["state"] = FAILED
        task["message"] = reply
        task["history"].append(reply)
        self._tasks[task_id] = task
        while len(self._tasks) > MAX_TASKS:
            self._tasks.popitem(last=False)
        return {"task": self._render(task)}
