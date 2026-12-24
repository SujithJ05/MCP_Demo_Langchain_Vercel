"""The LangChain agent and its MCP tools.

The tool servers (currently mathServer) are imported
in-process and merged into one MCP server, `tool_server()`. That single server is
used two ways:
  * by the agent, over MCP's in-memory transport (no subprocesses, no ports);
  * by external applications, over HTTP at /mcp (see mcp_gateway.py).

Serverless-friendly: nothing is held between requests except this module-level
cache of the tool list.
"""
from __future__ import annotations

import importlib
import logging
import os

from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langchain_mcp_adapters.tools import load_mcp_tools
from mcp.server.fastmcp import FastMCP
from mcp.shared.memory import create_connected_server_and_client_session

logger = logging.getLogger("agent")

AGENT_ID = os.getenv("AGENT_ID", "mcp-langchain-agent")
AGENT_NAME = os.getenv("AGENT_NAME", "MCP LangChain Agent")
AGENT_DESCRIPTION = os.getenv(
    "AGENT_DESCRIPTION",
    "LangChain agent that answers questions using MCP math tools.",
)
AGENT_VERSION = os.getenv("AGENT_VERSION", "1.0.0")

SYSTEM_PROMPT = "You must use the mcp tools to answer the user's question."
MODEL_NAME = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

# tool group -> module exposing a FastMCP instance named `mcp`.
# Airbnb is deliberately absent: its MCP server is a Node/stdio package that cannot run
# inside a Vercel Python function (see README).
SERVER_MODULES = {"math": "mathServer"}

_cache: tuple[FastMCP, dict[str, list[dict]]] | None = None


def tool_server() -> tuple[FastMCP, dict[str, list[dict]]]:
    """Merged MCP server and {group: [{name, description}]}. A group that fails to
    load (e.g. a failed import) is logged and skipped; the rest work."""
    global _cache
    if _cache is None:
        merged = FastMCP("agent-tools")
        groups: dict[str, list[dict]] = {}
        for group, module in SERVER_MODULES.items():
            try:
                tools = importlib.import_module(module).mcp._tool_manager.list_tools()
                for t in tools:
                    merged.add_tool(t.fn, name=t.name, description=t.description)
                groups[group] = [{"name": t.name, "description": t.description} for t in tools]
            except Exception:  # noqa: BLE001
                logger.exception("Tool group %r failed to load", group)
        _cache = (merged, groups)
    return _cache


async def run_agent(user_input: str, callbacks: list) -> str:
    """Run the agent once. Tools are reached through a fresh in-memory MCP session."""
    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY is not set")
    server, _ = tool_server()
    async with create_connected_server_and_client_session(server._mcp_server) as session:
        tools = await load_mcp_tools(session)
        agent = create_agent(ChatGroq(model=MODEL_NAME), tools, system_prompt=SYSTEM_PROMPT)
        response = await agent.ainvoke(
            {"messages": [{"role": "user", "content": user_input}]},
            config={"callbacks": callbacks},
        )
    content = response["messages"][-1].content
    return content if isinstance(content, str) else str(content)
