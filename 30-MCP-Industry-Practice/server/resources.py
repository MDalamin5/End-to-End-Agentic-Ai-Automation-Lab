from __future__ import annotations

import json
import logging

from fastmcp import FastMCP

from server.config import ServerSettings

logger = logging.getLogger(__name__)

_TOPIC_DOCS: dict[str, str] = {
    "tools": (
        "# MCP Tools\n\n"
        "Tools are **model-controlled** functions the LLM can call to perform actions "
        "or computations (similar to POST endpoints)."
    ),
    "resources": (
        "# MCP Resources\n\n"
        "Resources are **application-controlled** read-only data identified by URIs "
        "(similar to GET endpoints). They can be static or parameterized URI templates."
    ),
    "prompts": (
        "# MCP Prompts\n\n"
        "Prompts are **user-controlled** reusable message templates that standardize "
        "common workflows and instructions for the LLM."
    ),
}


def register_resources(mcp: FastMCP, settings: ServerSettings) -> None:
    """Register MCP Resources (read-only static and dynamic URI data)."""

    # 1. Static resource
    @mcp.resource("config://server", mime_type="application/json")
    def server_config() -> str:
        """Expose non-sensitive runtime configuration for this MCP server."""
        logger.info("Resource 'config://server' read")
        return json.dumps(
            {
                "name": settings.name,
                "version": settings.version,
                "environment": settings.environment,
                "transport": "streamable-http",
                "endpoint": settings.path,
            },
            indent=2,
        )

    # 2. Dynamic resource template (URI parameter)
    @mcp.resource("docs://topics/{topic}", mime_type="text/markdown")
    def topic_doc(topic: str) -> str:
        """Return a short reference guide for an MCP primitive ('tools', 'resources', or 'prompts')."""
        logger.info("Resource 'docs://topics/%s' read", topic)
        key = topic.strip().lower()
        if key not in _TOPIC_DOCS:
            available = ", ".join(sorted(_TOPIC_DOCS))
            return f"# Unknown topic: `{topic}`\n\nAvailable topics: {available}."
        return _TOPIC_DOCS[key]
