from __future__ import annotations

import logging

from fastmcp import FastMCP
from starlette.requests import Request
from starlette.responses import JSONResponse

from server.auth import create_auth_verifier
from server.config import ServerSettings
from server.logging_config import configure_logging
from server.prompts import register_prompts
from server.resources import register_resources
from server.tools import register_tools

logger = logging.getLogger(__name__)


def create_server(settings: ServerSettings | None = None) -> FastMCP:
    """Build and configure the production remote FastMCP server."""
    cfg = settings or ServerSettings.from_env()
    configure_logging(cfg.log_level)
    auth = create_auth_verifier(cfg)

    mcp = FastMCP(
        name=cfg.name,
        instructions=(
            "Production remote MCP server skeleton exposing tools, resources, "
            "and prompts over Streamable HTTP."
        ),
        auth=auth,
    )

    # Health check endpoint for load balancers, Docker, and Kubernetes probes
    # (Custom routes bypass MCP auth by design so probes work without a token.)
    @mcp.custom_route("/health", methods=["GET"])
    async def health_check(request: Request) -> JSONResponse:
        return JSONResponse(
            {
                "status": "healthy",
                "service": cfg.name,
                "version": cfg.version,
                "environment": cfg.environment,
                "auth_enabled": auth is not None,
                "mcp_endpoint": cfg.path,
            }
        )

    # Register MCP primitives
    register_tools(mcp)
    register_resources(mcp, cfg)
    register_prompts(mcp)

    logger.info(
        "Initialized '%s' v%s (%s)",
        cfg.name,
        cfg.version,
        cfg.environment,
    )
    return mcp
