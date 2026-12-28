from __future__ import annotations

import logging

from fastmcp.server.auth.providers.jwt import StaticTokenVerifier

from server.config import ServerSettings

logger = logging.getLogger(__name__)


def create_auth_verifier(settings: ServerSettings) -> StaticTokenVerifier | None:
    """Build a Bearer token verifier from configured access tokens.

    - Reads tokens from `MCP_ACCESS_TOKEN` / `MCP_ACCESS_TOKENS`.
    - In production (`MCP_ENV=production`), fails closed if no token is configured.
    - In development, runs without auth only if no token is configured (with a warning).
    """
    if not settings.access_tokens:
        if settings.environment == "production":
            raise RuntimeError(
                "MCP_ACCESS_TOKEN (or MCP_ACCESS_TOKENS) must be set when MCP_ENV=production."
            )
        logger.warning(
            "No MCP_ACCESS_TOKEN configured; running WITHOUT authentication (development only)."
        )
        return None

    token_map = {
        token: {
            "client_id": f"client-{idx}",
            "scopes": ["mcp:read", "mcp:write"],
        }
        for idx, token in enumerate(settings.access_tokens, start=1)
    }

    logger.info(
        "Bearer token authentication enabled (%d token(s) configured).",
        len(token_map),
    )
    return StaticTokenVerifier(
        tokens=token_map,
        required_scopes=["mcp:read"],
    )
