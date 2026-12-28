from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _load_dotenv_file(dotenv_path: Path = Path(".env")) -> None:
    """Minimal .env loader (does not overwrite existing environment variables)."""
    if not dotenv_path.is_file():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def _parse_access_tokens() -> tuple[str, ...]:
    """Collect access tokens from MCP_ACCESS_TOKEN and comma-separated MCP_ACCESS_TOKENS."""
    tokens: list[str] = []
    single = os.getenv("MCP_ACCESS_TOKEN", "").strip()
    if single:
        tokens.append(single)

    multi = os.getenv("MCP_ACCESS_TOKENS", "").strip()
    if multi:
        for item in multi.split(","):
            token = item.strip()
            if token and token not in tokens:
                tokens.append(token)

    return tuple(tokens)


@dataclass(frozen=True)
class ServerSettings:
    """Configuration for the remote MCP server loaded from environment variables."""

    name: str = "Production MCP Server"
    version: str = "0.1.0"
    environment: str = "development"
    host: str = "0.0.0.0"
    port: int = 8000
    path: str = "/mcp"
    log_level: str = "INFO"
    access_tokens: tuple[str, ...] = ()

    @classmethod
    def from_env(cls) -> ServerSettings:
        _load_dotenv_file()
        return cls(
            name=os.getenv("MCP_SERVER_NAME", cls.name),
            version=os.getenv("MCP_SERVER_VERSION", cls.version),
            environment=os.getenv("MCP_ENV", cls.environment).lower(),
            host=os.getenv("MCP_HOST", cls.host),
            port=int(os.getenv("MCP_PORT", str(cls.port))),
            path=os.getenv("MCP_PATH", cls.path),
            log_level=os.getenv("LOG_LEVEL", cls.log_level).upper(),
            access_tokens=_parse_access_tokens(),
        )
