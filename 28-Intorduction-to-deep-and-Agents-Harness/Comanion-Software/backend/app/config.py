import os
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parent.parent


def _load_env_file(env_path: Path) -> None:
    """Export key=value entries from backend/.env into os.environ for LLM SDKs."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_env_file(BACKEND_ROOT / ".env")


class Settings(BaseSettings):
    """Runtime settings for Companion CRM backend."""

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Companion CRM Backend"
    database_url: str = f"sqlite:///{(BACKEND_ROOT / 'data' / 'companion_crm.db').as_posix()}"
    use_sqlite_checkpointer: bool = True
    checkpoint_db_path: Path = BACKEND_ROOT / "data" / "checkpoints.db"

    default_model: str = "openai:gpt-4.1-mini"
    reasoning_model: str = "openai:gpt-4.1"

    langsmith_tracing: bool = False
    langchain_tracing_v2: bool = False
    langsmith_api_key: str | None = None
    langchain_api_key: str | None = None
    langsmith_project: str = "companion-crm-harness"
    langchain_project: str | None = None
    langsmith_endpoint: str = "https://api.smith.langchain.com"

    workspace_dir: Path = BACKEND_ROOT / "workspace"
    skills_dir: Path = BACKEND_ROOT / "skills"
    agents_md_path: Path = BACKEND_ROOT / "AGENTS.md"

    @property
    def effective_langsmith_api_key(self) -> str | None:
        return self.langsmith_api_key or self.langchain_api_key

    @property
    def effective_langsmith_project(self) -> str:
        return self.langchain_project or self.langsmith_project

    @property
    def effective_langsmith_tracing(self) -> bool:
        api_key = self.effective_langsmith_api_key
        if not api_key:
            return False
        # Enable when explicitly requested OR when LANGCHAIN_API_KEY / LANGSMITH_API_KEY is configured
        return bool(self.langsmith_tracing or self.langchain_tracing_v2 or api_key)


def configure_langsmith_env(cfg: Settings) -> bool:
    """Sync LangSmith/LangChain tracing settings to process env vars for LangGraph."""
    api_key = cfg.effective_langsmith_api_key
    enabled = cfg.effective_langsmith_tracing
    if enabled and api_key:
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGSMITH_API_KEY"] = api_key
        os.environ["LANGCHAIN_API_KEY"] = api_key
        os.environ["LANGSMITH_PROJECT"] = cfg.effective_langsmith_project
        os.environ["LANGCHAIN_PROJECT"] = cfg.effective_langsmith_project
        os.environ["LANGSMITH_ENDPOINT"] = cfg.langsmith_endpoint
    else:
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
    return enabled


settings = Settings()
configure_langsmith_env(settings)
