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

    workspace_dir: Path = BACKEND_ROOT / "workspace"
    skills_dir: Path = BACKEND_ROOT / "skills"
    agents_md_path: Path = BACKEND_ROOT / "AGENTS.md"


settings = Settings()
