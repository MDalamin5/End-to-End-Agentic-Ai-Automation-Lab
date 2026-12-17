from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime settings for Companion CRM backend."""

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Companion CRM Backend"
    database_url: str = f"sqlite:///{(BACKEND_ROOT / 'data' / 'companion_crm.db').as_posix()}"

    default_model: str = "openai:gpt-4.1-mini"
    reasoning_model: str = "openai:gpt-4.1"

    workspace_dir: Path = BACKEND_ROOT / "workspace"
    skills_dir: Path = BACKEND_ROOT / "skills"
    agents_md_path: Path = BACKEND_ROOT / "AGENTS.md"


settings = Settings()
