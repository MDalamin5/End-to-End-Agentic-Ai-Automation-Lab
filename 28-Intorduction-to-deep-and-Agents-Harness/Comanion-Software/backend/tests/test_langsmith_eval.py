"""Unit tests for LangSmith tracing configuration, run metadata, and offline eval harness."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from app.api.runtime import AgentRuntime
from app.config import Settings, configure_langsmith_env
from app.main import app


def test_configure_langsmith_env_enables_and_disables(monkeypatch):
    for var in (
        "LANGSMITH_TRACING",
        "LANGCHAIN_TRACING_V2",
        "LANGSMITH_API_KEY",
        "LANGCHAIN_API_KEY",
        "LANGSMITH_PROJECT",
        "LANGCHAIN_PROJECT",
    ):
        monkeypatch.delenv(var, raising=False)

    disabled_cfg = Settings(
        _env_file=None,
        langsmith_tracing=False,
        langchain_tracing_v2=False,
        langsmith_api_key=None,
        langchain_api_key=None,
    )
    assert configure_langsmith_env(disabled_cfg) is False
    assert os.environ.get("LANGSMITH_TRACING") == "false"

    # Supports LANGCHAIN_API_KEY alias automatically
    alias_cfg = Settings(
        _env_file=None,
        langchain_api_key="lsv2_alias_key",
        langchain_project="companion-crm-alias",
    )
    assert configure_langsmith_env(alias_cfg) is True
    assert os.environ["LANGSMITH_TRACING"] == "true"
    assert os.environ["LANGSMITH_API_KEY"] == "lsv2_alias_key"
    assert os.environ["LANGCHAIN_API_KEY"] == "lsv2_alias_key"
    assert os.environ["LANGSMITH_PROJECT"] == "companion-crm-alias"


def test_health_exposes_langsmith_status():
    with TestClient(app) as client:
        res = client.get("/health")
        assert res.status_code == 200
        body = res.json()
        assert "langsmith_tracing" in body
        assert isinstance(body["langsmith_tracing"], bool)
        assert "langsmith_project" in body


def test_runtime_attaches_langsmith_tags_and_metadata():
    captured: dict[str, Any] = {}

    class _DummySnapshot:
        values: dict[str, Any] = {"messages": [], "todos": []}
        tasks: tuple[Any, ...] = ()

    class _SpyAgent:
        def stream(self, graph_input: Any, config: dict[str, Any], stream_mode: str = "updates"):
            captured["config"] = config
            return iter([])

        def get_state(self, config: dict[str, Any]):
            return _DummySnapshot()

    rt = AgentRuntime(agent=_SpyAgent())
    frames = list(rt.stream_turn(thread_id="ls-thread-1", user_role="sales_rep", message="Hello"))
    assert frames[-1].startswith("event: done")

    cfg = captured["config"]
    assert cfg["run_name"] == "companion_crm.chat-turn"
    assert "companion-crm" in cfg["tags"]
    assert "role:sales_rep" in cfg["tags"]
    assert cfg["metadata"]["thread_id"] == "ls-thread-1"
    assert cfg["metadata"]["user_role"] == "sales_rep"


def test_eval_harness_offline_mode_passes_all_cases():
    scripts_dir = Path(__file__).resolve().parent.parent / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import eval_harness

    results = eval_harness.run_eval(mode="offline")
    assert len(results) == 4
    assert all(r.passed for r in results), f"Failed eval cases: {[r for r in results if not r.passed]}"
