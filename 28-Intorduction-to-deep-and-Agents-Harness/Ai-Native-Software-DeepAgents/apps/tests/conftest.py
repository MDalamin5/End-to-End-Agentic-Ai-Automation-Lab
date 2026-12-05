"""Shared fixtures: every test gets its own brand-new shop database and audit log."""
import pytest

from src.tools import store


@pytest.fixture(autouse=True)
def fresh_db(tmp_path, monkeypatch):
    """A new store.db (filled with sample data on first use) for each test."""
    monkeypatch.setenv("STORE_DB_PATH", str(tmp_path / "store.db"))


@pytest.fixture(autouse=True)
def audit_log(tmp_path, monkeypatch):
    path = tmp_path / "audit.jsonl"
    monkeypatch.setenv("AUDIT_LOG_PATH", str(path))
    return path


@pytest.fixture(autouse=True)
def auto_approve(monkeypatch):
    """Unit tests call tools outside a graph, so the interrupt gate is auto-approved.
    Gate behaviour is tested explicitly in test_confirmation_gate.py."""
    monkeypatch.setattr(store, "_confirm", lambda request: True)
