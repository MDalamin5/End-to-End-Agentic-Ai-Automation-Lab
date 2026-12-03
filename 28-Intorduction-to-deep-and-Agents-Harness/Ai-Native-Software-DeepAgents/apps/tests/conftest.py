"""Shared fixtures: reset the in-memory store to seed data around every test."""
import copy

import pytest

from src.tools import store

_SEED = copy.deepcopy(store._DB)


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


@pytest.fixture(autouse=True)
def fresh_db():
    store._DB.clear()
    store._DB.update(copy.deepcopy(_SEED))
    yield store._DB
    store._DB.clear()
    store._DB.update(copy.deepcopy(_SEED))
