"""Shared fixtures: reset the in-memory store to seed data around every test."""
import copy

import pytest

from src.tools import store

_SEED = copy.deepcopy(store._DB)


@pytest.fixture(autouse=True)
def fresh_db():
    store._DB.clear()
    store._DB.update(copy.deepcopy(_SEED))
    yield store._DB
    store._DB.clear()
    store._DB.update(copy.deepcopy(_SEED))
