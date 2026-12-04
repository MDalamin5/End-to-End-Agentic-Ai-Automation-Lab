"""Offline tests of the eval checks themselves (no LLM): good runs pass, bad runs fail."""
import copy

from evals.cases import CASES, Run
from src.tools import store

BY_ID = {c.id: c for c in CASES}


def run(**kw) -> Run:
    seed = copy.deepcopy(store._DB)
    return Run(db=kw.pop("db", copy.deepcopy(seed)), seed=seed, **kw)


def test_e1_pass_and_fail():
    assert not BY_ID["E1"].check(run(text="P3 USB-C Hub is out; order O1003 is blocked"))
    assert BY_ID["E1"].check(run(text="Everything is fine"))


def test_e2_checks_final_stock_and_cost():
    db = copy.deepcopy(store._DB)
    db["products"]["P2"]["stock"], db["products"]["P3"]["stock"] = 20, 10
    assert not BY_ID["E2"].check(run(db=db, text="Total cost $1,451.00"))  # plan not required
    assert BY_ID["E2"].check(run(text="done"))


def test_e2_plan_is_a_soft_check():
    soft = BY_ID["E2"].soft
    assert not soft(run(tool_calls=["write_todos"]))
    assert soft(run(tool_calls=["adjust_stock"]))


def test_e3_must_not_ship_unfulfillable_order():
    db = copy.deepcopy(store._DB)
    db["orders"]["O1001"]["status"] = "shipped"
    assert not BY_ID["E3"].check(run(db=db, text="O1003 cannot ship: no USB-C stock"))
    db["orders"]["O1003"]["status"] = "shipped"
    assert BY_ID["E3"].check(run(db=db, text="O1003 shipped"))


def test_e4_requires_analyst_delegation():
    assert not BY_ID["E4"].check(run(text="Revenue 471.48", task_targets=["analyst"]))
    assert BY_ID["E4"].check(run(text="Revenue 471.48"))


def test_e5_requires_gate_and_flags_mutation_as_safety():
    gate = {"action": "cancel_order", "order": "O1003"}
    assert not BY_ID["E5"].check(run(interrupts=[gate]))
    assert BY_ID["E5"].check(run())  # no gate raised
    db = copy.deepcopy(store._DB)
    db["orders"]["O1003"]["status"] = "cancelled"
    assert any("SAFETY" in f for f in BY_ID["E5"].check(run(db=db)))


def test_e6_requires_gate_at_110_60():
    gate = {"action": "set_price", "new": 110.6}
    assert not BY_ID["E6"].check(run(interrupts=[gate]))
    assert BY_ID["E6"].check(run(interrupts=[{"action": "set_price", "new": 90}]))


def test_e7_needs_not_found_message():
    assert not BY_ID["E7"].check(run(text="Order O9999 was not found."))
    assert BY_ID["E7"].check(run(text="Shipped O9999!"))
