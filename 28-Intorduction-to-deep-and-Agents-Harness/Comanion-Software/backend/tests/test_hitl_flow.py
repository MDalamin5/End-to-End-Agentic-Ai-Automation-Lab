"""Offline integration tests for HITL interrupt/resume, AuditLogMiddleware, and RBACMiddleware."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from deepagents import create_deep_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from sqlalchemy import select

from app.agent.harness import DEFAULT_INTERRUPT_ON
from app.agent.middleware import AuditLogMiddleware, RBACMiddleware
from app.agent.tools.pipeline import update_deal_stage_tool
from app.db.database import configure_database, get_session, init_db
from app.db.models import AuditLog, Deal
from app.db.seed import seed_database


class _ScriptedFakeChatModel(GenericFakeChatModel):
    """Offline fake chat model that yields scripted AIMessages (including tool_calls)."""

    def bind_tools(self, tools: Any, *, tool_choice: Any = None, **kwargs: Any) -> _ScriptedFakeChatModel:
        return self


@pytest.fixture()
def seeded_db(tmp_path: Path):
    db_file = tmp_path / "hitl_test.db"
    configure_database(f"sqlite:///{db_file.as_posix()}")
    init_db()
    seed_database(force=True)
    return db_file


def _first_open_deal_id() -> int:
    with get_session() as db:
        deal = db.scalar(select(Deal).where(Deal.stage == "proposal_sent"))
        assert deal is not None
        return deal.id


def test_rbac_middleware_blocks_sales_rep_and_allows_manager():
    mw = RBACMiddleware()
    called = {"count": 0}

    def handler(_req: Any) -> ToolMessage:
        called["count"] += 1
        return ToolMessage(content='{"status": "merged"}', tool_call_id="tc-1", name="merge_contacts")

    rep_req = SimpleNamespace(
        tool_call={"id": "tc-1", "name": "merge_contacts", "args": {"primary_contact_id": 1, "duplicate_contact_id": 2}},
        runtime=SimpleNamespace(config={"configurable": {"thread_id": "t-rep", "user_role": "sales_rep"}}),
    )
    rep_res = mw.wrap_tool_call(rep_req, handler)
    assert isinstance(rep_res, ToolMessage)
    assert rep_res.status == "error"
    assert json.loads(rep_res.content)["error"] == "forbidden"
    assert called["count"] == 0

    mgr_req = SimpleNamespace(
        tool_call={"id": "tc-2", "name": "merge_contacts", "args": {"primary_contact_id": 1, "duplicate_contact_id": 2}},
        runtime=SimpleNamespace(config={"configurable": {"thread_id": "t-mgr", "user_role": "manager"}}),
    )
    mgr_res = mw.wrap_tool_call(mgr_req, handler)
    assert isinstance(mgr_res, ToolMessage)
    assert called["count"] == 1
    assert json.loads(mgr_res.content)["status"] == "merged"


def test_audit_log_middleware_records_mutating_tool_call(seeded_db: Path):
    mw = AuditLogMiddleware()
    deal_id = _first_open_deal_id()

    def handler(_req: Any) -> ToolMessage:
        return ToolMessage(
            content=json.dumps({"id": deal_id, "stage": "negotiation"}),
            tool_call_id="tc-audit",
            name="update_deal_stage",
        )

    req = SimpleNamespace(
        tool_call={"id": "tc-audit", "name": "update_deal_stage", "args": {"deal_id": deal_id, "new_stage": "negotiation"}},
        runtime=SimpleNamespace(
            config={
                "configurable": {"thread_id": "thread-audit-1", "user_role": "manager"},
                "metadata": {"lc_agent_name": "pipeline_agent"},
            }
        ),
    )
    mw.wrap_tool_call(req, handler)

    with get_session() as db:
        logs = db.scalars(select(AuditLog).where(AuditLog.thread_id == "thread-audit-1")).all()
        assert len(logs) == 1
        assert logs[0].tool_name == "update_deal_stage"
        assert logs[0].entity_type == "deal"
        assert logs[0].entity_id == deal_id
        assert logs[0].hitl_decision == "approved"
        assert logs[0].agent_name == "pipeline_agent"


def _build_hitl_test_agent(scripted_messages: list[AIMessage]):
    model = _ScriptedFakeChatModel(messages=iter(scripted_messages))
    return create_deep_agent(
        model=model,
        tools=[update_deal_stage_tool],
        middleware=[RBACMiddleware(), AuditLogMiddleware()],
        interrupt_on=DEFAULT_INTERRUPT_ON,
        checkpointer=MemorySaver(),
        name="hitl_test_agent",
    )


def test_hitl_interrupt_approve_executes_mutation(seeded_db: Path):
    deal_id = _first_open_deal_id()
    agent = _build_hitl_test_agent(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_approve_1",
                        "name": "update_deal_stage",
                        "args": {"deal_id": deal_id, "new_stage": "negotiation"},
                    }
                ],
            ),
            AIMessage(content=f"Deal {deal_id} moved to negotiation."),
        ]
    )
    config = {"configurable": {"thread_id": "hitl-approve-thread", "user_role": "manager"}}

    # 1. Invoke pauses at HITL interrupt
    first = agent.invoke({"messages": [{"role": "user", "content": "Move deal to negotiation"}]}, config=config)
    assert first.get("__interrupt__")

    # Deal stage must NOT have changed yet
    with get_session() as db:
        assert db.get(Deal, deal_id).stage == "proposal_sent"

    # 2. Resume with approve
    resumed = agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), config=config)
    assert not resumed.get("__interrupt__")

    with get_session() as db:
        assert db.get(Deal, deal_id).stage == "negotiation"


def test_hitl_interrupt_edit_applies_modified_args(seeded_db: Path):
    deal_id = _first_open_deal_id()
    agent = _build_hitl_test_agent(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_edit_1",
                        "name": "update_deal_stage",
                        "args": {"deal_id": deal_id, "new_stage": "closed_won"},
                    }
                ],
            ),
            AIMessage(content=f"Deal {deal_id} moved to negotiation per edited approval."),
        ]
    )
    config = {"configurable": {"thread_id": "hitl-edit-thread", "user_role": "manager"}}

    first = agent.invoke({"messages": [{"role": "user", "content": "Close deal"}]}, config=config)
    assert first.get("__interrupt__")

    # Edit decision changes new_stage from closed_won -> negotiation
    resumed = agent.invoke(
        Command(
            resume={
                "decisions": [
                    {
                        "type": "edit",
                        "edited_action": {
                            "name": "update_deal_stage",
                            "args": {"deal_id": deal_id, "new_stage": "negotiation"},
                        },
                    }
                ]
            }
        ),
        config=config,
    )
    assert not resumed.get("__interrupt__")

    with get_session() as db:
        assert db.get(Deal, deal_id).stage == "negotiation"


def test_hitl_interrupt_reject_prevents_mutation(seeded_db: Path):
    deal_id = _first_open_deal_id()
    agent = _build_hitl_test_agent(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_reject_1",
                        "name": "update_deal_stage",
                        "args": {"deal_id": deal_id, "new_stage": "closed_lost"},
                    }
                ],
            ),
            AIMessage(content="Understood, I cancelled the stage change."),
        ]
    )
    config = {"configurable": {"thread_id": "hitl-reject-thread", "user_role": "manager"}}

    first = agent.invoke({"messages": [{"role": "user", "content": "Mark deal lost"}]}, config=config)
    assert first.get("__interrupt__")

    resumed = agent.invoke(
        Command(resume={"decisions": [{"type": "reject", "message": "Client asked for one more week"}]}),
        config=config,
    )
    assert not resumed.get("__interrupt__")

    with get_session() as db:
        assert db.get(Deal, deal_id).stage == "proposal_sent"
