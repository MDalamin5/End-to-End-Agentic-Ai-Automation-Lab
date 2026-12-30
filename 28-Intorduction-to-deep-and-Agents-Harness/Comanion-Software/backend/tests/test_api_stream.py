"""Offline FastAPI SSE streaming, HITL resume, Companion, CRM CRUD, and workspace tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from deepagents import create_deep_agent
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from sqlalchemy import select

from app.agent.harness import DEFAULT_INTERRUPT_ON
from app.agent.middleware import AuditLogMiddleware, RBACMiddleware
from app.agent.tools.pipeline import update_deal_stage_tool
from app.api.runtime import runtime
from app.config import settings
from app.db.database import configure_database, get_session, init_db
from app.db.models import Deal
from app.db.seed import seed_database
from app.main import create_app


class _ScriptedFakeChatModel(GenericFakeChatModel):
    def bind_tools(self, tools: Any, *, tool_choice: Any = None, **kwargs: Any) -> _ScriptedFakeChatModel:
        return self


def _parse_sse(raw_body: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_body.strip().split("\n\n"):
        event_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event: "):
                event_name = line.removeprefix("event: ").strip()
            elif line.startswith("data: "):
                data_lines.append(line.removeprefix("data: "))
        if data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


@pytest.fixture()
def api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "api_test.db"
    ws_dir = tmp_path / "workspace"
    ws_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "workspace_dir", ws_dir)

    configure_database(f"sqlite:///{db_file.as_posix()}")
    init_db()
    seed_database(force=True)

    # Reset runtime threads between tests
    runtime._threads.clear()

    app = create_app()
    with TestClient(app) as client:
        yield client, ws_dir


def test_health_and_crm_snapshot(api_client):
    client, _ = api_client

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["database"] == "connected"

    snap = client.get("/api/v1/crm/snapshot")
    assert snap.status_code == 200
    data = snap.json()
    assert data["companies_count"] == 8
    assert data["contacts_count"] == 15
    assert data["stale_deals_count"] >= 3
    assert data["urgent_tickets_count"] >= 2


def test_companion_briefing_refresh_and_action_lifecycle(api_client):
    client, _ = api_client

    # Refresh generates prioritized recommendations from live DB signals
    refreshed = client.post("/api/v1/companion/refresh")
    assert refreshed.status_code == 200
    body = refreshed.json()
    assert body["completed_today_count"] >= 3
    assert body["missed_overdue_count"] >= 3
    assert body["do_now"] is not None
    assert body["newly_created_count"] >= 1

    action_id = body["do_now"]["id"]

    # Accept creates a planned activity
    accepted = client.post(f"/api/v1/companion/actions/{action_id}/accept")
    assert accepted.status_code == 200
    assert accepted.json()["recommendation"]["status"] == "accepted"
    assert accepted.json()["created_activity"]["status"] == "planned"

    # Snooze and dismiss remaining recommendations if present
    briefing = client.get("/api/v1/companion/briefing").json()
    if briefing["today_queue"]:
        snooze_id = briefing["today_queue"][0]["id"]
        snoozed = client.post(f"/api/v1/companion/actions/{snooze_id}/snooze", json={"horizon": "tomorrow"})
        assert snoozed.status_code == 200
        assert snoozed.json()["status"] == "snoozed"
        assert snoozed.json()["horizon"] == "tomorrow"

    if briefing["tomorrow_plan"]:
        dismiss_id = briefing["tomorrow_plan"][0]["id"]
        dismissed = client.post(f"/api/v1/companion/actions/{dismiss_id}/dismiss")
        assert dismissed.status_code == 200
        assert dismissed.json()["status"] == "dismissed"


def test_full_crm_crud_and_workspace_endpoints(api_client):
    client, ws_dir = api_client

    # Companies CRUD
    new_co = client.post(
        "/api/v1/companies",
        json={"name": "Acme AI Lab", "domain": "acme.ai", "industry": "B2B SaaS", "tier": "mid", "health_score": 85},
    )
    assert new_co.status_code == 201
    co_id = new_co.json()["id"]
    assert client.patch(f"/api/v1/companies/{co_id}", json={"health_score": 90}).json()["health_score"] == 90
    assert client.get(f"/api/v1/companies/{co_id}").status_code == 200

    # Contacts CRUD
    new_contact = client.post(
        "/api/v1/contacts",
        json={"company_id": co_id, "full_name": "Jordan Lee", "email": "jordan@acme.ai", "job_title": "CTO"},
    )
    assert new_contact.status_code == 201
    contact_id = new_contact.json()["id"]
    assert client.patch(f"/api/v1/contacts/{contact_id}", json={"lead_score": 88}).json()["lead_score"] == 88

    # Deals CRUD
    new_deal = client.post(
        "/api/v1/deals",
        json={
            "company_id": co_id,
            "contact_id": contact_id,
            "title": "Acme AI Automation Build",
            "deal_type": "project",
            "amount": 25000.0,
            "stage": "discovery",
        },
    )
    assert new_deal.status_code == 201
    deal_id = new_deal.json()["id"]
    assert client.patch(f"/api/v1/deals/{deal_id}", json={"stage": "proposal_sent"}).json()["stage"] == "proposal_sent"

    # Activities create + update (pending_review) + complete + delete
    new_act = client.post(
        "/api/v1/activities",
        json={
            "entity_type": "deal",
            "entity_id": deal_id,
            "activity_type": "site_visit",
            "summary": "Initial architecture site visit",
        },
    )
    assert new_act.status_code == 201
    act_id = new_act.json()["id"]
    patched = client.patch(
        f"/api/v1/activities/{act_id}",
        json={"outcome": "Drafted SOW", "status": "pending_review"},
    )
    assert patched.status_code == 200
    assert patched.json()["status"] == "pending_review"
    assert patched.json()["outcome"] == "Drafted SOW"

    # Workspace upload (valid + path-traversal blocked)
    import base64

    uploaded = client.post(
        "/api/v1/workspace/upload",
        json={
            "folder": f"documents/deal_{deal_id}",
            "filename": "proposal_v1.txt",
            "content_base64": base64.b64encode(b"Proposal Scope v1").decode("ascii"),
        },
    )
    assert uploaded.status_code == 201
    assert uploaded.json()["virtual_path"].endswith("proposal_v1.txt")

    bad_upload = client.post(
        "/api/v1/workspace/upload",
        json={
            "folder": "../../etc",
            "filename": "passwd",
            "content_base64": base64.b64encode(b"nope").decode("ascii"),
        },
    )
    assert bad_upload.status_code == 403

    deleted = client.delete(f"/api/v1/activities/{act_id}")
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True

    # Activities create + complete
    new_act = client.post(
        "/api/v1/activities",
        json={"entity_type": "deal", "entity_id": deal_id, "activity_type": "call", "summary": "Discovery call"},
    )
    assert new_act.status_code == 201
    act_id = new_act.json()["id"]
    completed = client.patch(f"/api/v1/activities/{act_id}/complete", json={"outcome": "Great fit"})
    assert completed.status_code == 200
    assert completed.json()["status"] == "completed"

    # Tickets & Email Drafts
    new_ticket = client.post(
        "/api/v1/tickets",
        json={"company_id": co_id, "contact_id": contact_id, "subject": "Webhook timeout", "priority": "high"},
    )
    assert new_ticket.status_code == 201
    assert client.patch(f"/api/v1/tickets/{new_ticket.json()['id']}", json={"status": "resolved"}).json()["status"] == "resolved"

    new_draft = client.post(
        "/api/v1/email-drafts",
        json={"contact_id": contact_id, "deal_id": deal_id, "subject": "Quick follow-up", "body": "Hi Jordan..."},
    )
    assert new_draft.status_code == 201
    assert client.get("/api/v1/email-drafts").status_code == 200
    assert client.get("/api/v1/audit-logs").status_code == 200

    # Workspace files listing, reading, and path traversal guard
    report_path = ws_dir / "reports" / "forecast.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("# Forecast\nWeighted: $150,000", encoding="utf-8")

    ws_list = client.get("/api/v1/workspace/files")
    assert ws_list.status_code == 200
    assert any(f["path"] == "reports/forecast.md" for f in ws_list.json()["files"])

    ws_read = client.get("/api/v1/workspace/files/reports/forecast.md")
    assert ws_read.status_code == 200
    assert "$150,000" in ws_read.json()["content"]

    ws_escape = client.get("/api/v1/workspace/files/../../etc/passwd")
    assert ws_escape.status_code in {403, 404}


def test_chat_stream_emits_token_and_ui_artifact_and_hitl_resume(api_client):
    client, _ = api_client

    with get_session() as db:
        deal = db.scalar(select(Deal).where(Deal.stage == "proposal_sent"))
        assert deal is not None
        deal_id = deal.id

    # 1. Inject offline agent that triggers an HITL interrupt on update_deal_stage, then replies with ui_artifact
    reply_with_artifact = (
        f"Moved deal #{deal_id} to negotiation.\n\n"
        "```ui_artifact\n"
        '{"type": "deal_card", "title": "Updated Deal", "data": {"deal_id": ' + str(deal_id) + ', "stage": "negotiation"}}\n'
        "```"
    )
    fake_model = _ScriptedFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "call_sse_1",
                            "name": "update_deal_stage",
                            "args": {"deal_id": deal_id, "new_stage": "negotiation"},
                        }
                    ],
                ),
                AIMessage(content=reply_with_artifact),
            ]
        )
    )
    agent = create_deep_agent(
        model=fake_model,
        tools=[update_deal_stage_tool],
        middleware=[RBACMiddleware(), AuditLogMiddleware()],
        interrupt_on=DEFAULT_INTERRUPT_ON,
        checkpointer=MemorySaver(),
        name="sse_test_agent",
    )
    runtime.set_agent(agent)

    # 2. Stream initial turn -> should pause and emit hitl_interrupt + done
    stream_resp = client.post(
        "/api/v1/chat/stream",
        json={"thread_id": "sse-hitl-1", "message": "Move deal to negotiation", "user_role": "manager"},
    )
    assert stream_resp.status_code == 200
    assert stream_resp.headers["content-type"].startswith("text/event-stream")
    events = _parse_sse(stream_resp.text)
    event_names = [e[0] for e in events]
    assert "hitl_interrupt" in event_names
    assert "done" in event_names

    interrupt_payload = next(data for name, data in events if name == "hitl_interrupt")
    assert interrupt_payload["tool"] == "update_deal_stage"
    assert interrupt_payload["risk_tier"] == "tier_2"

    # Verify /approvals/pending and /threads/{id}/state report the paused interrupt
    pending = client.get("/api/v1/approvals/pending").json()
    assert len(pending) == 1
    assert pending[0]["thread_id"] == "sse-hitl-1"
    assert pending[0]["tool_name"] == "update_deal_stage"

    threads = client.get("/api/v1/threads").json()
    assert any(t["thread_id"] == "sse-hitl-1" and t["has_pending_interrupt"] for t in threads)

    # 3. Resume with approve -> should execute tool, emit token + workspace_artifact + done
    resume_resp = client.post(
        "/api/v1/threads/sse-hitl-1/resume",
        json={"decision": "approve", "user_role": "manager"},
    )
    assert resume_resp.status_code == 200
    resume_events = _parse_sse(resume_resp.text)
    resume_names = [e[0] for e in resume_events]
    assert "token" in resume_names
    assert "workspace_artifact" in resume_names
    assert "done" in resume_names
    assert "hitl_interrupt" not in resume_names

    artifact_payload = next(data for name, data in resume_events if name == "workspace_artifact")
    assert artifact_payload["type"] == "deal_card"
    assert artifact_payload["data"]["stage"] == "negotiation"

    # Confirm DB mutation succeeded and no pending approvals remain
    with get_session() as db:
        assert db.get(Deal, deal_id).stage == "negotiation"
    assert client.get("/api/v1/approvals/pending").json() == []
