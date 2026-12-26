"""Offline unit tests for Sprint 2: Multi-Agent DeepAgents Harness."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from deepagents.middleware.skills import _list_skills
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore

from app.agent.harness import (
    AGENTS_MD_VIRTUAL_PATH,
    DEFAULT_INTERRUPT_ON,
    ReadOnlyFilesystemBackend,
    build_companion_agent,
    build_composite_backend,
)
from app.agent.prompts import (
    ANALYTICS_AGENT_SYSTEM_PROMPT,
    COMPANION_COACH_SYSTEM_PROMPT,
    LEAD_AGENT_SYSTEM_PROMPT,
    ORCHESTRATOR_SYSTEM_PROMPT,
    OUTREACH_AGENT_SYSTEM_PROMPT,
    PIPELINE_AGENT_SYSTEM_PROMPT,
    SUPPORT_AGENT_SYSTEM_PROMPT,
)
from app.agent.subagents import (
    SKILLS_VIRTUAL_ROOT,
    SUBAGENT_SKILL_MAP,
    build_subagents,
)
from app.agent.tools import (
    ANALYTICS_TOOLS,
    COMPANION_TOOLS,
    LEAD_TOOLS,
    OUTREACH_TOOLS,
    PIPELINE_TOOLS,
    SUPPORT_TOOLS,
)
from app.config import settings


class _ToolCapableFakeChatModel(GenericFakeChatModel):
    """Offline fake chat model that supports bind_tools for DeepAgents compilation."""

    def bind_tools(self, tools: Any, *, tool_choice: Any = None, **kwargs: Any) -> _ToolCapableFakeChatModel:
        return self


def _make_fake_model(reply: str = "Ready to help with your B2B agency CRM.") -> _ToolCapableFakeChatModel:
    return _ToolCapableFakeChatModel(messages=iter([AIMessage(content=reply)] * 8))


def test_prompts_enforce_core_guardrails():
    """All prompts enforce zero-invented-data and ui_artifact output."""
    for prompt in (
        ORCHESTRATOR_SYSTEM_PROMPT,
        COMPANION_COACH_SYSTEM_PROMPT,
        LEAD_AGENT_SYSTEM_PROMPT,
        PIPELINE_AGENT_SYSTEM_PROMPT,
        OUTREACH_AGENT_SYSTEM_PROMPT,
        SUPPORT_AGENT_SYSTEM_PROMPT,
        ANALYTICS_AGENT_SYSTEM_PROMPT,
    ):
        assert "Zero Invented Data" in prompt
        assert "ui_artifact" in prompt

    assert "Do Now / Today / Tomorrow" in ORCHESTRATOR_SYSTEM_PROMPT
    assert "Do Now / Today / Tomorrow" in COMPANION_COACH_SYSTEM_PROMPT


def test_subagent_tool_isolation_and_count():
    """All 6 subagents exist with strict domain tool isolation."""
    fake_model = _make_fake_model()
    subagents = build_subagents(default_model=fake_model)
    assert len(subagents) == 6

    by_name = {sa["name"]: sa for sa in subagents}
    assert set(by_name.keys()) == {
        "companion_coach_agent",
        "lead_agent",
        "pipeline_agent",
        "outreach_agent",
        "support_agent",
        "analytics_agent",
    }

    def tool_names(name: str) -> set[str]:
        return {t.name for t in by_name[name]["tools"]}

    # analytics_agent: ONLY ANALYTICS_TOOLS (strictly read-only SQL + pipeline summary)
    assert tool_names("analytics_agent") == {t.name for t in ANALYTICS_TOOLS}

    # lead_agent: ONLY LEAD_TOOLS
    assert tool_names("lead_agent") == {t.name for t in LEAD_TOOLS}

    # pipeline_agent: ONLY PIPELINE_TOOLS
    assert tool_names("pipeline_agent") == {t.name for t in PIPELINE_TOOLS}

    # outreach_agent: OUTREACH_TOOLS + read-only contact/deal context (no deal/ticket/contact mutations)
    outreach_names = tool_names("outreach_agent")
    assert {t.name for t in OUTREACH_TOOLS}.issubset(outreach_names)
    assert {"get_contact_context", "get_deal_360", "search_contacts"}.issubset(outreach_names)
    assert outreach_names.isdisjoint({"update_deal_stage", "update_deal_value", "merge_contacts", "update_ticket_status"})

    # companion_coach_agent: COMPANION_TOOLS + read-only context (no email send, deal mutation, or contact merge)
    coach_names = tool_names("companion_coach_agent")
    assert {t.name for t in COMPANION_TOOLS}.issubset(coach_names)
    assert {"get_stale_deals", "get_deal_360", "query_tickets", "get_company_health"}.issubset(coach_names)
    assert coach_names.isdisjoint({"send_email", "merge_contacts", "update_deal_stage", "update_deal_value", "update_ticket_status"})

    # support_agent: SUPPORT_TOOLS + log_activity (no deal/email/contact mutations)
    support_names = tool_names("support_agent")
    assert {t.name for t in SUPPORT_TOOLS}.issubset(support_names)
    assert "log_activity" in support_names
    assert support_names.isdisjoint({"send_email", "merge_contacts", "update_deal_stage", "update_deal_value"})

    # Every subagent configures the shared skills virtual root
    for sa in subagents:
        assert sa["skills"] == [SKILLS_VIRTUAL_ROOT]


def test_composite_backend_routing_and_readonly_skills(tmp_path: Path):
    """CompositeBackend routes /workspace, /memories (seeded AGENTS.md), and read-only /skills."""
    workspace_dir = tmp_path / "workspace"
    store = InMemoryStore()
    backend, returned_store = build_composite_backend(
        workspace_dir=workspace_dir,
        skills_dir=settings.skills_dir,
        agents_md_path=settings.agents_md_path,
        store=store,
    )
    assert returned_store is store
    assert isinstance(backend.routes["/skills/"], ReadOnlyFilesystemBackend)

    # 1. /workspace/ writes to local FilesystemBackend
    w_res = backend.write("/workspace/reports/q4_test.md", "# Q4 Forecast\nWeighted: $100,000")
    assert w_res.error is None
    assert (workspace_dir / "reports" / "q4_test.md").read_text(encoding="utf-8").startswith("# Q4 Forecast")

    # 2. /memories/ is backed by StoreBackend and pre-seeded with AGENTS.md
    agents_dl = backend.download_files([AGENTS_MD_VIRTUAL_PATH])
    assert len(agents_dl) == 1
    assert agents_dl[0].error is None
    assert agents_dl[0].content is not None
    assert b"Agency Operating Playbook" in agents_dl[0].content

    mem_write = backend.write("/memories/vip_notes.md", "Velvet & Vine prefers Slack updates.")
    assert mem_write.error is None
    mem_dl = backend.download_files(["/memories/vip_notes.md"])
    assert mem_dl[0].content == b"Velvet & Vine prefers Slack updates."

    # 3. /skills/ is readable and strictly read-only
    skill_dl = backend.download_files(["/skills/next-best-action/SKILL.md"])
    assert skill_dl[0].error is None
    assert skill_dl[0].content is not None

    skill_write = backend.write("/skills/hacked.md", "should fail")
    assert skill_write.error is not None
    skill_edit = backend.edit("/skills/next-best-action/SKILL.md", "next", "hacked")
    assert skill_edit.error is not None


def test_skill_discovery_matches_subagent_skill_map(tmp_path: Path):
    """SkillsMiddleware helper discovers all 7 skills and every mapped subagent skill exists."""
    backend, _ = build_composite_backend(
        workspace_dir=tmp_path / "ws",
        skills_dir=settings.skills_dir,
        agents_md_path=settings.agents_md_path,
    )
    discovered = _list_skills(backend, SKILLS_VIRTUAL_ROOT)
    discovered_names = {s["name"] for s in discovered}
    discovered_paths = {s["path"] for s in discovered}

    assert discovered_names == {
        "next-best-action",
        "call-coaching-and-offers",
        "lead-qualification",
        "deal-health-audit",
        "outreach-playbook",
        "churn-triage",
        "revenue-forecast",
    }

    # Every skill mapped to a subagent must exist in the discovered skill set
    mapped_paths = {path for paths in SUBAGENT_SKILL_MAP.values() for path in paths}
    assert mapped_paths == discovered_paths


def test_interrupt_on_configuration_matches_hitl_policy():
    """Tier 2 & Tier 3 tools are HITL-gated; Tier 1 read/draft tools are auto-executed."""
    expected_gated = {
        "send_email",
        "merge_contacts",
        "update_deal_stage",
        "update_deal_value",
        "update_ticket_status",
    }
    assert set(DEFAULT_INTERRUPT_ON.keys()) == expected_gated

    for tool_name, cfg in DEFAULT_INTERRUPT_ON.items():
        assert isinstance(cfg, dict), f"{tool_name} should use InterruptOnConfig dict"
        assert cfg["allowed_decisions"] == ["approve", "edit", "reject"]

    # Tier 1 tools must NOT be in DEFAULT_INTERRUPT_ON
    for tier1_tool in (
        "get_daily_activity_status",
        "get_missed_activities",
        "search_contacts",
        "query_deals",
        "create_email_draft",
        "log_activity",
        "run_readonly_sql",
    ):
        assert tier1_tool not in DEFAULT_INTERRUPT_ON


def test_build_companion_agent_and_offline_smoke_invoke(tmp_path: Path):
    """build_companion_agent compiles with MemorySaver + Store and runs offline with a fake model."""
    fake_model = _make_fake_model("Here is your agency briefing.")
    checkpointer = MemorySaver()
    store = InMemoryStore()

    agent = build_companion_agent(
        model=fake_model,
        checkpointer=checkpointer,
        store=store,
        workspace_dir=tmp_path / "workspace",
        skills_dir=settings.skills_dir,
        agents_md_path=settings.agents_md_path,
    )

    assert agent.name == "companion_crm_orchestrator"
    assert agent.checkpointer is checkpointer
    assert agent.store is store

    # Verify offline execution loads AGENTS.md via MemoryMiddleware and skills via SkillsMiddleware
    config = {"configurable": {"thread_id": "test-offline-thread"}}
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "Brief me on today"}]},
        config=config,
    )

    # Private middleware state (memory_contents, skills_metadata) is stored in the checkpoint
    snapshot = agent.get_state(config)
    assert "memory_contents" in snapshot.values
    assert AGENTS_MD_VIRTUAL_PATH in snapshot.values["memory_contents"]
    assert "Agency Operating Playbook" in snapshot.values["memory_contents"][AGENTS_MD_VIRTUAL_PATH]

    assert "skills_metadata" in snapshot.values
    assert len(snapshot.values["skills_metadata"]) == 7

    ai_messages = [m for m in result["messages"] if getattr(m, "type", None) == "ai"]
    assert ai_messages
    assert ai_messages[-1].content == "Here is your agency briefing."


def test_sqlite_checkpointer_persists_threads_across_restarts(tmp_path: Path):
    """SqliteSaver persists thread history across fresh agent & runtime instances."""
    from app.api.runtime import AgentRuntime

    checkpoint_db = tmp_path / "checkpoints.db"
    ws_dir = tmp_path / "workspace"

    agent_1 = build_companion_agent(
        model=_make_fake_model("Persisted reply from run 1."),
        use_sqlite_checkpointer=True,
        sqlite_checkpoint_path=checkpoint_db,
        workspace_dir=ws_dir,
    )
    agent_1.invoke(
        {"messages": [{"role": "user", "content": "Remember this briefing"}]},
        config={"configurable": {"thread_id": "persist-thread-1"}},
    )

    # Simulate a server restart with a brand new agent + runtime pointing to the same SQLite DB
    agent_2 = build_companion_agent(
        model=_make_fake_model("Reply from run 2."),
        use_sqlite_checkpointer=True,
        sqlite_checkpoint_path=checkpoint_db,
        workspace_dir=ws_dir,
    )
    rt = AgentRuntime(agent=agent_2)
    rt._hydrate_persisted_threads()

    threads = rt.list_threads()
    assert any(t.thread_id == "persist-thread-1" for t in threads)

    state = rt.get_thread_state("persist-thread-1")
    assert any(m["content"] == "Remember this briefing" for m in state.messages)
    assert any(m["content"] == "Persisted reply from run 1." for m in state.messages)
