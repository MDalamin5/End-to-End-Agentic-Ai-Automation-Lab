"""Specialized subagent definitions with strict tool isolation and skill mappings."""

from __future__ import annotations

from typing import TYPE_CHECKING

from deepagents import SubAgent

from app.agent.middleware import AuditLogMiddleware, RBACMiddleware
from app.agent.prompts import (
    ANALYTICS_AGENT_SYSTEM_PROMPT,
    COMPANION_COACH_SYSTEM_PROMPT,
    LEAD_AGENT_SYSTEM_PROMPT,
    OUTREACH_AGENT_SYSTEM_PROMPT,
    PIPELINE_AGENT_SYSTEM_PROMPT,
    SUPPORT_AGENT_SYSTEM_PROMPT,
)
from app.agent.tools import (
    ANALYTICS_TOOLS,
    COMPANION_TOOLS,
    LEAD_TOOLS,
    OUTREACH_TOOLS,
    PIPELINE_TOOLS,
    SUPPORT_TOOLS,
)
from app.agent.tools.leads import get_contact_context_tool, search_contacts_tool
from app.agent.tools.pipeline import get_deal_360_tool, get_stale_deals_tool, log_activity_tool
from app.agent.tools.support import get_company_health_tool, query_tickets_tool
from app.config import settings

if TYPE_CHECKING:
    from langchain_core.language_models.chat_models import BaseChatModel

# Virtual skill directory mounted by CompositeBackend for SkillsMiddleware discovery.
SKILLS_VIRTUAL_ROOT = "/skills/"

# Explicit mapping from each subagent to its owned SKILL.md files under /skills/.
SUBAGENT_SKILL_MAP: dict[str, list[str]] = {
    "companion_coach_agent": [
        "/skills/next-best-action/SKILL.md",
        "/skills/call-coaching-and-offers/SKILL.md",
    ],
    "lead_agent": [
        "/skills/lead-qualification/SKILL.md",
    ],
    "pipeline_agent": [
        "/skills/deal-health-audit/SKILL.md",
    ],
    "outreach_agent": [
        "/skills/outreach-playbook/SKILL.md",
    ],
    "support_agent": [
        "/skills/churn-triage/SKILL.md",
    ],
    "analytics_agent": [
        "/skills/revenue-forecast/SKILL.md",
    ],
}

# Strictly isolated tool sets per subagent.
COMPANION_COACH_TOOLS = [
    *COMPANION_TOOLS,
    # Read-only cross-domain context needed for proactive Do Now / Today / Tomorrow coaching
    get_stale_deals_tool,
    get_deal_360_tool,
    query_tickets_tool,
    get_company_health_tool,
]

OUTREACH_SUBAGENT_TOOLS = [
    *OUTREACH_TOOLS,
    # Read-only context needed to personalize outreach without mutating contacts or deals
    get_contact_context_tool,
    get_deal_360_tool,
    search_contacts_tool,
]

SUPPORT_SUBAGENT_TOOLS = [
    *SUPPORT_TOOLS,
    # Activity logging for founder check-ins / ticket triage notes
    log_activity_tool,
]


def build_subagents(
    *,
    default_model: str | BaseChatModel | None = None,
    reasoning_model: str | BaseChatModel | None = None,
) -> list[SubAgent]:
    """Construct the 6 isolated CRM subagent specs for ``create_deep_agent``.

    Model tiering:
    - Reasoning tier: ``companion_coach_agent``, ``outreach_agent``, ``analytics_agent``
    - Standard/Fast tier: ``lead_agent``, ``pipeline_agent``, ``support_agent``
    """
    std_model: str | BaseChatModel = default_model if default_model is not None else settings.default_model
    if reasoning_model is not None:
        rsn_model: str | BaseChatModel = reasoning_model
    elif default_model is not None and not isinstance(default_model, str):
        # When a caller passes a pre-initialized chat model (e.g., in offline tests),
        # reuse it across all tiers unless a distinct reasoning_model was provided.
        rsn_model = default_model
    else:
        rsn_model = settings.reasoning_model

    shared_middleware = [RBACMiddleware(), AuditLogMiddleware()]

    return [
        SubAgent(
            name="companion_coach_agent",
            description=(
                "Proactive daily companion and call coach. Analyzes completed vs. missed activities, "
                "stale proposals, urgent retainer tickets, and renewals to build the prioritized "
                "Do Now / Today / Tomorrow queue with call scripts and margin-safe offer guidance."
            ),
            system_prompt=COMPANION_COACH_SYSTEM_PROMPT,
            tools=COMPANION_COACH_TOOLS,
            model=rsn_model,
            middleware=list(shared_middleware),
            skills=[SKILLS_VIRTUAL_ROOT],
        ),
        SubAgent(
            name="lead_agent",
            description=(
                "Lead intake, ICP qualification scoring, duplicate contact detection, and contact "
                "merging (HITL-gated)."
            ),
            system_prompt=LEAD_AGENT_SYSTEM_PROMPT,
            tools=list(LEAD_TOOLS),
            model=std_model,
            middleware=list(shared_middleware),
            skills=[SKILLS_VIRTUAL_ROOT],
        ),
        SubAgent(
            name="pipeline_agent",
            description=(
                "Agency deal queries, 360-degree deal inspection, stale proposal audits, activity "
                "logging, and HITL-gated deal stage or value updates."
            ),
            system_prompt=PIPELINE_AGENT_SYSTEM_PROMPT,
            tools=list(PIPELINE_TOOLS),
            model=std_model,
            middleware=list(shared_middleware),
            skills=[SKILLS_VIRTUAL_ROOT],
        ),
        SubAgent(
            name="outreach_agent",
            description=(
                "Drafts concise founder-to-founder follow-up emails and proposals grounded in live "
                "contact and deal context, and queues HITL-gated email sends."
            ),
            system_prompt=OUTREACH_AGENT_SYSTEM_PROMPT,
            tools=OUTREACH_SUBAGENT_TOOLS,
            model=rsn_model,
            middleware=list(shared_middleware),
            skills=[SKILLS_VIRTUAL_ROOT],
        ),
        SubAgent(
            name="support_agent",
            description=(
                "Triages client delivery and support tickets, correlates urgent issues with company "
                "health and retainer renewals to flag churn risk, and handles HITL-gated ticket updates."
            ),
            system_prompt=SUPPORT_AGENT_SYSTEM_PROMPT,
            tools=SUPPORT_SUBAGENT_TOOLS,
            model=std_model,
            middleware=list(shared_middleware),
            skills=[SKILLS_VIRTUAL_ROOT],
        ),
        SubAgent(
            name="analytics_agent",
            description=(
                "Runs read-only SQL queries and pipeline summaries to compute weighted revenue "
                "forecasts, retainer vs. project breakdowns, and writes reports to /workspace/reports/."
            ),
            system_prompt=ANALYTICS_AGENT_SYSTEM_PROMPT,
            tools=list(ANALYTICS_TOOLS),
            model=rsn_model,
            middleware=list(shared_middleware),
            skills=[SKILLS_VIRTUAL_ROOT],
        ),
    ]


__all__ = [
    "COMPANION_COACH_TOOLS",
    "OUTREACH_SUBAGENT_TOOLS",
    "SKILLS_VIRTUAL_ROOT",
    "SUBAGENT_SKILL_MAP",
    "SUPPORT_SUBAGENT_TOOLS",
    "build_subagents",
]
