"""CRM and Companion LangChain tools backed by the shared SQLAlchemy repository."""

from app.agent.tools.analytics import ANALYTICS_TOOLS
from app.agent.tools.companion import COMPANION_TOOLS
from app.agent.tools.leads import LEAD_TOOLS
from app.agent.tools.outreach import OUTREACH_TOOLS
from app.agent.tools.pipeline import PIPELINE_TOOLS
from app.agent.tools.support import SUPPORT_TOOLS

ALL_CRM_TOOLS = [
    *COMPANION_TOOLS,
    *LEAD_TOOLS,
    *PIPELINE_TOOLS,
    *OUTREACH_TOOLS,
    *SUPPORT_TOOLS,
    *ANALYTICS_TOOLS,
]

__all__ = [
    "ALL_CRM_TOOLS",
    "ANALYTICS_TOOLS",
    "COMPANION_TOOLS",
    "LEAD_TOOLS",
    "OUTREACH_TOOLS",
    "PIPELINE_TOOLS",
    "SUPPORT_TOOLS",
]
