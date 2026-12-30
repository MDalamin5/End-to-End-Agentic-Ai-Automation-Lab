"""Typed UI canvas artifact schemas and parser for fenced ui_artifact blocks."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, Field

ArtifactType = Literal[
    "analytics_view",
    "action_queue",
    "call_brief",
    "table",
    "deal_card",
    "email_draft",
    "markdown_report",
]

_UI_ARTIFACT_RE = re.compile(r"```ui_artifact\s*\n(.*?)```", re.DOTALL)


class UIArtifact(BaseModel):
    """Structured payload rendered on the Single-Page Companion canvas."""

    type: ArtifactType
    title: str
    data: dict[str, Any] = Field(default_factory=dict)


def extract_ui_artifacts(text: str) -> list[UIArtifact]:
    """Parse any fenced ```ui_artifact JSON blocks from an agent response."""
    artifacts: list[UIArtifact] = []
    for match in _UI_ARTIFACT_RE.finditer(text or ""):
        raw = match.group(1).strip()
        try:
            payload = json.loads(raw)
            artifacts.append(UIArtifact.model_validate(payload))
        except Exception:
            continue
    return artifacts


__all__ = ["ArtifactType", "UIArtifact", "extract_ui_artifacts"]
