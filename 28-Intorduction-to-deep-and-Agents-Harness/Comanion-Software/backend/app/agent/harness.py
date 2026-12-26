"""DeepAgents multi-agent harness, CompositeBackend routing, and HITL configuration."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING, Any

from deepagents import FilesystemPermission, create_deep_agent
from deepagents.backends import CompositeBackend, FilesystemBackend, StateBackend, StoreBackend
from deepagents.backends.protocol import EditResult, FileUploadResponse, WriteResult
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore

from app.agent.middleware import AuditLogMiddleware, RBACMiddleware
from app.agent.prompts import ORCHESTRATOR_SYSTEM_PROMPT
from app.agent.subagents import SKILLS_VIRTUAL_ROOT, build_subagents
from app.config import settings

if TYPE_CHECKING:
    from langchain.agents.middleware.human_in_the_loop import InterruptOnConfig
    from langchain_core.language_models.chat_models import BaseChatModel
    from langgraph.checkpoint.base import BaseCheckpointSaver
    from langgraph.graph.state import CompiledStateGraph
    from langgraph.store.base import BaseStore

# Virtual memory path for the agency operating playbook (AGENTS.md).
AGENTS_MD_VIRTUAL_PATH = "/memories/AGENTS.md"
MEMORY_NAMESPACE = ("companion_crm", "memories")

# Tier 2 & Tier 3 tools that pause LangGraph execution for human-in-the-loop approval.
# Subagents inherit this top-level interrupt_on mapping automatically in deepagents.
DEFAULT_INTERRUPT_ON: dict[str, bool | InterruptOnConfig] = {
    # Tier 3 — Strict HITL
    "send_email": {"allowed_decisions": ["approve", "edit", "reject"]},
    "merge_contacts": {"allowed_decisions": ["approve", "edit", "reject"]},
    # Tier 2 — HITL Interrupt
    "update_deal_stage": {"allowed_decisions": ["approve", "edit", "reject"]},
    "update_deal_value": {"allowed_decisions": ["approve", "edit", "reject"]},
    "update_ticket_status": {"allowed_decisions": ["approve", "edit", "reject"]},
}


class ReadOnlyFilesystemBackend(FilesystemBackend):
    """FilesystemBackend that blocks all write, edit, and upload operations."""

    _READ_ONLY_ERROR = "Read-only filesystem: writes and edits are not permitted under /skills/."

    def write(self, file_path: str, content: str) -> WriteResult:
        return WriteResult(error=self._READ_ONLY_ERROR, path=file_path)

    async def awrite(self, file_path: str, content: str) -> WriteResult:
        return WriteResult(error=self._READ_ONLY_ERROR, path=file_path)

    def edit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> EditResult:
        return EditResult(error=self._READ_ONLY_ERROR, path=file_path)

    async def aedit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> EditResult:
        return EditResult(error=self._READ_ONLY_ERROR, path=file_path)

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        return [FileUploadResponse(path=path, error="permission_denied") for path, _ in files]

    async def aupload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        return [FileUploadResponse(path=path, error="permission_denied") for path, _ in files]


def _seed_agents_md_in_store(store_backend: StoreBackend, agents_md_path: Path) -> None:
    """Seed AGENTS.md into the StoreBackend at /AGENTS.md if not already present."""
    if not agents_md_path.exists():
        return
    existing = store_backend.download_files(["/AGENTS.md"])
    if existing and existing[0].error is None and existing[0].content is not None:
        return
    store_backend.write("/AGENTS.md", agents_md_path.read_text(encoding="utf-8"))


def build_composite_backend(
    *,
    workspace_dir: Path | None = None,
    skills_dir: Path | None = None,
    agents_md_path: Path | None = None,
    store: BaseStore | None = None,
) -> tuple[CompositeBackend, BaseStore]:
    """Build the CompositeBackend routing /workspace, /memories, and /skills.

    Routes:
    - default      -> ``StateBackend`` (ephemeral scratchpad)
    - /workspace/  -> ``FilesystemBackend`` (local reports, proposals, exports)
    - /memories/   -> ``StoreBackend`` backed by ``InMemoryStore`` (seeded with AGENTS.md)
    - /skills/     -> ``ReadOnlyFilesystemBackend`` (read-only SKILL.md playbooks)
    """
    resolved_workspace = (workspace_dir or settings.workspace_dir).resolve()
    resolved_skills = (skills_dir or settings.skills_dir).resolve()
    resolved_agents_md = (agents_md_path or settings.agents_md_path).resolve()

    resolved_workspace.mkdir(parents=True, exist_ok=True)
    (resolved_workspace / "reports").mkdir(parents=True, exist_ok=True)

    active_store: BaseStore = store if store is not None else InMemoryStore()
    store_backend = StoreBackend(
        namespace=lambda _rt: MEMORY_NAMESPACE,
        store=active_store,
    )
    _seed_agents_md_in_store(store_backend, resolved_agents_md)

    composite = CompositeBackend(
        default=StateBackend(),
        routes={
            "/workspace/": FilesystemBackend(root_dir=resolved_workspace, virtual_mode=True),
            "/memories/": store_backend,
            "/skills/": ReadOnlyFilesystemBackend(root_dir=resolved_skills, virtual_mode=True),
        },
    )
    return composite, active_store


def build_checkpointer(
    *,
    use_sqlite: bool = False,
    sqlite_path: Path | None = None,
) -> BaseCheckpointSaver[Any]:
    """Create a LangGraph checkpointer (MemorySaver by default, optional SqliteSaver)."""
    if not use_sqlite:
        return MemorySaver()

    from langgraph.checkpoint.sqlite import SqliteSaver

    db_path = (sqlite_path or settings.checkpoint_db_path).resolve()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver


def build_companion_agent(
    *,
    model: str | BaseChatModel | None = None,
    reasoning_model: str | BaseChatModel | None = None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    store: BaseStore | None = None,
    workspace_dir: Path | None = None,
    skills_dir: Path | None = None,
    agents_md_path: Path | None = None,
    interrupt_on: dict[str, bool | InterruptOnConfig] | None = None,
    use_sqlite_checkpointer: bool = False,
    sqlite_checkpoint_path: Path | None = None,
    debug: bool = False,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Build and compile the Companion CRM multi-agent DeepAgents harness.

    Wires:
    - Orchestrator DeepAgent with ``ORCHESTRATOR_SYSTEM_PROMPT``
    - 6 tool-isolated subagents via ``SubAgentMiddleware``
    - ``CompositeBackend`` (/workspace, /memories, read-only /skills)
    - ``MemoryMiddleware`` loading ``AGENTS.md`` from ``/memories/AGENTS.md``
    - ``SkillsMiddleware`` discovering playbooks under ``/skills/``
    - ``FilesystemPermission`` denying writes to ``/skills/**``
    - LangGraph checkpointer (``MemorySaver`` or ``SqliteSaver``) + ``InMemoryStore``
    - Tier 2 & Tier 3 HITL interrupts via ``interrupt_on``
    """
    orchestrator_model: str | BaseChatModel = model if model is not None else settings.default_model
    subagents = build_subagents(
        default_model=orchestrator_model,
        reasoning_model=reasoning_model,
    )

    composite_backend, active_store = build_composite_backend(
        workspace_dir=workspace_dir,
        skills_dir=skills_dir,
        agents_md_path=agents_md_path,
        store=store,
    )
    active_checkpointer = (
        checkpointer
        if checkpointer is not None
        else build_checkpointer(
            use_sqlite=use_sqlite_checkpointer,
            sqlite_path=sqlite_checkpoint_path,
        )
    )
    effective_interrupt_on = dict(DEFAULT_INTERRUPT_ON)
    if interrupt_on is not None:
        effective_interrupt_on.update(interrupt_on)

    permissions = [
        FilesystemPermission(
            operations=["write"],
            paths=["/skills/**"],
            mode="deny",
        ),
    ]
    custom_middleware = [
        RBACMiddleware(),
        AuditLogMiddleware(),
    ]

    return create_deep_agent(
        model=orchestrator_model,
        system_prompt=ORCHESTRATOR_SYSTEM_PROMPT,
        subagents=subagents,
        middleware=custom_middleware,
        backend=composite_backend,
        skills=[SKILLS_VIRTUAL_ROOT],
        memory=[AGENTS_MD_VIRTUAL_PATH],
        permissions=permissions,
        interrupt_on=effective_interrupt_on,
        checkpointer=active_checkpointer,
        store=active_store,
        name="companion_crm_orchestrator",
        debug=debug,
    )


__all__ = [
    "AGENTS_MD_VIRTUAL_PATH",
    "DEFAULT_INTERRUPT_ON",
    "MEMORY_NAMESPACE",
    "ReadOnlyFilesystemBackend",
    "build_checkpointer",
    "build_companion_agent",
    "build_composite_backend",
]
