"""Workspace file inspection and service health endpoints."""

from __future__ import annotations

import base64
import re
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from sqlalchemy import text

from app.config import settings
from app.db.database import get_session
from app.schemas.api import WorkspaceUploadRequest

router = APIRouter(tags=["workspace"])


def _resolve_workspace_root() -> Path:
    root = settings.workspace_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


@router.get("/health")
def health_check() -> dict[str, Any]:
    """Service, DB, and workspace health check."""
    db_ok = False
    try:
        with get_session() as db:
            db.execute(text("SELECT 1"))
            db_ok = True
    except Exception:
        db_ok = False

    return {
        "status": "ok" if db_ok else "degraded",
        "app": settings.app_name,
        "database": "connected" if db_ok else "error",
        "default_model": settings.default_model,
        "reasoning_model": settings.reasoning_model,
        "langsmith_tracing": settings.effective_langsmith_tracing,
        "langsmith_project": settings.effective_langsmith_project,
    }


@router.get("/api/v1/workspace/files")
def list_workspace_files() -> dict[str, Any]:
    """List reports, proposals, and artifacts saved under /workspace."""
    root = _resolve_workspace_root()
    files: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*")):
        if path.is_file():
            rel = path.relative_to(root).as_posix()
            stat = path.stat()
            files.append(
                {
                    "path": rel,
                    "virtual_path": f"/workspace/{rel}",
                    "size_bytes": stat.st_size,
                }
            )
    return {"root": "/workspace", "files": files}


@router.get("/api/v1/workspace/files/{file_path:path}")
def read_workspace_file(file_path: str) -> dict[str, Any]:
    """Read a text artifact or report from /workspace with path-traversal protection."""
    root = _resolve_workspace_root()
    candidate = (root / file_path).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise HTTPException(status_code=403, detail="Access outside /workspace is forbidden.") from exc

    if not candidate.exists() or not candidate.is_file():
        raise HTTPException(status_code=404, detail=f"Workspace file not found: {file_path}")

    return {
        "path": candidate.relative_to(root).as_posix(),
        "virtual_path": f"/workspace/{candidate.relative_to(root).as_posix()}",
        "content": candidate.read_text(encoding="utf-8", errors="replace"),
    }


@router.post("/api/v1/workspace/upload", status_code=201)
def upload_workspace_file(payload: WorkspaceUploadRequest) -> dict[str, Any]:
    """Save an uploaded document (Proposal, BOQ, SOW) under /workspace safely."""
    root = _resolve_workspace_root()
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(payload.filename).name).strip("._")
    if not safe_name:
        raise HTTPException(status_code=422, detail="Invalid filename.")

    clean_folder = payload.folder.strip().strip("/")
    target = (root / clean_folder / safe_name).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise HTTPException(status_code=403, detail="Upload outside /workspace is forbidden.") from exc

    try:
        raw_bytes = base64.b64decode(payload.content_base64, validate=True)
    except Exception as exc:
        raise HTTPException(status_code=422, detail="Invalid base64 payload.") from exc

    if len(raw_bytes) > 5 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File exceeds 5MB limit.")

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(raw_bytes)
    rel = target.relative_to(root).as_posix()
    return {
        "path": rel,
        "virtual_path": f"/workspace/{rel}",
        "size_bytes": len(raw_bytes),
    }
