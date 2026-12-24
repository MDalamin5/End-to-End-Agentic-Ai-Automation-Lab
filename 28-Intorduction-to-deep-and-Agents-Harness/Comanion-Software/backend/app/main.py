"""FastAPI application entrypoint for Companion CRM Backend."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes_chat import router as chat_router
from app.api.routes_crm import router as crm_router
from app.api.routes_workspace import router as workspace_router
from app.config import settings
from app.db.database import init_db
from app.db.seed import seed_database


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Initialize SQLite schema and ensure deterministic B2B Agency seed data exists."""
    init_db()
    seed_database()
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        description="Single-Page Proactive AI Companion + Full B2B Agency CRM Backend",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(workspace_router)
    app.include_router(chat_router)
    app.include_router(crm_router)
    return app


app = create_app()
