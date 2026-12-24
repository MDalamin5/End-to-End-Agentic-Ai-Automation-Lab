#!/usr/bin/env python3
"""Live HTTP smoke check against a running Companion CRM FastAPI server.

Usage:
    .venv/bin/python 28-Intorduction-to-deep-and-Agents-Harness/Comanion-Software/backend/scripts/smoke_api.py --base-url http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import sys

import httpx


def run_smoke(base_url: str) -> None:
    base = base_url.rstrip("/")
    with httpx.Client(base_url=base, timeout=15.0) as client:
        # 1. Health check
        health = client.get("/health")
        health.raise_for_status()
        assert health.json()["status"] == "ok", f"Unexpected health: {health.json()}"
        print(f"[OK] GET /health -> {health.json()}")

        # 2. OpenAPI schema
        openapi = client.get("/openapi.json")
        openapi.raise_for_status()
        paths = openapi.json().get("paths", {})
        assert "/api/v1/chat/stream" in paths
        assert "/api/v1/threads/{thread_id}/resume" in paths
        print(f"[OK] GET /openapi.json -> {len(paths)} paths registered")

        # 3. CRM snapshot
        snap = client.get("/api/v1/crm/snapshot")
        snap.raise_for_status()
        snap_data = snap.json()
        assert snap_data["companies_count"] >= 8
        assert snap_data["contacts_count"] >= 15
        print(f"[OK] GET /api/v1/crm/snapshot -> {snap_data}")

        # 4. Companion refresh & briefing
        refreshed = client.post("/api/v1/companion/refresh")
        refreshed.raise_for_status()
        briefing = refreshed.json()
        assert briefing["do_now"] is not None
        print(f"[OK] POST /api/v1/companion/refresh -> do_now='{briefing['do_now']['title']}'")

        # 5. Core CRM list endpoints
        for endpoint in (
            "/api/v1/companies",
            "/api/v1/contacts",
            "/api/v1/deals",
            "/api/v1/activities",
            "/api/v1/tickets",
            "/api/v1/email-drafts",
            "/api/v1/approvals/pending",
            "/api/v1/workspace/files",
        ):
            resp = client.get(endpoint)
            resp.raise_for_status()
            print(f"[OK] GET {endpoint} -> {resp.status_code}")

    print("\nAll live API smoke checks passed!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Live HTTP smoke check for Companion CRM API")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="Running FastAPI base URL")
    args = parser.parse_args()
    try:
        run_smoke(args.base_url)
    except Exception as exc:
        print(f"[FAIL] Smoke check failed: {exc}", file=sys.stderr)
        sys.exit(1)
