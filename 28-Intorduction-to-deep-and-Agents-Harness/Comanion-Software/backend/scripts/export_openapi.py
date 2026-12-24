#!/usr/bin/env python3
"""Export and freeze the FastAPI OpenAPI specification to backend/openapi.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app


def export_openapi(output_path: Path | None = None) -> Path:
    target = output_path or (BACKEND_DIR / "openapi.json")
    schema = app.openapi()
    target.write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target


if __name__ == "__main__":
    out = export_openapi()
    spec = json.loads(out.read_text(encoding="utf-8"))
    print(f"Exported OpenAPI {spec.get('openapi')} ({len(spec.get('paths', {}))} paths) -> {out}")
