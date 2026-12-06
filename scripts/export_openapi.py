#!/usr/bin/env python3
"""Export the FastAPI OpenAPI 3.1 contract to docs/openapi.json without running model inference."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

os.environ.setdefault("SKIP_MODEL_LOAD", "true")

from app.main import create_app  # noqa: E402


def main() -> None:
    app = create_app(load_model_on_startup=False)
    schema = app.openapi()
    out_path = REPO_ROOT / "docs" / "openapi.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(schema, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote OpenAPI schema to {out_path} ({len(schema.get('paths', {}))} paths)")


if __name__ == "__main__":
    main()
