"""Targeted regression tests for Gate 2 adversarial boundary probes."""
from __future__ import annotations

from io import BytesIO
import uuid

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from app.schemas.surveys import ImageOrigin, SurveyCreateRequest


def _make_png_bytes(width: int = 128, height: int = 128) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), (20, 130, 140)).save(buf, format="PNG")
    return buf.getvalue()


def test_nul_bytes_rejected_before_postgres_text_jsonb_persistence(
    client_no_model: TestClient,
) -> None:
    """NUL (0x00) bytes crash PostgreSQL TEXT/JSONB queries with psycopg.DataError (HTTP 500)
    unless rejected during schema/header validation (400/422)."""
    with pytest.raises(ValueError):
        SurveyCreateRequest(
            uploadId=uuid.uuid4(),
            roi={"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0},
            hardCoralConfirmed=True,
            notes="operator note\x00with nul",
        )

    with pytest.raises(ValueError):
        ImageOrigin(provenance="known", label="site\x00one")

    up = client_no_model.post(
        "/api/v1/uploads",
        files={"image": ("valid.png", _make_png_bytes(), "image/png")},
    )
    assert up.status_code == 201
    upload_id = up.json()["uploadId"]

    resp = client_no_model.post(
        "/api/v1/surveys",
        headers={"Idempotency-Key": "key\x00nul"},
        json={
            "uploadId": upload_id,
            "roi": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0},
            "hardCoralConfirmed": True,
            "notes": "clean",
        },
    )
    assert resp.status_code in (400, 422), (
        f"Expected 400/422 for NUL byte in Idempotency-Key, got {resp.status_code}"
    )

    resp_region = client_no_model.get("/api/v1/regions/laksha%00dweep/climate")
    assert resp_region.status_code in (400, 404, 422)
