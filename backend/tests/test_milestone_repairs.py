"""Targeted regression tests for milestone repairs:
1. NUL (\x00) byte rejection across schemas, headers, path params, and query filters.
2. Immutable GET /surveys/{id} & GET /surveys climate evidence (fetchedAt, delayed, marker, etc.).
3. Transaction safety in VisionClassifier.ensure_model_version_row (no premature commit).
4. PDF report 0.0 ms / None latency formatting.
"""
from __future__ import annotations

import base64
import datetime as dt
from io import BytesIO
import re
import uuid
import zlib

from fastapi.testclient import TestClient
from PIL import Image
import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.config import Settings
from app.db import get_session_factory
from app.main import create_app
from app.models import Artifact, ClimateSnapshot, ModelVersion, Region
from app.schemas.climate import ClimateResult, ClimateRow, GeoMarker
from app.schemas.surveys import (
    HealthResult,
    ImageOrigin,
    RecommendationItem,
    RoiBox,
    SurveyCreateRequest,
    SurveyImageMeta,
    SurveyRecord,
)
from app.services.climate import ingest_noaa_raw_bytes
from app.services.pdf_report import generate_survey_pdf
from app.services.vision import EXPECTED_ID2LABEL, InferenceOutput, VisionClassifier
from tests.conftest import authenticate_client, create_test_user


def _make_png_bytes(width: int = 128, height: int = 128) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), (20, 130, 140)).save(buf, format="PNG")
    return buf.getvalue()


def _extract_pdf_text(pdf_bytes: bytes) -> str:
    chunks: list[str] = []
    for match in re.finditer(rb"stream\r?\n(.*?)endstream", pdf_bytes, re.DOTALL):
        raw = match.group(1).strip()
        try:
            decoded_a85 = base64.a85decode(raw[:-2] if raw.endswith(b"~>") else raw)
            chunks.append(zlib.decompress(decoded_a85).decode("latin-1", errors="ignore"))
        except Exception:
            try:
                chunks.append(zlib.decompress(raw).decode("latin-1", errors="ignore"))
            except zlib.error:
                chunks.append(raw.decode("latin-1", errors="ignore"))
    return "\n".join(chunks)


def test_nul_bytes_rejected_across_all_survey_and_climate_inputs(
    client_no_model: TestClient,
) -> None:
    # 1. Schema validation (ValueError)
    with pytest.raises(ValueError, match="NUL"):
        SurveyCreateRequest(
            uploadId=uuid.uuid4(),
            roi={"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0},
            hardCoralConfirmed=True,
            environmentRegionId="laksha\x00dweep",
        )

    # 2. HTTP POST /surveys body fields with NUL -> 422
    up = client_no_model.post(
        "/api/v1/uploads",
        files={"image": ("valid.png", _make_png_bytes(), "image/png")},
    )
    assert up.status_code == 201
    upload_id = up.json()["uploadId"]

    for bad_body in (
        {"notes": "bad\x00note"},
        {"imageOrigin": {"provenance": "known", "label": "site\x001"}},
        {"environmentRegionId": "laksha\x00dweep"},
    ):
        resp = client_no_model.post(
            "/api/v1/surveys",
            headers={"Idempotency-Key": f"nul-body-{uuid.uuid4()}"},
            json={
                "uploadId": upload_id,
                "roi": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0},
                "hardCoralConfirmed": True,
                **bad_body,
            },
        )
        assert resp.status_code == 422
        assert resp.json()["error"]["code"] == "VALIDATION_ERROR"

    # 3. GET /surveys query filters with NUL -> 422
    r_list_region = client_no_model.get("/api/v1/surveys?region=laksha%00dweep")
    assert r_list_region.status_code == 422
    assert r_list_region.json()["error"]["code"] == "INVALID_REGION_FILTER"

    r_list_status = client_no_model.get("/api/v1/surveys?status=complete%00")
    assert r_list_status.status_code == 422
    assert r_list_status.json()["error"]["code"] == "INVALID_STATUS_FILTER"

    # 4. Region path parameter with NUL on both /climate and /refresh -> 422
    r_clim = client_no_model.get("/api/v1/regions/laksha%00dweep/climate")
    assert r_clim.status_code == 422
    assert r_clim.json()["error"]["code"] == "INVALID_REGION_ID"

    r_ref = client_no_model.post("/api/v1/regions/laksha%00dweep/refresh")
    assert r_ref.status_code == 422
    assert r_ref.json()["error"]["code"] == "INVALID_REGION_ID"


def test_saved_survey_climate_fetched_at_and_delayed_are_immutable(
    isolated_env: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    today = dt.datetime.now(dt.timezone.utc).date()
    d_obs = today - dt.timedelta(days=1)  # delayed=False at creation time
    noaa_bytes = (
        "Name:\nLakshadweep, India\n"
        "Polygon Middle Longitude:\n72.8750\n"
        "Polygon Middle Latitude:\n10.3250\n"
        "YYYY MM DD SST_MIN SST_MAX SST@90th_HS SSTA@90th_HS 90th_HS>0 DHW_from_90th_HS>1 BAA_7day_max\n"
        f"{d_obs.year} {d_obs.month:02d} {d_obs.day:02d} 29.8 30.6 30.35 1.96 0.43 0.0 1\n"
    ).encode("utf-8")

    with get_session_factory()() as db:
        region = db.get(Region, "lakshadweep")
        if region is None:
            region = Region(
                id="lakshadweep",
                name="Lakshadweep, India",
                lat=None,
                lon=None,
                source_url="https://www.coralreefwatch.noaa.gov/product/vs/data/lakshadweep.txt",
            )
            db.add(region)
            db.commit()
        ingest_noaa_raw_bytes(db, region=region, raw_bytes=noaa_bytes, settings=isolated_env)

    app = create_app(settings_override=isolated_env, load_model_on_startup=False)
    vision: VisionClassifier = app.state.vision

    # Tagged in-test stub of VisionClassifier readiness/inference for climate-immutability test only.
    vision._status = "ready"
    vision._error_code = None
    vision._runtime_version = "test-runtime"
    vision._model = object()
    vision._processor = object()

    async def _stub_predict(_img: Image.Image) -> InferenceOutput:
        return InferenceOutput(
            raw_label="CORAL",
            display_label="Healthy hard coral",
            scores={"CORAL": 0.91, "CORAL_BL": 0.09},
            review_required=False,
            threshold=0.70,
            model_id=vision.model_id,
            revision="678da240bd46d5a00d5d0f26cd5e4e129685ca71",
            device="cpu",
            preprocessing_version="vit-rgb-224-v1",
            runtime_version="test-runtime",
            elapsed_ms=12.5,
            warnings=["Softmax scores are model confidence values on hard-coral patches, not calibrated ecological certainty."],
        )

    monkeypatch.setattr(vision, "predict", _stub_predict)

    with TestClient(app) as client:
        authenticate_client(client)
        up = client.post(
            "/api/v1/uploads",
            files={"image": ("patch.png", _make_png_bytes(), "image/png")},
        )
        assert up.status_code == 201
        resp = client.post(
            "/api/v1/surveys",
            headers={"Idempotency-Key": f"immut-{uuid.uuid4()}"},
            json={
                "uploadId": up.json()["uploadId"],
                "roi": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0},
                "hardCoralConfirmed": True,
                "environmentRegionId": "lakshadweep",
                "pairingConfirmed": False,
                "notes": "Freeze climate evidence test",
            },
        )
        assert resp.status_code == 201, resp.text
        created = resp.json()
        orig_fetched_at = created["climate"]["fetchedAt"]
        orig_delayed = created["climate"]["delayed"]
        orig_marker = created["climate"]["marker"]
        orig_warnings = created["climate"]["warnings"]
        assert orig_fetched_at is not None
        assert orig_delayed is False

        # Simulate a later same-hash NOAA refresh (mutates climate_snapshots.fetched_at)
        # AND simulate region metadata change + flipped delayed status.
        with get_session_factory()() as db:
            snap = db.scalar(select(ClimateSnapshot).where(ClimateSnapshot.region_id == "lakshadweep"))
            assert snap is not None
            snap.fetched_at = dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=10)
            reg = db.get(Region, "lakshadweep")
            assert reg is not None
            reg.name = "Mutated Station Name"
            reg.lat = 11.111
            reg.lon = 77.777
            db.commit()

        # Also simulate build_climate_result_from_snapshot returning opposite delayed flag
        import app.api.surveys as surveys_api

        orig_builder = surveys_api.build_climate_result_from_snapshot

        def _flipped_delayed_builder(*args, **kwargs):
            res = orig_builder(*args, **kwargs)
            res.delayed = not orig_delayed
            return res

        monkeypatch.setattr(surveys_api, "build_climate_result_from_snapshot", _flipped_delayed_builder)

        detail = client.get(f"/api/v1/surveys/{created['id']}")
        assert detail.status_code == 200
        d_climate = detail.json()["climate"]
        assert d_climate["fetchedAt"] == orig_fetched_at
        assert d_climate["delayed"] is orig_delayed
        assert d_climate["marker"] == orig_marker
        assert d_climate["stationName"] == "Lakshadweep, India"
        assert d_climate["warnings"] == orig_warnings

        lst = client.get("/api/v1/surveys")
        assert lst.status_code == 200
        l_climate = lst.json()["items"][0]["climate"]
        assert l_climate["fetchedAt"] == orig_fetched_at
        assert l_climate["delayed"] is orig_delayed
        assert l_climate["marker"] == orig_marker
        assert l_climate["stationName"] == "Lakshadweep, India"


def test_ensure_model_version_row_does_not_commit_prematurely_and_handles_race(
    isolated_env: Settings,
) -> None:
    vision = VisionClassifier(isolated_env)
    vision._status = "ready"
    vision._runtime_version = "torch-test;transformers-test"
    vision._model = object()
    vision._processor = object()

    with get_session_factory()() as db:
        owner = create_test_user(db)
        owner_id = owner.id

    art_id = uuid.uuid4()
    with get_session_factory()() as db:
        db.add(
            Artifact(
                id=art_id,
                owner_id=owner_id,
                kind="survey_crop",
                relative_path=f"crops/{art_id}.png",
                content_type="image/png",
                sha256="a" * 64,
                bytes=123,
            )
        )
        db.flush()

        mv_id = vision.ensure_model_version_row(db)
        assert mv_id is not None
        # Simulate downstream survey failure before final commit -> rollback must revert BOTH!
        db.rollback()

    with get_session_factory()() as db:
        assert db.get(Artifact, art_id) is None
        assert db.get(ModelVersion, mv_id) is None

    # Now verify IntegrityError race inside ensure_model_version_row keeps outer crop_artifact intact
    pre_id = uuid.uuid4()
    with get_session_factory()() as db:
        db.add(
            ModelVersion(
                id=pre_id,
                model_id=vision.model_id,
                revision=vision.revision,
                artifact_sha256=None,
                runtime_version=vision._runtime_version,
                label_mapping={str(k): v for k, v in EXPECTED_ID2LABEL.items()},
                license="agpl-3.0",
            )
        )
        db.commit()

    art2_id = uuid.uuid4()
    with get_session_factory()() as db:
        db.add(
            Artifact(
                id=art2_id,
                owner_id=owner_id,
                kind="survey_crop",
                relative_path=f"crops/{art2_id}.png",
                content_type="image/png",
                sha256="b" * 64,
                bytes=456,
            )
        )
        db.flush()

        # Force initial select() miss and IntegrityError inside begin_nested()
        orig_scalar = db.scalar
        calls = {"n": 0}

        def _racing_scalar(stmt, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                return None
            return orig_scalar(stmt, *args, **kwargs)

        db.scalar = _racing_scalar  # type: ignore[method-assign]
        try:
            resolved_id = vision.ensure_model_version_row(db)
        finally:
            db.scalar = orig_scalar  # type: ignore[method-assign]

        assert resolved_id == pre_id
        db.commit()

    with get_session_factory()() as db:
        assert db.get(Artifact, art2_id) is not None


def test_pdf_report_formats_zero_and_none_elapsed_ms() -> None:
    def _build_record(elapsed_ms: float | None) -> SurveyRecord:
        return SurveyRecord(
            id=uuid.uuid4(),
            created_at=dt.datetime(2026, 12, 5, 12, 0, tzinfo=dt.timezone.utc),
            status="complete",
            image=SurveyImageMeta(
                upload_id=uuid.uuid4(),
                width=224,
                height=224,
                original_sha256="0" * 64,
                preview_url="/api/v1/artifacts/00000000-0000-0000-0000-000000000001",
                crop_url="/api/v1/artifacts/00000000-0000-0000-0000-000000000002",
            ),
            image_origin=ImageOrigin(provenance="unknown"),
            environment_region_id="lakshadweep",
            environment_as_of=None,
            pairing_confirmed=False,
            pairing_status="unpaired",
            notes="",
            health=HealthResult(
                status="complete",
                raw_label="CORAL",
                display_label="Healthy hard coral",
                scores={"CORAL": 0.9, "CORAL_BL": 0.1},
                review_required=False,
                threshold=0.70,
                model_id="NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1",
                revision="678da240bd46d5a00d5d0f26cd5e4e129685ca71",
                device="cpu",
                roi=RoiBox(x=0.0, y=0.0, w=1.0, h=1.0),
                roi_method="manual",
                preprocessing_version="vit-rgb-224-v1",
                runtime_version="torch-test",
                elapsed_ms=elapsed_ms,
                error_code=None,
                warnings=[],
            ),
            climate=ClimateResult(
                station_id="lakshadweep",
                station_name="Lakshadweep, India",
                marker=GeoMarker(lat=10.325, lon=72.875),
                source_url="https://www.coralreefwatch.noaa.gov/product/vs/data/lakshadweep.txt",
                fetched_at="2026-12-05T12:00:00+00:00",
                observation_date="2026-12-03",
                status="cached",
                delayed=False,
                latest=ClimateRow(date="2026-12-03", sst_c=30.1, alert_code=0),
                latest_alert_label="No Stress",
                rows=[],
                warnings=[],
                raw_sha256="1" * 64,
                parser_version="noaa-crw-v1",
            ),
            segmentation=None,
            recommendations=[RecommendationItem(rule_id="R1", text="Ok", evidence=["test"])],
            rule_version="evidence-v1",
            warnings=[],
        )

    pdf_zero = generate_survey_pdf(
        _build_record(0.0), preview_path=None, crop_path=None
    )
    txt_zero = _extract_pdf_text(pdf_zero)
    assert "0.0 ms" in txt_zero
    assert "— ms" not in txt_zero

    pdf_none = generate_survey_pdf(
        _build_record(None), preview_path=None, crop_path=None
    )
    txt_none = _extract_pdf_text(pdf_none)
    assert "device=cpu" in txt_none
    runtime_lines = [ln for ln in txt_none.splitlines() if "device=cpu" in ln]
    assert runtime_lines and all("ms)" not in ln and "0.0 ms" not in ln for ln in runtime_lines)
