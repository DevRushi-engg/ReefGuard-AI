"""Independent black-box P0 acceptance tests (T01-T16, T20) against /api/v1 and docs/openapi.json."""
from __future__ import annotations

from collections.abc import Iterator
import csv
import datetime as dt
import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
from typing import Any
import urllib.error
import urllib.request
import uuid

from fastapi.testclient import TestClient
from PIL import Image
from PIL.TiffImagePlugin import IFDRational
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings  # noqa: E402
from app.db import Base, configure_db, get_engine  # noqa: E402
from app.main import create_app  # noqa: E402
from tests.conftest import TEST_JWT_SECRET, authenticate_client  # noqa: E402
from pydantic import SecretStr  # noqa: E402

OPENAPI_PATH = REPO_ROOT / "docs" / "openapi.json"
SAMPLES_DIR = REPO_ROOT / "artifacts" / "samples"
MANIFEST_PATH = SAMPLES_DIR / "manifest.csv"
HF_CACHE_DIR = REPO_ROOT / "models" / "hf-cache"
M1_MODEL_ID = "NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1"
M1_REVISION = "678da240bd46d5a00d5d0f26cd5e4e129685ca71"
M1_CACHE_DIR = HF_CACHE_DIR / "hub" / "models--NMFS-OSI--noaa-esd-coral-bleaching-vit-classifier-v1"

SHA40_RE = re.compile(r"^[a-fA-F0-9]{40}$")
SHA64_RE = re.compile(r"^[a-fA-F0-9]{64}$")


# ---------------------------------------------------------------------------
# OpenAPI 3.1 contract validator
# ---------------------------------------------------------------------------

def _load_openapi() -> dict[str, Any]:
    return json.loads(OPENAPI_PATH.read_text(encoding="utf-8"))


def _validate_against_schema(
    value: Any,
    schema: dict[str, Any],
    components: dict[str, Any],
    path: str = "$",
) -> None:
    if "$ref" in schema:
        ref_name = schema["$ref"].split("/")[-1]
        _validate_against_schema(value, components[ref_name], components, path)
        return

    if "anyOf" in schema:
        errors: list[str] = []
        for branch in schema["anyOf"]:
            try:
                _validate_against_schema(value, branch, components, path)
                return
            except AssertionError as exc:
                errors.append(str(exc))
        raise AssertionError(f"{path}: value {value!r} matched none of anyOf ({errors})")

    if "enum" in schema:
        assert value in schema["enum"], f"{path}: {value!r} not in enum {schema['enum']}"

    expected_type = schema.get("type")
    if expected_type == "null":
        assert value is None, f"{path}: expected null, got {value!r}"
        return
    if expected_type == "boolean":
        assert isinstance(value, bool), f"{path}: expected bool, got {type(value).__name__}"
        return
    if expected_type == "integer":
        assert isinstance(value, int) and not isinstance(value, bool), (
            f"{path}: expected int, got {type(value).__name__}"
        )
        return
    if expected_type == "number":
        assert isinstance(value, (int, float)) and not isinstance(value, bool), (
            f"{path}: expected number, got {type(value).__name__}"
        )
        assert math.isfinite(float(value)), f"{path}: non-finite number {value!r}"
        return
    if expected_type == "string":
        assert isinstance(value, str), f"{path}: expected str, got {type(value).__name__}"
        return
    if expected_type == "array":
        assert isinstance(value, list), f"{path}: expected list, got {type(value).__name__}"
        item_schema = schema.get("items")
        if item_schema:
            for idx, item in enumerate(value):
                _validate_against_schema(item, item_schema, components, f"{path}[{idx}]")
        return
    if expected_type == "object":
        assert isinstance(value, dict), f"{path}: expected object, got {type(value).__name__}"
        for req in schema.get("required", []):
            assert req in value, f"{path}: missing required key {req!r}"
        props = schema.get("properties", {})
        addl = schema.get("additionalProperties")
        for k, v in value.items():
            if k in props:
                _validate_against_schema(v, props[k], components, f"{path}.{k}")
            elif isinstance(addl, dict):
                _validate_against_schema(v, addl, components, f"{path}.{k}")


def assert_matches_openapi(data: Any, schema_name: str) -> None:
    spec = _load_openapi()
    components = spec["components"]["schemas"]
    assert schema_name in components, f"Schema {schema_name!r} missing from openapi.json"
    _validate_against_schema(data, components[schema_name], components, schema_name)


def assert_error_envelope(resp, expected_status: int | tuple[int, ...]) -> dict[str, Any]:
    statuses = (expected_status,) if isinstance(expected_status, int) else expected_status
    assert resp.status_code in statuses, (
        f"Expected status {statuses}, got {resp.status_code}: {resp.text}"
    )
    assert "Traceback" not in resp.text, f"Raw traceback leaked in response: {resp.text}"
    body = resp.json()
    assert_matches_openapi(body, "ErrorEnvelope")
    err = body["error"]
    assert isinstance(err["code"], str) and err["code"]
    assert isinstance(err["message"], str) and err["message"]
    assert isinstance(err["requestId"], str) and err["requestId"]
    assert "field" in err
    return err


# ---------------------------------------------------------------------------
# Synthetic & real sample test helpers
# ---------------------------------------------------------------------------

def _make_png_bytes(width: int = 128, height: int = 96, color: tuple[int, int, int] = (20, 140, 130)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def _make_spatial_pattern_png(width: int = 200, height: int = 150) -> tuple[bytes, Image.Image]:
    """Build an RGB PNG where every pixel encodes coordinates for strict crop parity."""
    im = Image.new("RGB", (width, height))
    px = im.load()
    assert px is not None
    for y in range(height):
        for x in range(width):
            px[x, y] = (x % 256, y % 256, (x * 3 + y * 7) % 256)
    buf = BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue(), im


def _make_exif_gps_rotated_jpeg(width: int = 160, height: int = 100) -> bytes:
    """Create a JPEG (top half red, bottom half blue) with EXIF Orientation=6 and fake GPS IFD."""
    im = Image.new("RGB", (width, height))
    px = im.load()
    assert px is not None
    for y in range(height):
        color = (220, 30, 30) if y < height // 2 else (30, 60, 220)
        for x in range(width):
            px[x, y] = color

    exif = Image.Exif()
    exif[274] = 6  # Orientation: Rotate 90 CW -> oriented 100x160 (left=blue, right=red)
    exif[271] = "FakeCameraMake"
    exif[272] = "FakeCameraModel"
    # GPSInfo IFD (tag 34853)
    exif[34853] = {
        1: "N",
        2: (IFDRational(10, 1), IFDRational(19, 1), IFDRational(30, 1)),
        3: "E",
        4: (IFDRational(72, 1), IFDRational(52, 1), IFDRational(30, 1)),
    }
    buf = BytesIO()
    im.save(buf, format="JPEG", quality=95, exif=exif.tobytes())
    return buf.getvalue()


def _make_apng_bytes() -> bytes:
    buf = BytesIO()
    f0 = Image.new("RGB", (96, 96), (255, 0, 0))
    f1 = Image.new("RGB", (96, 96), (0, 255, 0))
    f0.save(buf, format="PNG", save_all=True, append_images=[f1], duration=100)
    return buf.getvalue()


def _load_d1_samples() -> tuple[Path, Path]:
    with MANIFEST_PATH.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    healthy = next(r for r in rows if r["expected_label"] == "CORAL")
    bleached = next(r for r in rows if r["expected_label"] == "CORAL_BL")
    return REPO_ROOT / healthy["image_path"], REPO_ROOT / bleached["image_path"]


def _isolated_client(
    tmp_path: Path,
    *,
    skip_model_load: bool = True,
    model_id: str = M1_MODEL_ID,
    model_revision: str = M1_REVISION,
    hf_home: Path = HF_CACHE_DIR,
    model_offline: bool = True,
) -> Iterator[tuple[TestClient, Settings, Path]]:
    prev_hf_home = os.environ.get("HF_HOME")
    prev_hf_offline = os.environ.get("HF_HUB_OFFLINE")

    data_dir = tmp_path / "artifacts"
    data_dir.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "blackbox.sqlite3"
    db_url = f"sqlite+pysqlite:///{db_path}"

    settings = Settings(
        app_env="test",
        database_url=db_url,
        data_dir=data_dir,
        hf_home=hf_home,
        model_device="cpu",
        health_model_id=model_id,
        health_model_revision=model_revision,
        model_offline=model_offline,
        skip_model_load=skip_model_load,
        jwt_secret=SecretStr(TEST_JWT_SECRET),
    )
    configure_db(db_url)
    Base.metadata.create_all(bind=get_engine())
    try:
        app = create_app(settings_override=settings, load_model_on_startup=True)
        with TestClient(app) as client:
            authenticate_client(client, email="blackbox@example.org")
            yield client, settings, db_path
    finally:
        get_engine().dispose()
        if prev_hf_home is None:
            os.environ.pop("HF_HOME", None)
        else:
            os.environ["HF_HOME"] = prev_hf_home
        if prev_hf_offline is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = prev_hf_offline


@pytest.fixture()
def isolated_no_model(tmp_path: Path) -> Iterator[tuple[TestClient, Settings, Path]]:
    yield from _isolated_client(tmp_path, skip_model_load=True)


@pytest.fixture(scope="module")
def real_m1_env(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[TestClient, Settings, Path]]:
    if not M1_CACHE_DIR.is_dir() or not MANIFEST_PATH.is_file():
        pytest.skip("Local cached M1 weights or D1 sample manifest not present")
    tmp_path = tmp_path_factory.mktemp("real_m1_blackbox")
    yield from _isolated_client(
        tmp_path,
        skip_model_load=False,
        model_id=M1_MODEL_ID,
        model_revision=M1_REVISION,
        hf_home=HF_CACHE_DIR,
        model_offline=True,
    )


# ---------------------------------------------------------------------------
# T01 / T20: Startup, Health Contract & Degraded Model Readiness
# ---------------------------------------------------------------------------

def test_t01_t20_startup_degraded_missing_or_corrupt_model_cache(tmp_path: Path) -> None:
    # 1. Subprocess isolation ensures huggingface_hub sees empty/corrupt HF_HOME at import time.
    empty_hf = tmp_path / "empty_hf"
    empty_hf.mkdir()
    corrupt_hf = tmp_path / "corrupt_hf"
    snap_dir = (
        corrupt_hf
        / "hub"
        / "models--NMFS-OSI--noaa-esd-coral-bleaching-vit-classifier-v1"
        / "snapshots"
        / M1_REVISION
    )
    snap_dir.mkdir(parents=True)
    refs_dir = snap_dir.parents[1] / "refs"
    refs_dir.mkdir(parents=True)
    (refs_dir / "main").write_text(M1_REVISION, encoding="utf-8")
    (snap_dir / "config.json").write_text("{corrupt-json", encoding="utf-8")
    (snap_dir / "preprocessor_config.json").write_text("{corrupt-json", encoding="utf-8")
    (snap_dir / "model.safetensors").write_bytes(b"not-safetensors")

    png_bytes = _make_png_bytes(128, 128)
    probe_script = """
import json, pathlib, sys
from fastapi.testclient import TestClient
sys.path.insert(0, sys.argv[1])
from pydantic import SecretStr
from app.config import Settings
from app.db import Base, configure_db, get_engine
from app.main import create_app

root = pathlib.Path(sys.argv[2])
hf_dir = pathlib.Path(sys.argv[3])
png_path = pathlib.Path(sys.argv[4])
data_dir = root / "artifacts"
data_dir.mkdir(parents=True, exist_ok=True)
db_url = f"sqlite+pysqlite:///{root / 'db.sqlite3'}"
settings = Settings(
    app_env="test",
    database_url=db_url,
    data_dir=data_dir,
    hf_home=hf_dir,
    model_device="cpu",
    model_offline=True,
    skip_model_load=False,
    jwt_secret=SecretStr("reefguard-test-jwt-secret-key-minimum-32-bytes-0123456789"),
)
configure_db(db_url)
Base.metadata.create_all(bind=get_engine())
app = create_app(settings_override=settings, load_model_on_startup=True)
try:
    with TestClient(app) as client:
        h = client.get("/api/v1/health")
        reg = client.post("/api/v1/auth/register", json={"email": "probe@example.org", "fullName": "Probe", "password": "ProbePassword123!"})
        client.headers.update({"Authorization": f"Bearer {reg.json()['accessToken']}"})
        up = client.post("/api/v1/uploads", files={"image": ("c.png", png_path.read_bytes(), "image/png")})
        up_id = up.json()["uploadId"]
        s = client.post(
            "/api/v1/surveys",
            headers={"Idempotency-Key": "degraded-1"},
            json={
                "uploadId": up_id,
                "roi": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0},
                "roiMethod": "manual",
                "hardCoralConfirmed": True,
                "imageOrigin": {"provenance": "unknown"},
                "environmentRegionId": "lakshadweep",
                "pairingConfirmed": False,
                "notes": "",
            },
        )
        lst = client.get("/api/v1/surveys")
        print(json.dumps({
            "health_status": h.status_code,
            "health": h.json(),
            "upload_status": up.status_code,
            "survey_status": s.status_code,
            "survey_text": s.text,
            "survey_body": s.json(),
            "list_total": lst.json()["total"],
        }))
finally:
    get_engine().dispose()
"""
    png_file = tmp_path / "sample.png"
    png_file.write_bytes(png_bytes)

    for label, hf_dir in [("empty", empty_hf), ("corrupt", corrupt_hf)]:
        work_dir = tmp_path / f"run_{label}"
        work_dir.mkdir()
        proc = subprocess.run(
            [sys.executable, "-c", probe_script, str(BACKEND_DIR), str(work_dir), str(hf_dir), str(png_file)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert proc.returncode == 0, f"{label} startup crashed: {proc.stderr}"
        out = json.loads(proc.stdout.strip().splitlines()[-1])

        assert out["health_status"] == 200
        assert_matches_openapi(out["health"], "HealthResponse")
        assert out["health"]["status"] == "degraded"
        assert out["health"]["db"]["status"] == "ok"
        assert out["health"]["model"]["status"] in ("unavailable", "failed")
        assert out["health"]["model"]["errorCode"]

        assert out["upload_status"] == 201
        assert out["survey_status"] == 503
        assert "Traceback" not in out["survey_text"]
        assert_matches_openapi(out["survey_body"], "ErrorEnvelope")
        assert out["survey_body"]["error"]["code"]
        assert out["survey_body"]["error"]["message"]
        assert out["survey_body"]["error"]["requestId"]
        assert out["list_total"] == 0

    # 2. Also verify in-process degraded error handling (missing survey -> 404, malformed JSON -> 422).
    for client, _, _ in _isolated_client(tmp_path / "inproc", skip_model_load=True):
        r_404 = client.get(f"/api/v1/surveys/{uuid.uuid4()}")
        err_404 = assert_error_envelope(r_404, 404)
        assert err_404["code"]

        r_bad_json = client.post(
            "/api/v1/surveys",
            headers={"Idempotency-Key": "k-bad", "Content-Type": "application/json"},
            content=b"{not-valid-json",
        )
        assert_error_envelope(r_bad_json, (400, 422))


# ---------------------------------------------------------------------------
# T02: Valid Upload + EXIF Orientation + GPS/Metadata Stripping
# ---------------------------------------------------------------------------

def test_t02_valid_upload_exif_orientation_and_gps_stripping(
    isolated_no_model: tuple[TestClient, Settings, Path],
) -> None:
    client, settings, _ = isolated_no_model
    raw_jpeg = _make_exif_gps_rotated_jpeg(width=160, height=100)
    raw_exif = Image.open(BytesIO(raw_jpeg)).getexif()
    assert raw_exif.get(274) == 6
    assert len(raw_exif.get_ifd(34853)) > 0
    expected_sha = hashlib.sha256(raw_jpeg).hexdigest()

    resp = client.post(
        "/api/v1/uploads",
        files={"image": ("reef_photo.jpg", raw_jpeg, "image/jpeg")},
    )
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert_matches_openapi(body, "UploadResponse")
    assert body["width"] == 100
    assert body["height"] == 160
    assert body["originalSha256"] == expected_sha
    assert body["contentType"] == "image/png"
    assert body["previewUrl"].startswith("/api/v1/artifacts/")

    art = client.get(body["previewUrl"])
    assert art.status_code == 200
    assert art.headers.get("x-content-type-options") == "nosniff"
    assert b"FakeCameraMake" not in art.content
    assert b"FakeCameraModel" not in art.content

    saved = Image.open(BytesIO(art.content))
    assert saved.size == (100, 160)
    assert len(saved.getexif()) == 0
    assert len(saved.getexif().get_ifd(34853)) == 0
    assert "exif" not in saved.info

    # Verify actual 90-degree CW rotation of pixel content:
    # Original top half (y<50) was red -> now on the right half (x >= 50).
    # Original bottom half (y>=50) was blue -> now on the left half (x < 50).
    left_px = saved.getpixel((15, 80))
    right_px = saved.getpixel((85, 80))
    assert left_px[2] > 180 and left_px[0] < 80, f"Expected blue on left after 90 CW, got {left_px}"
    assert right_px[0] > 180 and right_px[2] < 80, f"Expected red on right after 90 CW, got {right_px}"

    # Verify stored artifact resides inside DATA_DIR
    stored_files = [p for p in settings.data_dir.rglob("*") if p.is_file()]
    assert len(stored_files) == 1
    assert stored_files[0].resolve().is_relative_to(settings.data_dir.resolve())


# ---------------------------------------------------------------------------
# T03: Invalid Upload Rejection & Artifact Traversal Safety
# ---------------------------------------------------------------------------

def test_t03_invalid_upload_rejection_and_artifact_safety(
    isolated_no_model: tuple[TestClient, Settings, Path],
    tmp_path: Path,
) -> None:
    client, settings, _ = isolated_no_model

    # 1. Text renamed .jpg -> 415
    r_txt = client.post(
        "/api/v1/uploads",
        files={"image": ("fake.jpg", b"plain text pretending to be jpeg", "image/jpeg")},
    )
    assert_error_envelope(r_txt, 415)

    # 2. Corrupt PNG bytes -> 400 or 415
    valid_png = _make_png_bytes(100, 100)
    corrupt_png = valid_png[: len(valid_png) // 2]
    r_corrupt = client.post(
        "/api/v1/uploads",
        files={"image": ("broken.png", corrupt_png, "image/png")},
    )
    assert_error_envelope(r_corrupt, (400, 415))

    # 3. Animated 2-frame PNG -> 415
    r_apng = client.post(
        "/api/v1/uploads",
        files={"image": ("anim.png", _make_apng_bytes(), "image/png")},
    )
    assert_error_envelope(r_apng, 415)

    # 4. Oversized stream > MAX_UPLOAD_MB (10 MiB) -> 413
    oversized = b"\x89PNG\r\n\x1a\n" + b"0" * (settings.max_upload_bytes + 512)
    r_big = client.post(
        "/api/v1/uploads",
        files={"image": ("huge.png", oversized, "image/png")},
    )
    assert_error_envelope(r_big, 413)

    # 5. Decompression bomb / > 16 MP (4500 x 4500 = 20.25 MP, small compressed bytes) -> 413
    bomb_png = _make_png_bytes(4500, 4500, color=(10, 20, 30))
    assert len(bomb_png) < settings.max_upload_bytes
    r_bomb = client.post(
        "/api/v1/uploads",
        files={"image": ("bomb.png", bomb_png, "image/png")},
    )
    assert_error_envelope(r_bomb, 413)

    # 6. Below 64x64 minimum dimensions -> 422
    for w, h in [(63, 100), (100, 63), (32, 32)]:
        r_small = client.post(
            "/api/v1/uploads",
            files={"image": ("tiny.png", _make_png_bytes(w, h), "image/png")},
        )
        assert_error_envelope(r_small, 422)

    # 7. Path traversal filename -> never writes outside DATA_DIR
    before_parent = {p.resolve() for p in tmp_path.rglob("*")}
    r_trav = client.post(
        "/api/v1/uploads",
        files={"image": ("../../etc/passwd.jpg", _make_png_bytes(96, 96), "image/jpeg")},
    )
    assert r_trav.status_code in (201, 400, 415, 422)
    after_parent = {p.resolve() for p in tmp_path.rglob("*")}
    new_paths = after_parent - before_parent
    for p in new_paths:
        assert p.is_relative_to(settings.data_dir.resolve()), f"File created outside DATA_DIR: {p}"
        assert "passwd" not in p.name

    # 8. Invalid artifact IDs & traversal attempts -> safe 404/422 with ErrorEnvelope
    assert_error_envelope(client.get("/api/v1/artifacts/not-a-uuid"), 422)
    assert_error_envelope(client.get("/api/v1/artifacts/../../etc/passwd"), (404, 422))
    assert_error_envelope(client.get(f"/api/v1/artifacts/{uuid.uuid4()}"), 404)


# ---------------------------------------------------------------------------
# T04: Normalized ROI Bounds & Pixel Parity
# ---------------------------------------------------------------------------

def test_t04_normalized_roi_bounds_and_pixel_parity(
    real_m1_env: tuple[TestClient, Settings, Path],
) -> None:
    client, _, _ = real_m1_env
    w_img, h_img = 200, 150
    png_bytes, orig_img = _make_spatial_pattern_png(w_img, h_img)

    up = client.post(
        "/api/v1/uploads",
        files={"image": ("pattern.png", png_bytes, "image/png")},
    )
    assert up.status_code == 201
    upload_id = up.json()["uploadId"]

    def _base(roi: dict[str, float]) -> dict[str, Any]:
        return {
            "uploadId": upload_id,
            "roi": roi,
            "roiMethod": "manual",
            "hardCoralConfirmed": True,
            "imageOrigin": {"provenance": "unknown"},
            "environmentRegionId": None,
            "pairingConfirmed": False,
            "notes": "",
        }

    # Invalid ROIs -> 422
    invalid_rois = [
        {"x": -0.1, "y": 0.1, "w": 0.5, "h": 0.5},
        {"x": 0.1, "y": -0.05, "w": 0.5, "h": 0.5},
        {"x": 0.1, "y": 0.1, "w": 0.0, "h": 0.5},
        {"x": 0.1, "y": 0.1, "w": 0.5, "h": 0.0},
        {"x": 0.6, "y": 0.1, "w": 0.5, "h": 0.5},   # x + w > 1.0
        {"x": 0.1, "y": 0.7, "w": 0.5, "h": 0.4},   # y + h > 1.0
        {"x": 0.1, "y": 0.1, "w": 0.25, "h": 0.35}, # 50x53 px < 64x64
    ]
    for idx, bad_roi in enumerate(invalid_rois):
        r = client.post(
            "/api/v1/surveys",
            headers={"Idempotency-Key": f"t04-bad-{idx}-{uuid.uuid4()}"},
            json=_base(bad_roi),
        )
        assert_error_envelope(r, 422)

    # Valid fractional ROI -> exact floor/ceil pixel crop parity
    roi = {"x": 0.13, "y": 0.21, "w": 0.45, "h": 0.53}
    x0 = math.floor(roi["x"] * w_img)
    y0 = math.floor(roi["y"] * h_img)
    x1 = min(w_img, math.ceil((roi["x"] + roi["w"]) * w_img))
    y1 = min(h_img, math.ceil((roi["y"] + roi["h"]) * h_img))
    expected_crop = orig_img.crop((x0, y0, x1, y1))

    s_resp = client.post(
        "/api/v1/surveys",
        headers={"Idempotency-Key": f"t04-valid-{uuid.uuid4()}"},
        json=_base(roi),
    )
    assert s_resp.status_code == 201, s_resp.text
    s_body = s_resp.json()
    assert_matches_openapi(s_body, "SurveyRecord")

    crop_art = client.get(s_body["image"]["cropUrl"])
    assert crop_art.status_code == 200
    assert crop_art.headers.get("x-content-type-options") == "nosniff"
    actual_crop = Image.open(BytesIO(crop_art.content)).convert("RGB")
    assert actual_crop.size == (x1 - x0, y1 - y0)
    assert list(actual_crop.getdata()) == list(expected_crop.getdata())


# ---------------------------------------------------------------------------
# T05 / T06 / T07 / T08: Real M1 Inference, Guardrails, Repeatability, Idempotency
# ---------------------------------------------------------------------------

def test_t05_t06_t07_t08_real_m1_inference_guardrails_and_idempotency(
    real_m1_env: tuple[TestClient, Settings, Path],
) -> None:
    client, _, _ = real_m1_env

    # T05: Health reports ready M1 model with pinned 40-char revision
    health_resp = client.get("/api/v1/health")
    assert health_resp.status_code == 200
    health = health_resp.json()
    assert_matches_openapi(health, "HealthResponse")
    assert health["status"] == "ok"
    assert health["db"]["status"] == "ok"
    assert health["model"]["status"] == "ready"
    assert health["model"]["modelId"] == M1_MODEL_ID
    assert SHA40_RE.fullmatch(health["model"]["revision"])

    healthy_path, bleached_path = _load_d1_samples()
    up_h = client.post(
        "/api/v1/uploads",
        files={"image": (healthy_path.name, healthy_path.read_bytes(), "image/png")},
    )
    up_b = client.post(
        "/api/v1/uploads",
        files={"image": (bleached_path.name, bleached_path.read_bytes(), "image/png")},
    )
    assert up_h.status_code == 201 and up_b.status_code == 201
    up_h_id = up_h.json()["uploadId"]
    up_b_id = up_b.json()["uploadId"]

    # T07 guardrail: hardCoralConfirmed=false rejected with 422; missing Idempotency-Key -> 400
    base_h = {
        "uploadId": up_h_id,
        "roi": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0},
        "roiMethod": "manual",
        "hardCoralConfirmed": True,
        "imageOrigin": {"provenance": "unknown"},
        "environmentRegionId": None,
        "pairingConfirmed": False,
        "notes": "T06 healthy sample",
    }
    assert_error_envelope(client.post("/api/v1/surveys", json=base_h), 400)
    assert_error_envelope(
        client.post(
            "/api/v1/surveys",
            headers={"Idempotency-Key": f"t07-unconf-{uuid.uuid4()}"},
            json={**base_h, "hardCoralConfirmed": False},
        ),
        422,
    )

    # T06: Run inference on two real D1 samples (CORAL + CORAL_BL)
    idem_h = f"t06-h-{uuid.uuid4()}"
    r_h = client.post("/api/v1/surveys", headers={"Idempotency-Key": idem_h}, json=base_h)
    assert r_h.status_code == 201, r_h.text
    s_h = r_h.json()
    assert_matches_openapi(s_h, "SurveyRecord")

    base_b = {
        **base_h,
        "uploadId": up_b_id,
        "notes": "T06 bleached sample",
    }
    r_b = client.post(
        "/api/v1/surveys",
        headers={"Idempotency-Key": f"t06-b-{uuid.uuid4()}"},
        json=base_b,
    )
    assert r_b.status_code == 201, r_b.text
    s_b = r_b.json()
    assert_matches_openapi(s_b, "SurveyRecord")

    for rec in (s_h, s_b):
        hr = rec["health"]
        assert hr is not None
        assert hr["status"] == "complete"
        assert hr["rawLabel"] in ("CORAL", "CORAL_BL")
        assert hr["displayLabel"] in ("Healthy hard coral", "Bleached hard coral")
        assert hr["modelId"] == M1_MODEL_ID
        assert SHA40_RE.fullmatch(hr["revision"])
        assert set(hr["scores"].keys()) == {"CORAL", "CORAL_BL"}
        assert all(isinstance(v, float) and math.isfinite(v) and 0.0 <= v <= 1.0 for v in hr["scores"].values())
        assert abs(sum(hr["scores"].values()) - 1.0) < 1e-4
        assert hr["elapsedMs"] is not None and hr["elapsedMs"] >= 0.0

    # T08: Repeat identical crop -> consistent scores within 1e-5
    r_h_repeat = client.post(
        "/api/v1/surveys",
        headers={"Idempotency-Key": f"t08-repeat-{uuid.uuid4()}"},
        json=base_h,
    )
    assert r_h_repeat.status_code == 201
    s_h_repeat = r_h_repeat.json()
    assert s_h_repeat["id"] != s_h["id"]
    for cls_name in ("CORAL", "CORAL_BL"):
        diff = abs(s_h_repeat["health"]["scores"][cls_name] - s_h["health"]["scores"][cls_name])
        assert diff <= 1e-5, f"Repeatability drift for {cls_name}: {diff}"

    # Idempotency replay -> 200 with exact same survey ID, no duplicate created
    r_replay = client.post("/api/v1/surveys", headers={"Idempotency-Key": idem_h}, json=base_h)
    assert r_replay.status_code == 200
    assert r_replay.json()["id"] == s_h["id"]
    assert r_replay.json()["health"]["scores"] == s_h["health"]["scores"]

    # Idempotency conflict -> 409
    r_conflict = client.post(
        "/api/v1/surveys",
        headers={"Idempotency-Key": idem_h},
        json={**base_h, "notes": "conflicting payload"},
    )
    assert_error_envelope(r_conflict, 409)

    # T07: Low-confidence (< 0.70) explicit synthetic fixture sets reviewRequired=True
    low_conf_png = _make_png_bytes(128, 128, color=(128, 128, 128))
    up_low = client.post(
        "/api/v1/uploads",
        files={"image": ("fixture_low_conf.png", low_conf_png, "image/png")},
    )
    assert up_low.status_code == 201
    r_low = client.post(
        "/api/v1/surveys",
        headers={"Idempotency-Key": f"t07-low-{uuid.uuid4()}"},
        json={
            "uploadId": up_low.json()["uploadId"],
            "roi": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0},
            "roiMethod": "manual",
            "hardCoralConfirmed": True,
            "imageOrigin": {"provenance": "unknown"},
            "environmentRegionId": None,
            "pairingConfirmed": False,
            "notes": "Low-confidence tagged test fixture",
        },
    )
    assert r_low.status_code == 201, r_low.text
    s_low = r_low.json()
    assert max(s_low["health"]["scores"].values()) < 0.70
    assert s_low["health"]["reviewRequired"] is True
    assert any("review" in w.lower() for w in s_low["health"]["warnings"])


# ---------------------------------------------------------------------------
# T10 / T11 / T12 / T13: NOAA Schema Drift, Offline Cache, Missing Cache, as_of
# ---------------------------------------------------------------------------

class _FakeHttpResp:
    def __init__(self, url: str, body: bytes, content_type: str = "text/plain; charset=utf-8") -> None:
        self._url = url
        self._body = body
        self.headers = {"Content-Type": content_type}

    def geturl(self) -> str:
        return self._url

    def read(self, n: int = -1) -> bytes:
        return self._body if n < 0 else self._body[:n]

    def __enter__(self) -> _FakeHttpResp:
        return self

    def __exit__(self, *args: Any) -> None:
        return None


def test_t10_t11_t12_t13_noaa_schema_drift_offline_cache_missing_and_as_of(
    isolated_no_model: tuple[TestClient, Settings, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _, db_path = isolated_no_model

    # T12: Missing cache + offline GET /climate -> status='unavailable', latest=None, rows=[], zero outbound calls
    calls: list[str] = []

    def _forbid_network(self, req, *args, **kwargs):
        calls.append(req.full_url)
        raise urllib.error.URLError("Network disabled")

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", _forbid_network)

    r_missing = client.get("/api/v1/regions/lakshadweep/climate")
    assert r_missing.status_code == 200
    c_missing = r_missing.json()
    assert_matches_openapi(c_missing, "ClimateResult")
    assert c_missing["status"] == "unavailable"
    assert c_missing["latest"] is None
    assert c_missing["rows"] == []
    assert calls == []

    # Prepare tagged synthetic NOAA virtual station text with:
    # - First Valid DHW Date / First Valid BAA Date (NOAA YYYY DD MM format)
    # - Sentinel fill values (-99.9, 999.0)
    # - Date gap (d1, d2, d3, skip d4, d5)
    today = dt.datetime.now(dt.timezone.utc).date()
    d1 = today - dt.timedelta(days=10)
    d2 = today - dt.timedelta(days=7)
    d3 = today - dt.timedelta(days=5)
    d5 = today - dt.timedelta(days=2)

    valid_noaa_txt = (
        "Name:\nLakshadweep, India\n"
        "Polygon Middle Longitude:\n72.8750\n"
        "Polygon Middle Latitude:\n10.3250\n"
        f"First Valid DHW Date:\n{d2.year} {d2.day:02d} {d2.month:02d}\n"
        f"First Valid BAA Date:\n{d3.year} {d3.day:02d} {d3.month:02d}\n"
        "YYYY MM DD SST_MIN SST_MAX SST@90th_HS SSTA@90th_HS 90th_HS>0 DHW_from_90th_HS>1 BAA_7day_max\n"
        f"{d1.year} {d1.month:02d} {d1.day:02d} 28.0 29.0 28.5 0.1 0.0 0.0 0\n"
        f"{d2.year} {d2.month:02d} {d2.day:02d} 28.5 29.5 -99.9 0.4 0.2 1.5 2\n"
        f"{d3.year} {d3.month:02d} {d3.day:02d} 29.0 30.2 29.8 1.1 999.0 3.2 2\n"
        f"{d5.year} {d5.month:02d} {d5.day:02d} 29.4 30.8 30.3 1.4 0.7 4.1 3\n"
    ).encode("utf-8")
    valid_sha = hashlib.sha256(valid_noaa_txt).hexdigest()

    def _serve_valid(self, req, *args, **kwargs):
        return _FakeHttpResp(req.full_url, valid_noaa_txt)

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", _serve_valid)
    r_live = client.post("/api/v1/regions/lakshadweep/refresh")
    assert r_live.status_code == 200, r_live.text
    c_live = r_live.json()
    assert_matches_openapi(c_live, "ClimateResult")
    assert c_live["status"] == "live"
    assert c_live["rawSha256"] == valid_sha
    assert c_live["observationDate"] == d5.isoformat()
    assert c_live["latest"]["alert_code"] == 3
    assert c_live["latestAlertLabel"] == "Bleaching Alert Level 1"
    assert c_live["marker"] == {"lat": pytest.approx(10.325), "lon": pytest.approx(72.875)}

    rows_by_date = {row["date"]: row for row in c_live["rows"]}
    assert list(rows_by_date.keys()) == [d1.isoformat(), d2.isoformat(), d3.isoformat(), d5.isoformat()]
    # Pre-first-valid dates -> null (never 0)
    assert rows_by_date[d1.isoformat()]["dhw_c_weeks"] is None
    assert rows_by_date[d1.isoformat()]["alert_code"] is None
    assert rows_by_date[d2.isoformat()]["dhw_c_weeks"] == pytest.approx(1.5)
    assert rows_by_date[d2.isoformat()]["alert_code"] is None
    # Sentinel values (-99.9, 999.0) -> null (never 0)
    assert rows_by_date[d2.isoformat()]["sst_c"] is None
    assert rows_by_date[d3.isoformat()]["hotspot_c"] is None

    # T10: Schema drift (unknown header, duplicate date, malformed row, HTML page) fails closed & retains valid snapshot
    bad_payloads = [
        (valid_noaa_txt.decode("utf-8").replace("SST_MIN", "UNKNOWN_COL").encode("utf-8"), "text/plain"),
        (
            valid_noaa_txt
            + f"{d5.year} {d5.month:02d} {d5.day:02d} 29.4 30.8 30.3 1.4 0.7 4.1 3\n".encode("utf-8"),
            "text/plain",
        ),
        (
            valid_noaa_txt + f"{today.year} {today.month:02d} {today.day:02d} 29.4 bad_num\n".encode("utf-8"),
            "text/plain",
        ),
        (b"<html><body>502 Bad Gateway</body></html>", "text/html"),
    ]
    for bad_bytes, ctype in bad_payloads:
        monkeypatch.setattr(
            urllib.request.OpenerDirector,
            "open",
            lambda self, req, *args, _b=bad_bytes, _c=ctype, **kwargs: _FakeHttpResp(req.full_url, _b, _c),
        )
        r_bad = client.post("/api/v1/regions/lakshadweep/refresh")
        assert r_bad.status_code == 200
        c_bad = r_bad.json()
        assert_matches_openapi(c_bad, "ClimateResult")
        assert c_bad["rawSha256"] == valid_sha
        assert c_bad["observationDate"] == d5.isoformat()
        assert len(c_bad["rows"]) == 4
        assert any("failed" in w.lower() or "cache" in w.lower() for w in c_bad["warnings"])

    # T11: Offline GET /climate returns 'cached' with zero outbound network calls
    calls.clear()
    monkeypatch.setattr(urllib.request.OpenerDirector, "open", _forbid_network)
    r_cached = client.get("/api/v1/regions/lakshadweep/climate")
    assert r_cached.status_code == 200
    assert r_cached.json()["status"] == "cached"
    assert r_cached.json()["rawSha256"] == valid_sha
    assert calls == []

    # T13: as_of boundaries (future -> 422; historical -> <= as_of with zero future leakage; pre-earliest -> empty)
    future_date = (today + dt.timedelta(days=2)).isoformat()
    r_fut = client.get(f"/api/v1/regions/lakshadweep/climate?as_of={future_date}")
    assert_error_envelope(r_fut, 422)

    # Gap date between d3 and d5 -> must stop at d3, never leak d5
    gap_date = (d5 - dt.timedelta(days=1)).isoformat()
    r_hist = client.get(f"/api/v1/regions/lakshadweep/climate?days=90&as_of={gap_date}")
    assert r_hist.status_code == 200
    c_hist = r_hist.json()
    assert c_hist["observationDate"] == d3.isoformat()
    assert c_hist["latest"]["date"] == d3.isoformat()
    assert all(row["date"] <= gap_date for row in c_hist["rows"])
    assert [row["date"] for row in c_hist["rows"]] == [d1.isoformat(), d2.isoformat(), d3.isoformat()]

    too_early = (d1 - dt.timedelta(days=5)).isoformat()
    r_early = client.get(f"/api/v1/regions/lakshadweep/climate?as_of={too_early}")
    assert r_early.status_code == 200
    assert r_early.json()["latest"] is None
    assert r_early.json()["rows"] == []
    assert r_early.json()["observationDate"] is None

    # T11 stale cache (>6h TTL) + offline refresh -> 'cached_stale' retaining snapshot
    old_fetched_at = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=8)).isoformat()
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE climate_snapshots SET fetched_at = ? WHERE region_id = ?",
            (old_fetched_at, "lakshadweep"),
        )
        conn.commit()

    r_stale_get = client.get("/api/v1/regions/lakshadweep/climate")
    assert r_stale_get.status_code == 200
    assert r_stale_get.json()["status"] == "cached_stale"

    r_stale_refresh = client.post("/api/v1/regions/lakshadweep/refresh")
    assert r_stale_refresh.status_code == 200
    c_stale = r_stale_refresh.json()
    assert c_stale["status"] == "cached_stale"
    assert c_stale["rawSha256"] == valid_sha
    assert c_stale["observationDate"] == d5.isoformat()


# ---------------------------------------------------------------------------
# T14 / T15 / T16: Provenance, Pinned Snapshot Immutability, Partial Survey
# ---------------------------------------------------------------------------

def test_t14_t15_t16_provenance_snapshot_immutability_and_partial_survey(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not M1_CACHE_DIR.is_dir() or not MANIFEST_PATH.is_file():
        pytest.skip("Local cached M1 weights or D1 sample manifest not present")

    healthy_path, _ = _load_d1_samples()
    today = dt.datetime.now(dt.timezone.utc).date()
    d_old = today - dt.timedelta(days=3)
    d_new = today - dt.timedelta(days=1)

    snap_old_txt = (
        "Name:\nLakshadweep, India\n"
        "Polygon Middle Longitude:\n72.8750\n"
        "Polygon Middle Latitude:\n10.3250\n"
        "YYYY MM DD SST_MIN SST_MAX SST@90th_HS SSTA@90th_HS 90th_HS>0 DHW_from_90th_HS>1 BAA_7day_max\n"
        f"{d_old.year} {d_old.month:02d} {d_old.day:02d} 28.4 29.4 28.9 0.5 0.1 0.5 1\n"
    ).encode("utf-8")
    snap_old_sha = hashlib.sha256(snap_old_txt).hexdigest()

    partial_id = ""
    unpaired_id = ""
    paired_id = ""
    db_path = tmp_path / "blackbox.sqlite3"

    # Phase 1: create partial survey (uncached region) and complete surveys (cached snapshot A)
    for client, settings, _ in _isolated_client(
        tmp_path,
        skip_model_load=False,
        model_id=M1_MODEL_ID,
        model_revision=M1_REVISION,
        hf_home=HF_CACHE_DIR,
        model_offline=True,
    ):
        up = client.post(
            "/api/v1/uploads",
            files={"image": (healthy_path.name, healthy_path.read_bytes(), "image/png")},
        )
        assert up.status_code == 201
        upload_id = up.json()["uploadId"]

        # T16: Uncached region ('gulf_of_mannar') -> status='partial', climate.status='unavailable'
        r_partial = client.post(
            "/api/v1/surveys",
            headers={"Idempotency-Key": f"t16-{uuid.uuid4()}"},
            json={
                "uploadId": upload_id,
                "roi": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0},
                "roiMethod": "manual",
                "hardCoralConfirmed": True,
                "imageOrigin": {"provenance": "unknown"},
                "environmentRegionId": "gulf_of_mannar",
                "pairingConfirmed": False,
                "notes": "T16 partial",
            },
        )
        assert r_partial.status_code == 201, r_partial.text
        s_partial = r_partial.json()
        assert_matches_openapi(s_partial, "SurveyRecord")
        assert s_partial["status"] == "partial"
        assert s_partial["climate"]["status"] == "unavailable"
        assert s_partial["climate"]["latest"] is None
        assert s_partial["pairingStatus"] == "climate_unavailable"
        partial_id = s_partial["id"]

        # Seed lakshadweep via HTTP refresh (snapshot A)
        monkeypatch.setattr(
            urllib.request.OpenerDirector,
            "open",
            lambda self, req, *args, **kwargs: _FakeHttpResp(req.full_url, snap_old_txt),
        )
        r_ref = client.post("/api/v1/regions/lakshadweep/refresh")
        assert r_ref.status_code == 200
        assert r_ref.json()["rawSha256"] == snap_old_sha

        # T14: Unknown imageOrigin + cached region -> pairingStatus='unpaired' (even if pairingConfirmed=True)
        r_unpaired = client.post(
            "/api/v1/surveys",
            headers={"Idempotency-Key": f"t14-unpaired-{uuid.uuid4()}"},
            json={
                "uploadId": upload_id,
                "roi": {"x": 0.05, "y": 0.05, "w": 0.9, "h": 0.9},
                "roiMethod": "manual",
                "hardCoralConfirmed": True,
                "imageOrigin": {"provenance": "unknown"},
                "environmentRegionId": "lakshadweep",
                "pairingConfirmed": True,
                "notes": "T14 unknown provenance",
            },
        )
        assert r_unpaired.status_code == 201, r_unpaired.text
        s_unpaired = r_unpaired.json()
        assert s_unpaired["status"] == "complete"
        assert s_unpaired["pairingStatus"] == "unpaired"
        assert s_unpaired["climate"]["observationDate"] == d_old.isoformat()
        assert s_unpaired["climate"]["rawSha256"] == snap_old_sha
        unpaired_id = s_unpaired["id"]

        # Also check known provenance + pairingConfirmed=True -> pairingStatus='paired'
        r_paired = client.post(
            "/api/v1/surveys",
            headers={"Idempotency-Key": f"t14-paired-{uuid.uuid4()}"},
            json={
                "uploadId": upload_id,
                "roi": {"x": 0.05, "y": 0.05, "w": 0.9, "h": 0.9},
                "roiMethod": "manual",
                "hardCoralConfirmed": True,
                "imageOrigin": {
                    "provenance": "known",
                    "label": "Lakshadweep transect A",
                    "capturedOn": d_old.isoformat(),
                },
                "environmentRegionId": "lakshadweep",
                "environmentAsOf": d_old.isoformat(),
                "pairingConfirmed": True,
                "notes": "T14 known provenance",
            },
        )
        assert r_paired.status_code == 201, r_paired.text
        assert r_paired.json()["pairingStatus"] == "paired"
        paired_id = r_paired.json()["id"]

    # T15: Directly insert a newer climate_snapshots row + climate_rows row into SQLite DB
    # and verify across a fresh app restart that existing surveys remain pinned to snapshot A / unavailable.
    newer_raw_bytes = (
        "Name:\nLakshadweep, India\n"
        "Polygon Middle Longitude:\n72.8750\n"
        "Polygon Middle Latitude:\n10.3250\n"
        "YYYY MM DD SST_MIN SST_MAX SST@90th_HS SSTA@90th_HS 90th_HS>0 DHW_from_90th_HS>1 BAA_7day_max\n"
        f"{d_new.year} {d_new.month:02d} {d_new.day:02d} 31.0 32.5 31.8 2.9 2.1 9.4 5\n"
    ).encode("utf-8")
    newer_sha = hashlib.sha256(newer_raw_bytes).hexdigest()
    newer_art_id = uuid.uuid4()
    newer_snap_id = uuid.uuid4()
    newer_rel = f"noaa/lakshadweep/{newer_snap_id}.txt"
    newer_file = tmp_path / "artifacts" / newer_rel
    newer_file.parent.mkdir(parents=True, exist_ok=True)
    newer_file.write_bytes(newer_raw_bytes)
    now_iso = dt.datetime.now(dt.timezone.utc).isoformat()

    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "INSERT INTO artifacts (id, kind, relative_path, content_type, sha256, bytes, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                newer_art_id.hex,
                "noaa_raw",
                newer_rel,
                "text/plain; charset=utf-8",
                newer_sha,
                len(newer_raw_bytes),
                now_iso,
            ),
        )
        conn.execute(
            "INSERT INTO climate_snapshots (id, region_id, raw_sha256, fetched_at, raw_artifact_id, parser_version, latest_observation_date) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                newer_snap_id.hex,
                "lakshadweep",
                newer_sha,
                now_iso,
                newer_art_id.hex,
                "noaa-crw-v1",
                d_new.isoformat(),
            ),
        )
        conn.execute(
            "INSERT INTO climate_rows (snapshot_id, date, sst_min_c, sst_max_c, sst_c, anomaly_c, hotspot_c, dhw_c_weeks, alert_code) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (newer_snap_id.hex, d_new.isoformat(), 31.0, 32.5, 31.8, 2.9, 2.1, 9.4, 5),
        )
        conn.commit()

    # Phase 2: restart app against the same DB/data_dir and verify snapshot immutability
    for client_restarted, _, _ in _isolated_client(
        tmp_path,
        skip_model_load=True,
    ):
        # Region endpoint sees the newly inserted snapshot B
        r_region = client_restarted.get("/api/v1/regions/lakshadweep/climate")
        assert r_region.status_code == 200
        assert r_region.json()["rawSha256"] == newer_sha
        assert r_region.json()["observationDate"] == d_new.isoformat()

        # Saved surveys stay pinned to their original snapshot / unavailable state!
        s_unpaired_after = client_restarted.get(f"/api/v1/surveys/{unpaired_id}").json()
        assert_matches_openapi(s_unpaired_after, "SurveyRecord")
        assert s_unpaired_after["climate"]["rawSha256"] == snap_old_sha
        assert s_unpaired_after["climate"]["observationDate"] == d_old.isoformat()
        assert s_unpaired_after["climate"]["latest"]["alert_code"] == 1

        s_paired_after = client_restarted.get(f"/api/v1/surveys/{paired_id}").json()
        assert s_paired_after["pairingStatus"] == "paired"
        assert s_paired_after["climate"]["rawSha256"] == snap_old_sha

        s_partial_after = client_restarted.get(f"/api/v1/surveys/{partial_id}").json()
        assert s_partial_after["status"] == "partial"
        assert s_partial_after["climate"]["status"] == "unavailable"


# ---------------------------------------------------------------------------
# Disabled P1 Stubs
# ---------------------------------------------------------------------------

def test_disabled_p1_stubs_return_503_error_envelope(
    tmp_path: Path,
) -> None:
    prev_hf_home = os.environ.get("HF_HOME")
    prev_hf_offline = os.environ.get("HF_HUB_OFFLINE")
    data_dir = tmp_path / "artifacts_disabled_p1"
    data_dir.mkdir(parents=True, exist_ok=True)
    db_url = f"sqlite+pysqlite:///{tmp_path / 'disabled_p1.sqlite3'}"
    settings = Settings(
        app_env="test",
        database_url=db_url,
        data_dir=data_dir,
        hf_home=HF_CACHE_DIR,
        model_offline=True,
        skip_model_load=True,
        enable_segmentation=False,
        enable_report_export=False,
        jwt_secret=SecretStr(TEST_JWT_SECRET),
    )
    configure_db(db_url)
    Base.metadata.create_all(bind=get_engine())
    try:
        app = create_app(settings_override=settings, load_model_on_startup=True)
        with TestClient(app) as client:
            authenticate_client(client)
            up = client.post(
                "/api/v1/uploads",
                files={"image": ("stub.png", _make_png_bytes(96, 96), "image/png")},
            )
            assert up.status_code == 201
            upload_id = up.json()["uploadId"]

            r_seg = client.post(f"/api/v1/uploads/{upload_id}/segment")
            err_seg = assert_error_envelope(r_seg, 503)
            assert err_seg["code"] == "SEGMENTATION_UNAVAILABLE"

            r_pdf = client.get(f"/api/v1/surveys/{uuid.uuid4()}/report.pdf")
            err_pdf = assert_error_envelope(r_pdf, 503)
            assert err_pdf["code"] == "REPORT_EXPORT_UNAVAILABLE"
    finally:
        get_engine().dispose()
        if prev_hf_home is None:
            os.environ.pop("HF_HOME", None)
        else:
            os.environ["HF_HOME"] = prev_hf_home
        if prev_hf_offline is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = prev_hf_offline
