"""Comprehensive tests for Milestone M4: Argon2id auth, JWT sessions, RBAC, rate limits, ownership isolation, and 0004 migration."""
from __future__ import annotations

import datetime as dt
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sqlite3
import uuid

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
import jwt
import numpy as np
from PIL import Image
from pydantic import SecretStr
import pytest
from sqlalchemy import select

from app.config import Settings, reset_settings_cache
from app.db import Base, configure_db, get_engine, get_session_factory
from app.main import create_app
from app.models import Artifact, AuthSession, Survey, Upload, User
from app.services.auth import (
    PREAUTH_PLACEHOLDER_EMAIL,
    hash_password,
    normalize_and_validate_email,
    verify_password,
)
from app.services.storage import create_artifact_record
from app.services.vision import InferenceOutput
from tests.conftest import TEST_JWT_SECRET, authenticate_client, create_test_user

BACKEND_DIR = Path(__file__).resolve().parents[1]


def _make_png_bytes(width: int = 160, height: int = 120, color=(25, 135, 145)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def test_argon2id_hashing_and_input_validation() -> None:
    pw_hash = hash_password("CoralReef2026!")
    assert pw_hash.startswith("$argon2id$")
    assert verify_password(pw_hash, "CoralReef2026!") is True
    assert verify_password(pw_hash, "wrong-password") is False
    assert verify_password("!locked-preauth-migration", "anything") is False

    assert normalize_and_validate_email("  Researcher@Example.ORG ") == "researcher@example.org"

    for bad_pw in ("short7", "x" * 129, "bad\x00pass"):
        with pytest.raises(Exception) as exc_info:
            hash_password(bad_pw)
        assert getattr(exc_info.value, "code", None) == "INVALID_PASSWORD"

    for bad_email in ("not-an-email", "a\x00b@example.org", "@example.org"):
        with pytest.raises(Exception) as exc_info:
            normalize_and_validate_email(bad_email)
        assert getattr(exc_info.value, "code", None) == "INVALID_EMAIL"


def test_registration_role_escalation_blocked_and_jwt_secret_fail_closed(tmp_path: Path) -> None:
    db_url = f"sqlite+pysqlite:///{tmp_path / 'auth_misconf.sqlite3'}"
    # Missing / too-short JWT_SECRET must fail closed with 503 AUTH_MISCONFIGURED
    bad_settings = Settings(
        app_env="test",
        database_url=db_url,
        data_dir=tmp_path / "art_bad",
        skip_model_load=True,
        jwt_secret=SecretStr("too-short"),
    )
    configure_db(db_url)
    Base.metadata.create_all(bind=get_engine())
    try:
        app_bad = create_app(settings_override=bad_settings, load_model_on_startup=False)
        with TestClient(app_bad) as c_bad:
            r_reg = c_bad.post(
                "/api/v1/auth/register",
                json={
                    "email": "r1@example.org",
                    "fullName": "Researcher One",
                    "password": "ValidPassword123!",
                },
            )
            assert r_reg.status_code == 503
            assert r_reg.json()["error"]["code"] == "AUTH_MISCONFIGURED"

            r_login = c_bad.post(
                "/api/v1/auth/login",
                json={"email": "r1@example.org", "password": "ValidPassword123!"},
            )
            assert r_login.status_code == 503
            assert r_login.json()["error"]["code"] == "AUTH_MISCONFIGURED"

            r_me = c_bad.get(
                "/api/v1/auth/me",
                headers={"Authorization": "Bearer any.token.value"},
            )
            assert r_me.status_code == 503
            assert r_me.json()["error"]["code"] == "AUTH_MISCONFIGURED"
    finally:
        get_engine().dispose()

    # Valid JWT_SECRET: open registration always creates researcher and rejects client-supplied role
    db_url2 = f"sqlite+pysqlite:///{tmp_path / 'auth_reg.sqlite3'}"
    good_settings = Settings(
        app_env="test",
        database_url=db_url2,
        data_dir=tmp_path / "art_good",
        skip_model_load=True,
        jwt_secret=SecretStr(TEST_JWT_SECRET),
    )
    configure_db(db_url2)
    Base.metadata.create_all(bind=get_engine())
    try:
        app = create_app(settings_override=good_settings, load_model_on_startup=False)
        with TestClient(app) as client:
            r_esc = client.post(
                "/api/v1/auth/register",
                json={
                    "email": "attacker@example.org",
                    "fullName": "Attacker",
                    "password": "ValidPassword123!",
                    "role": "administrator",
                },
            )
            assert r_esc.status_code == 422
            assert r_esc.json()["error"]["code"] == "VALIDATION_ERROR"

            r_ok = client.post(
                "/api/v1/auth/register",
                json={
                    "email": "ResearcherA@Example.org",
                    "fullName": "Researcher A",
                    "password": "ValidPassword123!",
                },
            )
            assert r_ok.status_code == 201, r_ok.text
            body = r_ok.json()
            assert body["tokenType"] == "bearer"
            assert body["user"]["email"] == "researchera@example.org"
            assert body["user"]["role"] == "researcher"

            # Duplicate email -> 409 EMAIL_ALREADY_REGISTERED
            r_dup = client.post(
                "/api/v1/auth/register",
                json={
                    "email": "researchera@example.org",
                    "fullName": "Dup",
                    "password": "ValidPassword123!",
                },
            )
            assert r_dup.status_code == 409
            assert r_dup.json()["error"]["code"] == "EMAIL_ALREADY_REGISTERED"
    finally:
        get_engine().dispose()


def test_session_revocation_expiry_inactive_user_and_unauthenticated_guards(
    isolated_env: Settings,
) -> None:
    app = create_app(settings_override=isolated_env, load_model_on_startup=False)
    with TestClient(app) as client:
        # Health remains public; protected endpoints reject unauthenticated calls with 401
        assert client.get("/api/v1/health").status_code == 200
        for method, path in (
            ("GET", "/api/v1/auth/me"),
            ("GET", "/api/v1/capabilities"),
            ("GET", "/api/v1/regions"),
            ("GET", "/api/v1/surveys"),
            ("GET", "/api/v1/admin/users"),
            ("POST", "/api/v1/uploads"),
        ):
            r = client.request(method, path)
            assert r.status_code == 401, f"{method} {path}: {r.text}"
            assert r.json()["error"]["code"] == "UNAUTHORIZED"

        # Register + verify /auth/me
        reg = client.post(
            "/api/v1/auth/register",
            json={
                "email": "session@example.org",
                "fullName": "Session User",
                "password": "Password123!",
            },
        )
        assert reg.status_code == 201
        tok1 = reg.json()["accessToken"]
        user_id = reg.json()["user"]["id"]
        h1 = {"Authorization": f"Bearer {tok1}"}

        me = client.get("/api/v1/auth/me", headers=h1)
        assert me.status_code == 200
        assert me.json()["email"] == "session@example.org"

        # Logout revokes session immediately
        out = client.post("/api/v1/auth/logout", headers=h1)
        assert out.status_code == 200
        assert out.json() == {"ok": True}

        me_after = client.get("/api/v1/auth/me", headers=h1)
        assert me_after.status_code == 401
        assert me_after.json()["error"]["code"] == "UNAUTHORIZED"

        # Login creates a fresh session; wrong password fails 401
        bad_login = client.post(
            "/api/v1/auth/login",
            json={"email": "session@example.org", "password": "WrongPassword!"},
        )
        assert bad_login.status_code == 401
        assert bad_login.json()["error"]["code"] == "INVALID_CREDENTIALS"

        good_login = client.post(
            "/api/v1/auth/login",
            json={"email": "session@example.org", "password": "Password123!"},
        )
        assert good_login.status_code == 200
        tok2 = good_login.json()["accessToken"]
        h2 = {"Authorization": f"Bearer {tok2}"}
        assert client.get("/api/v1/auth/me", headers=h2).status_code == 200

        # Expired JWT -> 401 TOKEN_EXPIRED
        decoded = jwt.decode(tok2, TEST_JWT_SECRET, algorithms=["HS256"])
        expired_tok = jwt.encode(
            {
                **decoded,
                "iat": int((dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=2)).timestamp()),
                "exp": int((dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=1)).timestamp()),
            },
            TEST_JWT_SECRET,
            algorithm="HS256",
        )
        r_exp = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {expired_tok}"})
        assert r_exp.status_code == 401
        assert r_exp.json()["error"]["code"] == "TOKEN_EXPIRED"

        # Deactivated user -> existing token rejected 401 and new login rejected 403
        with get_session_factory()() as db:
            u = db.get(User, uuid.UUID(user_id))
            assert u is not None
            u.is_active = False
            db.commit()

        assert client.get("/api/v1/auth/me", headers=h2).status_code == 401
        r_disabled_login = client.post(
            "/api/v1/auth/login",
            json={"email": "session@example.org", "password": "Password123!"},
        )
        assert r_disabled_login.status_code == 403
        assert r_disabled_login.json()["error"]["code"] == "ACCOUNT_DISABLED"


def test_auth_sliding_window_rate_limiting(tmp_path: Path) -> None:
    db_url = f"sqlite+pysqlite:///{tmp_path / 'rate_limit.sqlite3'}"
    settings = Settings(
        app_env="test",
        database_url=db_url,
        data_dir=tmp_path / "artifacts",
        skip_model_load=True,
        jwt_secret=SecretStr(TEST_JWT_SECRET),
        auth_rate_limit_max_attempts=3,
        auth_rate_limit_window_seconds=60,
    )
    configure_db(db_url)
    Base.metadata.create_all(bind=get_engine())
    try:
        app = create_app(settings_override=settings, load_model_on_startup=False)
        with TestClient(app) as client:
            for _ in range(3):
                r = client.post(
                    "/api/v1/auth/login",
                    json={"email": "victim@example.org", "password": "WrongPassword!"},
                )
                assert r.status_code == 401
            r_limited = client.post(
                "/api/v1/auth/login",
                json={"email": "victim@example.org", "password": "WrongPassword!"},
            )
            assert r_limited.status_code == 429
            assert r_limited.json()["error"]["code"] == "RATE_LIMITED"
    finally:
        get_engine().dispose()


def test_admin_bootstrap_rbac_and_last_admin_guard(tmp_path: Path) -> None:
    db_url = f"sqlite+pysqlite:///{tmp_path / 'rbac.sqlite3'}"
    settings = Settings(
        app_env="test",
        database_url=db_url,
        data_dir=tmp_path / "artifacts",
        skip_model_load=True,
        jwt_secret=SecretStr(TEST_JWT_SECRET),
        initial_admin_email="lead-admin@example.org",
        initial_admin_password=SecretStr("AdminSecret123!"),
    )
    configure_db(db_url)
    Base.metadata.create_all(bind=get_engine())
    try:
        app = create_app(settings_override=settings, load_model_on_startup=False)
        with TestClient(app) as client:
            # 1. Login as bootstrapped initial admin
            r_admin = client.post(
                "/api/v1/auth/login",
                json={"email": "lead-admin@example.org", "password": "AdminSecret123!"},
            )
            assert r_admin.status_code == 200, r_admin.text
            admin_id = r_admin.json()["user"]["id"]
            assert r_admin.json()["user"]["role"] == "administrator"
            admin_h = {"Authorization": f"Bearer {r_admin.json()['accessToken']}"}

            # 2. Register researcher -> cannot access /admin/* (403 FORBIDDEN)
            r_res = client.post(
                "/api/v1/auth/register",
                json={
                    "email": "marine@example.org",
                    "fullName": "Marine Researcher",
                    "password": "ResearcherPass123!",
                },
            )
            assert r_res.status_code == 201
            res_id = r_res.json()["user"]["id"]
            res_h = {"Authorization": f"Bearer {r_res.json()['accessToken']}"}

            assert client.get("/api/v1/admin/users", headers=res_h).status_code == 403
            assert (
                client.patch(
                    f"/api/v1/admin/users/{res_id}/role",
                    headers=res_h,
                    json={"role": "administrator"},
                ).status_code
                == 403
            )

            # 3. Last active administrator cannot be demoted -> 409 LAST_ADMIN_REQUIRED
            r_last = client.patch(
                f"/api/v1/admin/users/{admin_id}/role",
                headers=admin_h,
                json={"role": "researcher"},
            )
            assert r_last.status_code == 409
            assert r_last.json()["error"]["code"] == "LAST_ADMIN_REQUIRED"

            # 4. Admin lists users and promotes researcher -> administrator
            r_list = client.get("/api/v1/admin/users", headers=admin_h)
            assert r_list.status_code == 200
            assert r_list.json()["total"] == 2

            r_prom = client.patch(
                f"/api/v1/admin/users/{res_id}/role",
                headers=admin_h,
                json={"role": "administrator"},
            )
            assert r_prom.status_code == 200
            assert r_prom.json()["role"] == "administrator"

            # 5. Self-demotion still blocked even with 2 active admins -> 409 SELF_DEMOTION_FORBIDDEN
            r_self = client.patch(
                f"/api/v1/admin/users/{admin_id}/role",
                headers=admin_h,
                json={"role": "researcher"},
            )
            assert r_self.status_code == 409
            assert r_self.json()["error"]["code"] == "SELF_DEMOTION_FORBIDDEN"

            # 6. Admin can demote the other admin back to researcher
            r_demote = client.patch(
                f"/api/v1/admin/users/{res_id}/role",
                headers=admin_h,
                json={"role": "researcher"},
            )
            assert r_demote.status_code == 200
            assert r_demote.json()["role"] == "researcher"
    finally:
        get_engine().dispose()


def test_cross_user_ownership_isolation_idempotency_and_admin_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_onnx = tmp_path / "coral_det.onnx"
    fake_onnx.write_bytes(b"placeholder-onnx")
    sha = hashlib.sha256(fake_onnx.read_bytes()).hexdigest()
    fake_onnx.with_suffix(".json").write_text(
        json.dumps(
            {
                "modelId": "yolo11n-coral-iso-test",
                "revision": "rev-iso",
                "classes": ["hard_coral"],
                "imgsz": 640,
                "sha256": sha,
            }
        )
    )

    db_url = f"sqlite+pysqlite:///{tmp_path / 'ownership.sqlite3'}"
    settings = Settings(
        app_env="test",
        database_url=db_url,
        data_dir=tmp_path / "artifacts",
        model_offline=True,
        skip_model_load=False,
        enable_preprocessing=True,
        enable_segmentation=True,
        enable_sam2_segmentation=True,
        enable_coral_detection=True,
        enable_species_taxonomy=True,
        enable_vit_xai=True,
        enable_report_export=True,
        detector_weights_path=fake_onnx,
        jwt_secret=SecretStr(TEST_JWT_SECRET),
        initial_admin_email="admin@example.org",
        initial_admin_password=SecretStr("AdminSecret123!"),
    )
    configure_db(db_url)
    Base.metadata.create_all(bind=get_engine())
    try:
        app = create_app(settings_override=settings, load_model_on_startup=False)

        # Stub models cleanly so all vision endpoints run deterministically offline
        vision = app.state.vision
        vision._status = "ready"
        vision._error_code = None
        vision._runtime_version = "torch-test"
        vision._model = object()
        vision._processor = object()

        async def _stub_predict(_img: Image.Image) -> InferenceOutput:
            return InferenceOutput(
                raw_label="CORAL",
                display_label="Healthy hard coral",
                scores={"CORAL": 0.92, "CORAL_BL": 0.08},
                review_required=False,
                threshold=0.70,
                model_id=vision.model_id,
                revision=vision.revision,
                device="cpu",
                preprocessing_version="vit-rgb-224-v1",
                runtime_version="torch-test",
                elapsed_ms=5.0,
                warnings=[],
            )

        monkeypatch.setattr(vision, "predict", _stub_predict)

        seg = app.state.segmentation
        seg._status = "ready"
        seg._error_code = None
        seg._model = object()
        seg._processor = object()
        seg._id2label = {0: "background", 1: "hard_coral"}
        seg._hard_coral_set = {1}
        seg._hard_coral_ids = [1]
        monkeypatch.setattr(
            seg,
            "_infer_mask_sync",
            lambda im: (np.ones((im.height, im.width), dtype=np.int32), 4.0),
        )

        sam2 = app.state.sam2
        sam2._status = "ready"
        sam2._error_code = None
        sam2._model = object()
        sam2._processor = object()
        monkeypatch.setattr(
            sam2,
            "_infer_prompt_sync",
            lambda im, _req: (np.ones((im.height, im.width), dtype=np.bool_), 0.9, 4.0),
        )

        class _FakeIO:
            def __init__(self, name: str, shape):
                self.name = name
                self.shape = shape

        class _FakeSession:
            def __init__(self, *_a, **_kw):
                pass

            def get_inputs(self):
                return [_FakeIO("images", [1, 3, 640, 640])]

            def get_outputs(self):
                return [_FakeIO("output0", [1, 5, 1])]

            def run(self, _o, _f):
                arr = np.zeros((1, 5, 1), dtype=np.float32)
                arr[0, :, 0] = [320.0, 320.0, 200.0, 180.0, 0.9]
                return [arr]

        monkeypatch.setattr("onnxruntime.InferenceSession", _FakeSession)
        app.state.coral_detector.load()
        assert app.state.coral_detector.is_ready

        taxonomy = app.state.taxonomy
        taxonomy._status = "ready"
        taxonomy._error_code = None

        async def _stub_classify_upload_roi(*, upload, request_payload):
            raise AssertionError("Cross-user call must be rejected before taxonomy inference")

        monkeypatch.setattr(taxonomy, "classify_upload_roi", _stub_classify_upload_roi)

        vit_xai = app.state.vit_xai
        vit_xai._status = "ready"
        vit_xai._error_code = None
        monkeypatch.setattr(
            vit_xai,
            "compute_attribution_sync",
            lambda _im, target_label: {
                "grid": np.ones((14, 14), dtype=np.float32),
                "grid_side": 14,
                "num_layers": 12,
                "target_class": target_label,
                "target_prob": 0.92,
                "peak_patch": {"row": 0, "col": 0},
                "elapsed_ms": 2.0,
            },
        )

        # Create a shared noaa_raw system artifact (owner_id=None)
        with get_session_factory()() as db:
            sys_art = create_artifact_record(
                db,
                data_dir=settings.data_dir,
                kind="noaa_raw",
                relative_path="noaa/shared_test.txt",
                content_type="text/plain",
                data=b"shared noaa raw",
                owner_id=None,
            )
            db.commit()
            sys_art_id = sys_art.id

        with TestClient(app) as client:
            h_a = authenticate_client(
                client, email="res_a@example.org", set_default_headers=False
            )
            h_b = authenticate_client(
                client, email="res_b@example.org", set_default_headers=False
            )
            h_admin = authenticate_client(
                client,
                email="admin@example.org",
                password="AdminSecret123!",
                role="administrator",
                set_default_headers=False,
            )

            # Researcher A creates upload + prep + seg + sam2 + det + survey (with XAI)
            up_a = client.post(
                "/api/v1/uploads",
                headers=h_a,
                files={"image": ("a.png", _make_png_bytes(160, 120), "image/png")},
            )
            assert up_a.status_code == 201
            a_up = up_a.json()
            a_up_id = a_up["uploadId"]

            prep_a = client.post(f"/api/v1/uploads/{a_up_id}/preprocess", headers=h_a, json={})
            assert prep_a.status_code == 200
            seg_a = client.post(f"/api/v1/uploads/{a_up_id}/segment", headers=h_a)
            assert seg_a.status_code == 200
            sam2_a = client.post(
                f"/api/v1/uploads/{a_up_id}/segment-sam2",
                headers=h_a,
                json={"points": [{"x": 0.5, "y": 0.5, "label": 1}]},
            )
            assert sam2_a.status_code == 200
            det_a = client.post(f"/api/v1/uploads/{a_up_id}/detect", headers=h_a, json={})
            assert det_a.status_code == 200

            surv_a = client.post(
                "/api/v1/surveys",
                headers={**h_a, "Idempotency-Key": "shared-idem-key"},
                json={
                    "uploadId": a_up_id,
                    "roi": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0},
                    "hardCoralConfirmed": True,
                    "enableXai": True,
                },
            )
            assert surv_a.status_code == 201, surv_a.text
            s_a = surv_a.json()
            s_a_id = s_a["id"]

            # Researcher B is blocked (403 FORBIDDEN) from ALL of A's resources
            for forbidden_url in (
                a_up["previewUrl"],
                prep_a.json()["previewUrl"],
                seg_a.json()["maskUrl"],
                seg_a.json()["overlayUrl"],
                sam2_a.json()["maskUrl"],
                sam2_a.json()["overlayUrl"],
                det_a.json()["overlayUrl"],
                s_a["image"]["cropUrl"],
                s_a["xai"]["heatmapUrl"],
                f"/api/v1/surveys/{s_a_id}",
                f"/api/v1/surveys/{s_a_id}/report.pdf",
            ):
                r_forb = client.get(forbidden_url, headers=h_b)
                assert r_forb.status_code == 403, f"GET {forbidden_url}: {r_forb.text}"
                assert r_forb.json()["error"]["code"] == "FORBIDDEN"

            for method, url, payload in (
                ("POST", f"/api/v1/uploads/{a_up_id}/preprocess", {}),
                ("POST", f"/api/v1/uploads/{a_up_id}/segment", None),
                (
                    "POST",
                    f"/api/v1/uploads/{a_up_id}/segment-sam2",
                    {"points": [{"x": 0.5, "y": 0.5, "label": 1}]},
                ),
                ("POST", f"/api/v1/uploads/{a_up_id}/detect", {}),
                (
                    "POST",
                    f"/api/v1/uploads/{a_up_id}/classify-taxonomy",
                    {"roi": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}, "hardCoralConfirmed": True},
                ),
            ):
                r_op = client.request(method, url, headers=h_b, json=payload)
                assert r_op.status_code == 403, f"{method} {url}: {r_op.text}"
                assert r_op.json()["error"]["code"] == "FORBIDDEN"

            # Researcher B cannot create a survey referencing A's upload
            r_hijack = client.post(
                "/api/v1/surveys",
                headers={**h_b, "Idempotency-Key": "b-hijack"},
                json={
                    "uploadId": a_up_id,
                    "roi": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0},
                    "hardCoralConfirmed": True,
                },
            )
            assert r_hijack.status_code == 403
            assert r_hijack.json()["error"]["code"] == "FORBIDDEN"

            # Researcher B's GET /surveys never leaks A's survey, and B can use the same Idempotency-Key!
            list_b0 = client.get("/api/v1/surveys", headers=h_b).json()
            assert list_b0["total"] == 0

            up_b = client.post(
                "/api/v1/uploads",
                headers=h_b,
                files={"image": ("b.png", _make_png_bytes(160, 120), "image/png")},
            )
            assert up_b.status_code == 201
            b_up_id = up_b.json()["uploadId"]

            surv_b = client.post(
                "/api/v1/surveys",
                headers={**h_b, "Idempotency-Key": "shared-idem-key"},
                json={
                    "uploadId": b_up_id,
                    "roi": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0},
                    "hardCoralConfirmed": True,
                },
            )
            assert surv_b.status_code == 201
            s_b_id = surv_b.json()["id"]
            assert s_b_id != s_a_id

            list_b1 = client.get("/api/v1/surveys", headers=h_b).json()
            assert [it["id"] for it in list_b1["items"]] == [s_b_id]

            # Researcher B cannot filter GET /surveys by another ownerId
            with get_session_factory()() as db:
                user_a = db.scalar(select(User).where(User.email == "res_a@example.org"))
                assert user_a is not None
                user_a_id = user_a.id
            r_filter_forb = client.get(f"/api/v1/surveys?ownerId={user_a_id}", headers=h_b)
            assert r_filter_forb.status_code == 403

            # Shared noaa_raw artifact is readable by any authenticated user
            assert client.get(f"/api/v1/artifacts/{sys_art_id}", headers=h_a).status_code == 200
            assert client.get(f"/api/v1/artifacts/{sys_art_id}", headers=h_b).status_code == 200

            # Administrator sees all surveys, can filter by ownerId, and can read A's survey/PDF/artifacts
            list_admin = client.get("/api/v1/surveys", headers=h_admin).json()
            assert list_admin["total"] == 2
            list_admin_a = client.get(f"/api/v1/surveys?ownerId={user_a_id}", headers=h_admin).json()
            assert [it["id"] for it in list_admin_a["items"]] == [s_a_id]
            assert client.get(f"/api/v1/surveys/{s_a_id}", headers=h_admin).status_code == 200
            assert client.get(f"/api/v1/surveys/{s_a_id}/report.pdf", headers=h_admin).status_code == 200
            assert client.get(s_a["image"]["cropUrl"], headers=h_admin).status_code == 200

            # CORS preflight exposes Authorization & PATCH without Allow-Credentials: true
            cors_r = client.options(
                "/api/v1/auth/me",
                headers={
                    "Origin": "http://localhost:5173",
                    "Access-Control-Request-Method": "PATCH",
                    "Access-Control-Request-Headers": "Authorization,Content-Type",
                },
            )
            assert cors_r.status_code == 200
            assert "authorization" in cors_r.headers.get("access-control-allow-headers", "").lower()
            assert "PATCH" in cors_r.headers.get("access-control-allow-methods", "")
            assert cors_r.headers.get("access-control-allow-credentials") is None
    finally:
        get_engine().dispose()


def test_alembic_0004_migration_preserves_preauth_records_and_reconciles_initial_admin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "mig_0004.sqlite3"
    db_url = f"sqlite+pysqlite:///{db_path}"
    monkeypatch.setenv("DATABASE_URL", db_url)
    reset_settings_cache()

    cfg = Config(str(BACKEND_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND_DIR / "alembic"))
    cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(cfg, "0003_copernicus_marine")

    data_dir = tmp_path / "artifacts"
    (data_dir / "uploads").mkdir(parents=True)
    (data_dir / "crops").mkdir(parents=True)
    png = _make_png_bytes(128, 128)
    sha = hashlib.sha256(png).hexdigest()
    up_art_id = uuid.uuid4()
    crop_art_id = uuid.uuid4()
    noaa_art_id = uuid.uuid4()
    cmems_art_id = uuid.uuid4()
    up_id = uuid.uuid4()
    survey_id = uuid.uuid4()
    analysis_id = uuid.uuid4()
    (data_dir / "uploads" / f"{up_id}.png").write_bytes(png)
    (data_dir / "crops" / f"{survey_id}.png").write_bytes(png)
    now_iso = dt.datetime.now(dt.timezone.utc).isoformat()

    with sqlite3.connect(db_path) as conn:
        for aid, kind, rel in (
            (up_art_id, "upload_preview", f"uploads/{up_id}.png"),
            (crop_art_id, "survey_crop", f"crops/{survey_id}.png"),
            (noaa_art_id, "noaa_raw", "noaa/raw.txt"),
            (cmems_art_id, "copernicus_raw", "copernicus/raw.zip"),
        ):
            conn.execute(
                "INSERT INTO artifacts (id, kind, relative_path, content_type, sha256, bytes, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (aid.hex, kind, rel, "image/png", sha, len(png), now_iso),
            )
        conn.execute(
            "INSERT INTO uploads (id, artifact_id, original_sha256, width, height, created_at, expires_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (up_id.hex, up_art_id.hex, sha, 128, 128, now_iso, now_iso),
        )
        conn.execute(
            "INSERT INTO surveys (id, upload_id, crop_artifact_id, region_id, status, image_origin, roi, pairing_confirmed, created_at, notes, idempotency_key, request_hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                survey_id.hex,
                up_id.hex,
                crop_art_id.hex,
                None,
                "complete",
                '{"provenance":"unknown"}',
                '{"x":0,"y":0,"w":1,"h":1}',
                0,
                now_iso,
                "preauth",
                "k-preauth",
                sha,
            ),
        )
        conn.execute(
            "INSERT INTO analysis_results (id, survey_id, recommendations, warnings, rule_version) VALUES (?, ?, ?, ?, ?)",
            (analysis_id.hex, survey_id.hex, "[]", "[]", "evidence-v2"),
        )
        conn.commit()

    # Upgrade WITHOUT INITIAL_ADMIN_* -> creates locked placeholder admin and assigns user rows to it
    command.upgrade(cfg, "head")

    with sqlite3.connect(db_path) as conn:
        users = conn.execute("SELECT email, role, is_active, password_hash FROM users").fetchall()
        assert users == [(PREAUTH_PLACEHOLDER_EMAIL, "administrator", 0, "!locked-preauth-migration")]
        noaa_owner = conn.execute(
            "SELECT owner_id FROM artifacts WHERE id = ?", (noaa_art_id.hex,)
        ).fetchone()[0]
        cmems_owner = conn.execute(
            "SELECT owner_id FROM artifacts WHERE id = ?", (cmems_art_id.hex,)
        ).fetchone()[0]
        assert noaa_owner is None
        assert cmems_owner is None

    # Test downgrade -> upgrade roundtrip preserves pre-auth rows
    command.downgrade(cfg, "0003_copernicus_marine")
    command.upgrade(cfg, "head")

    # Boot app WITH INITIAL_ADMIN_* -> creates real admin, reassigns placeholder rows, deletes placeholder
    configure_db(db_url)
    settings = Settings(
        app_env="test",
        database_url=db_url,
        data_dir=data_dir,
        model_offline=True,
        skip_model_load=True,
        jwt_secret=SecretStr(TEST_JWT_SECRET),
        initial_admin_email="bootstrap@example.org",
        initial_admin_password=SecretStr("BootstrapAdmin123!"),
    )
    try:
        app = create_app(settings_override=settings, load_model_on_startup=False)
        with TestClient(app) as client:
            # Placeholder cannot log in
            r_ph = client.post(
                "/api/v1/auth/login",
                json={"email": PREAUTH_PLACEHOLDER_EMAIL, "password": "!locked-preauth-migration"},
            )
            assert r_ph.status_code == 401

            # Initial admin logs in, placeholder removed, and migrated survey + PDF are readable
            r_adm = client.post(
                "/api/v1/auth/login",
                json={"email": "bootstrap@example.org", "password": "BootstrapAdmin123!"},
            )
            assert r_adm.status_code == 200
            adm_h = {"Authorization": f"Bearer {r_adm.json()['accessToken']}"}

            with get_session_factory()() as db:
                assert (
                    db.scalar(select(User).where(User.email == PREAUTH_PLACEHOLDER_EMAIL))
                    is None
                )
                srv = db.get(Survey, survey_id)
                assert srv is not None and str(srv.owner_id) == r_adm.json()["user"]["id"]

            assert client.get(f"/api/v1/surveys/{survey_id}", headers=adm_h).status_code == 200
            assert (
                client.get(f"/api/v1/surveys/{survey_id}/report.pdf", headers=adm_h).status_code
                == 200
            )
    finally:
        get_engine().dispose()
        monkeypatch.delenv("DATABASE_URL", raising=False)
        reset_settings_cache()
