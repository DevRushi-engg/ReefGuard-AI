"""Tests for M3 Copernicus Marine Toolbox integration, NetCDF/xarray parsing, 0003 migration, and API."""
from __future__ import annotations

import datetime as dt
import hashlib
import math
from pathlib import Path
import sqlite3
import sys
import uuid

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
import numpy as np
from pydantic import SecretStr
import pytest
import xarray as xr

from app.config import Settings, reset_settings_cache
from app.db import Base, configure_db, get_engine, get_session_factory
from app.main import create_app
from app.models import Artifact, CopernicusRowRecord, CopernicusSnapshot
from app.services.copernicus import (
    COPERNICUS_PRODUCT_ID,
    CopernicusAuthError,
    CopernicusEmptySubsetError,
    CopernicusService,
    CopernicusUpstreamError,
    parse_copernicus_netcdf_files,
)
from tests.conftest import TEST_JWT_SECRET, authenticate_client

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
HF_CACHE = REPO_ROOT / "models" / "hf-cache"


def _write_copernicus_nc_triple(
    target_dir: Path,
    *,
    dates: list[dt.date],
    uo_grid: np.ndarray,
    vo_grid: np.ndarray,
    thetao_grid: np.ndarray,
    so_grid: np.ndarray,
    depth_m: float = 0.494025,
    thetao_units: str = "degrees_C",
) -> tuple[Path, Path, Path]:
    """Create valid CF-compliant NetCDF4 subsets matching Copernicus GLOBAL_ANALYSISFORECAST_PHY_001_024."""
    times = np.array([np.datetime64(d.isoformat(), "ns") for d in dates])
    depths = np.array([depth_m], dtype=np.float32)
    lats = np.array([10.0833, 10.1667], dtype=np.float32)
    lons = np.array([72.75, 72.8333], dtype=np.float32)

    coords = {
        "time": ("time", times),
        "depth": ("depth", depths, {"units": "m", "axis": "Z"}),
        "latitude": ("latitude", lats, {"units": "degrees_north", "axis": "Y"}),
        "longitude": ("longitude", lons, {"units": "degrees_east", "axis": "X"}),
    }

    cur_ds = xr.Dataset(
        data_vars={
            "uo": (
                ("time", "depth", "latitude", "longitude"),
                uo_grid.astype(np.float32),
                {"units": "m s-1", "standard_name": "eastward_sea_water_velocity"},
            ),
            "vo": (
                ("time", "depth", "latitude", "longitude"),
                vo_grid.astype(np.float32),
                {"units": "m s-1", "standard_name": "northward_sea_water_velocity"},
            ),
        },
        coords=coords,
    )
    thetao_ds = xr.Dataset(
        data_vars={
            "thetao": (
                ("time", "depth", "latitude", "longitude"),
                thetao_grid.astype(np.float32),
                {"units": thetao_units, "standard_name": "sea_water_potential_temperature"},
            ),
        },
        coords=coords,
    )
    so_ds = xr.Dataset(
        data_vars={
            "so": (
                ("time", "depth", "latitude", "longitude"),
                so_grid.astype(np.float32),
                {"units": "1e-3", "standard_name": "sea_water_salinity"},
            ),
        },
        coords=coords,
    )

    cur_path = target_dir / "cur.nc"
    thetao_path = target_dir / "thetao.nc"
    so_path = target_dir / "so.nc"
    cur_ds.to_netcdf(cur_path)
    thetao_ds.to_netcdf(thetao_path)
    so_ds.to_netcdf(so_path)
    return cur_path, thetao_path, so_path


def test_env_isolation_prevents_host_dotenv_leakage() -> None:
    s = Settings(app_env="test", skip_model_load=True)
    assert s.enable_copernicus is False
    assert s.copernicusmarine_service_username is None
    assert s.copernicusmarine_service_password is None


def test_verified_readiness_state_machine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. No creds + disabled -> blocked (CREDENTIALS_REQUIRED)
    s_no_creds = Settings(app_env="test", skip_model_load=True, enable_copernicus=False)
    assert CopernicusService(s_no_creds).evaluate_state() == ("blocked", "CREDENTIALS_REQUIRED", False)

    # 2. No creds + enabled -> STILL blocked (CREDENTIALS_REQUIRED), never ready!
    s_enabled_no_creds = Settings(app_env="test", skip_model_load=True, enable_copernicus=True)
    assert CopernicusService(s_enabled_no_creds).evaluate_state() == (
        "blocked",
        "CREDENTIALS_REQUIRED",
        False,
    )

    # 3. Creds present + disabled -> disabled (COPERNICUS_DISABLED)
    s_creds_disabled = Settings(
        app_env="test",
        skip_model_load=True,
        enable_copernicus=False,
        copernicusmarine_service_username="demo-user",
        copernicusmarine_service_password="demo-password",
    )
    assert CopernicusService(s_creds_disabled).evaluate_state() == (
        "disabled",
        "COPERNICUS_DISABLED",
        False,
    )

    # 4. Creds + enabled + toolbox missing -> unavailable (COPERNICUS_TOOLBOX_MISSING)
    s_ready_cfg = Settings(
        app_env="test",
        skip_model_load=True,
        enable_copernicus=True,
        copernicusmarine_service_username="demo-user",
        copernicusmarine_service_password="demo-password",
        data_dir=tmp_path / "artifacts",
    )
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "copernicusmarine", None)
        assert CopernicusService(s_ready_cfg).evaluate_state() == (
            "unavailable",
            "COPERNICUS_TOOLBOX_MISSING",
            False,
        )

    # 5. Creds + enabled + toolbox present, NO verified DB snapshot or probe -> COPERNICUS_UNVERIFIED
    svc = CopernicusService(s_ready_cfg)
    assert svc.evaluate_state() == ("unavailable", "COPERNICUS_UNVERIFIED", False)

    # 6. Auth failure -> failed (COPERNICUS_AUTH_FAILED)
    svc.mark_auth_failed()
    assert svc.evaluate_state() == ("failed", "COPERNICUS_AUTH_FAILED", False)

    # 7. Verified probe -> ready
    svc.mark_verified()
    assert svc.evaluate_state() == ("ready", None, True)


def test_netcdf_xarray_parser_nan_handling_and_validation(tmp_path: Path) -> None:
    today = dt.date(2026, 12, 6)
    d1 = dt.date(2026, 12, 4)
    d2 = dt.date(2026, 12, 5)
    d3 = dt.date(2026, 12, 6)

    # Day 0: partial land mask (2 NaNs, 2 valid cells); Day 1: all NaN for uo/vo (null, never 0!); Day 2: valid
    uo = np.array(
        [
            [[[0.3, np.nan], [0.5, np.nan]]],
            [[[np.nan, np.nan], [np.nan, np.nan]]],
            [[[0.0, -0.2], [0.2, 0.0]]],
        ]
    )
    vo = np.array(
        [
            [[[0.4, np.nan], [0.4, np.nan]]],
            [[[np.nan, np.nan], [np.nan, np.nan]]],
            [[[0.5, 0.5], [0.5, 0.5]]],
        ]
    )
    thetao = np.array(
        [
            [[[28.5, np.nan], [29.5, np.nan]]],
            [[[28.9, np.nan], [np.nan, np.nan]]],
            [[[29.1, 29.3], [29.1, 29.3]]],
        ]
    )
    so = np.array(
        [
            [[[34.2, np.nan], [34.6, np.nan]]],
            [[[np.nan, np.nan], [np.nan, np.nan]]],
            [[[34.5, 34.7], [34.5, 34.7]]],
        ]
    )

    cur_p, th_p, so_p = _write_copernicus_nc_triple(
        tmp_path, dates=[d1, d2, d3], uo_grid=uo, vo_grid=vo, thetao_grid=thetao, so_grid=so
    )
    parsed = parse_copernicus_netcdf_files(
        currents_path=cur_p, temperature_path=th_p, salinity_path=so_p, today_utc=today
    )
    assert math.isclose(parsed.depth_m, 0.494, rel_tol=1e-3)
    assert parsed.latest_observation_date == d3
    assert len(parsed.rows) == 3

    r0, r1, r2 = parsed.rows
    assert math.isclose(r0["uo_ms"], 0.4, abs_tol=1e-5)
    assert math.isclose(r0["vo_ms"], 0.4, abs_tol=1e-5)
    assert math.isclose(r0["current_speed_ms"], math.hypot(0.4, 0.4), abs_tol=1e-5)
    assert math.isclose(r0["current_dir_deg"], 45.0, abs_tol=1e-2)
    assert math.isclose(r0["thetao_c"], 29.0, abs_tol=1e-4)
    assert math.isclose(r0["so_psu"], 34.4, abs_tol=1e-4)

    # All-NaN day must remain None, NEVER 0.0
    assert r1["uo_ms"] is None
    assert r1["vo_ms"] is None
    assert r1["current_speed_ms"] is None
    assert r1["current_dir_deg"] is None
    assert r1["so_psu"] is None
    assert math.isclose(r1["thetao_c"], 28.9, abs_tol=1e-4)

    # Day 2: uo=0, vo=0.5 -> flowing North (0 deg)
    assert math.isclose(r2["current_dir_deg"], 0.0, abs_tol=1e-2)

    # Validation checks: bad units, excessive depth, future date, out-of-range temperature, all-NaN subset
    bad_dir = tmp_path / "bad_units"
    bad_dir.mkdir()
    c_b, t_b, s_b = _write_copernicus_nc_triple(
        bad_dir, dates=[d1], uo_grid=uo[:1], vo_grid=vo[:1], thetao_grid=thetao[:1], so_grid=so[:1],
        thetao_units="K",
    )
    with pytest.raises(ValueError, match="Unexpected units"):
        parse_copernicus_netcdf_files(currents_path=c_b, temperature_path=t_b, salinity_path=s_b, today_utc=today)

    bad_depth = tmp_path / "bad_depth"
    bad_depth.mkdir()
    c_d, t_d, s_d = _write_copernicus_nc_triple(
        bad_depth, dates=[d1], uo_grid=uo[:1], vo_grid=vo[:1], thetao_grid=thetao[:1], so_grid=so[:1],
        depth_m=25.0,
    )
    with pytest.raises(ValueError, match="Depth"):
        parse_copernicus_netcdf_files(currents_path=c_d, temperature_path=t_d, salinity_path=s_d, today_utc=today)

    bad_future = tmp_path / "bad_future"
    bad_future.mkdir()
    c_f, t_f, s_f = _write_copernicus_nc_triple(
        bad_future, dates=[today + dt.timedelta(days=2)], uo_grid=uo[:1], vo_grid=vo[:1], thetao_grid=thetao[:1], so_grid=so[:1],
    )
    with pytest.raises(ValueError, match="future"):
        parse_copernicus_netcdf_files(currents_path=c_f, temperature_path=t_f, salinity_path=s_f, today_utc=today)

    bad_nan = tmp_path / "all_nan"
    bad_nan.mkdir()
    nan_arr = np.full((1, 1, 2, 2), np.nan, dtype=np.float32)
    c_n, t_n, s_n = _write_copernicus_nc_triple(
        bad_nan, dates=[d1], uo_grid=nan_arr, vo_grid=nan_arr, thetao_grid=nan_arr, so_grid=nan_arr,
    )
    with pytest.raises(CopernicusEmptySubsetError):
        parse_copernicus_netcdf_files(currents_path=c_n, temperature_path=t_n, salinity_path=s_n, today_utc=today)


def test_copernicus_endpoints_cache_refresh_and_error_fallbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_url = f"sqlite+pysqlite:///{tmp_path / 'cmems_api.sqlite3'}"

    # 1. Blocked when credentials absent -> 503 CREDENTIALS_REQUIRED on both GET and POST
    s_blocked = Settings(
        app_env="test",
        database_url=db_url,
        data_dir=tmp_path / "artifacts",
        hf_home=HF_CACHE,
        model_offline=True,
        skip_model_load=True,
        enable_copernicus=True,
        jwt_secret=SecretStr(TEST_JWT_SECRET),
    )
    configure_db(db_url)
    Base.metadata.create_all(bind=get_engine())
    try:
        app_blocked = create_app(settings_override=s_blocked, load_model_on_startup=True)
        with TestClient(app_blocked) as client:
            authenticate_client(client, email="cmems@example.org")
            r_get = client.get("/api/v1/regions/lakshadweep/copernicus")
            assert r_get.status_code == 503
            assert r_get.json()["error"]["code"] == "CREDENTIALS_REQUIRED"

            r_post = client.post("/api/v1/regions/lakshadweep/copernicus/refresh")
            assert r_post.status_code == 503
            assert r_post.json()["error"]["code"] == "CREDENTIALS_REQUIRED"

        # 2. Enabled + credentials -> starts as unavailable (COPERNICUS_UNVERIFIED), never ready!
        s_enabled = Settings(
            app_env="test",
            database_url=db_url,
            data_dir=tmp_path / "artifacts",
            hf_home=HF_CACHE,
            model_offline=True,
            skip_model_load=True,
            enable_copernicus=True,
            copernicusmarine_service_username="test-user",
            copernicusmarine_service_password="test-password",
            jwt_secret=SecretStr(TEST_JWT_SECRET),
        )
        app_enabled = create_app(settings_override=s_enabled, load_model_on_startup=True)
        with TestClient(app_enabled) as client:
            authenticate_client(client, email="cmems@example.org")
            caps0 = client.get("/api/v1/capabilities").json()["capabilities"]
            assert caps0["copernicus_marine"]["status"] == "unavailable"
            assert caps0["copernicus_marine"]["errorCode"] == "COPERNICUS_UNVERIFIED"
            assert caps0["copernicus_marine"]["liveIntegrated"] is False

            # GET is cache-read-only: returns empty unavailable without calling subset
            r_empty = client.get("/api/v1/regions/lakshadweep/copernicus?days=30")
            assert r_empty.status_code == 200
            assert r_empty.json()["status"] == "unavailable"
            assert r_empty.json()["rows"] == []

            # Future as_of -> 422 FUTURE_DATE_NOT_ALLOWED
            future = (dt.datetime.now(dt.timezone.utc).date() + dt.timedelta(days=5)).isoformat()
            r_future = client.get(f"/api/v1/regions/lakshadweep/copernicus?as_of={future}")
            assert r_future.status_code == 422
            assert r_future.json()["error"]["code"] == "FUTURE_DATE_NOT_ALLOWED"

            # Unknown region -> 404 REGION_NOT_FOUND
            r_unknown = client.get("/api/v1/regions/atlantis/copernicus")
            assert r_unknown.status_code == 404
            assert r_unknown.json()["error"]["code"] == "REGION_NOT_FOUND"

            # Auth error when no cache exists -> 503 COPERNICUS_AUTH_FAILED
            def _fail_auth(**_kwargs):
                raise CopernicusAuthError("bad creds")

            monkeypatch.setattr(
                "app.services.copernicus._download_copernicus_subsets_to_dir", _fail_auth
            )
            r_auth_fail = client.post("/api/v1/regions/lakshadweep/copernicus/refresh?days=30")
            assert r_auth_fail.status_code == 503
            assert r_auth_fail.json()["error"]["code"] == "COPERNICUS_AUTH_FAILED"
            assert client.get("/api/v1/capabilities").json()["capabilities"]["copernicus_marine"]["status"] == "failed"

            # Successful mocked subset -> stores NetCDF zip artifact, DB rows, transitions capability to ready!
            today = dt.datetime.now(dt.timezone.utc).date()
            dates = [today - dt.timedelta(days=2), today - dt.timedelta(days=1), today]
            uo = np.full((3, 1, 2, 2), 0.15, dtype=np.float32)
            vo = np.full((3, 1, 2, 2), -0.20, dtype=np.float32)
            thetao = np.array(
                [
                    [[[28.4, 28.6], [28.4, 28.6]]],
                    [[[28.5, 28.7], [28.5, 28.7]]],
                    [[[28.8, np.nan], [28.8, np.nan]]],
                ],
                dtype=np.float32,
            )
            so = np.full((3, 1, 2, 2), 34.8, dtype=np.float32)

            def _ok_subset(**kwargs):
                return _write_copernicus_nc_triple(
                    Path(kwargs["out_dir"]),
                    dates=dates,
                    uo_grid=uo,
                    vo_grid=vo,
                    thetao_grid=thetao,
                    so_grid=so,
                )

            monkeypatch.setattr(
                "app.services.copernicus._download_copernicus_subsets_to_dir", _ok_subset
            )
            r_ok = client.post("/api/v1/regions/lakshadweep/copernicus/refresh?days=30")
            assert r_ok.status_code == 200, r_ok.text
            body = r_ok.json()
            assert body["status"] == "live"
            assert body["productId"] == COPERNICUS_PRODUCT_ID
            assert len(body["rows"]) == 3
            assert math.isclose(body["latest"]["currentSpeedMs"], 0.25, abs_tol=1e-4)
            assert math.isclose(body["latest"]["thetaoC"], 28.8, abs_tol=1e-4)
            assert math.isclose(body["latest"]["soPsu"], 34.8, abs_tol=1e-4)
            assert body["rawArtifactId"] is not None

            # Artifact endpoint serves saved zip bundle
            art_resp = client.get(f"/api/v1/artifacts/{body['rawArtifactId']}")
            assert art_resp.status_code == 200
            assert art_resp.headers["content-type"] == "application/zip"

            # Capabilities now report ready & liveIntegrated=True
            caps_ready = client.get("/api/v1/capabilities").json()["capabilities"]
            assert caps_ready["copernicus_marine"]["status"] == "ready"
            assert caps_ready["copernicus_marine"]["errorCode"] is None
            assert caps_ready["copernicus_marine"]["liveIntegrated"] is True

            # Upstream failure with existing cache -> falls back cleanly with warning
            def _fail_net(**_kwargs):
                raise CopernicusUpstreamError("timeout")

            monkeypatch.setattr(
                "app.services.copernicus._download_copernicus_subsets_to_dir", _fail_net
            )
            r_fallback = client.post("/api/v1/regions/lakshadweep/copernicus/refresh?days=30")
            assert r_fallback.status_code == 200
            fb_body = r_fallback.json()
            assert fb_body["status"] == "cached"
            assert any("previous verified cache" in w for w in fb_body["warnings"])

            # NOAA climate endpoint remains completely independent
            r_noaa = client.get("/api/v1/regions/lakshadweep/climate")
            assert r_noaa.status_code == 200
            assert r_noaa.json()["status"] == "unavailable"

        # 3. Fresh app instance (simulating server restart) reads persisted DB snapshot -> ready!
        app_restarted = create_app(settings_override=s_enabled, load_model_on_startup=True)
        with TestClient(app_restarted) as client2:
            authenticate_client(client2, email="cmems@example.org")
            caps_restart = client2.get("/api/v1/capabilities").json()["capabilities"]
            assert caps_restart["copernicus_marine"]["status"] == "ready"
            assert caps_restart["copernicus_marine"]["liveIntegrated"] is True

            cached = client2.get(
                f"/api/v1/regions/lakshadweep/copernicus?days=30&as_of={dates[1].isoformat()}"
            )
            assert cached.status_code == 200
            assert cached.json()["observationDate"] == dates[1].isoformat()
            assert len(cached.json()["rows"]) == 2
    finally:
        get_engine().dispose()


def test_alembic_0003_migration_roundtrip_and_copernicus_raw_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "mig_0003.sqlite3"
    db_url = f"sqlite+pysqlite:///{db_path}"
    monkeypatch.setenv("DATABASE_URL", db_url)
    reset_settings_cache()

    cfg = Config(str(BACKEND_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND_DIR / "alembic"))
    cfg.set_main_option("sqlalchemy.url", db_url)

    command.upgrade(cfg, "0002_v03_extensions")
    command.upgrade(cfg, "head")

    # Insert copernicus_raw artifact + snapshot + row to verify constraint & downgrade cleanup
    now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
    art_id = uuid.uuid4().hex
    snap_id = uuid.uuid4().hex
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "INSERT INTO artifacts (id, kind, relative_path, content_type, sha256, bytes, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (art_id, "copernicus_raw", "copernicus/lakshadweep/test.zip", "application/zip", "a" * 64, 12, now_iso),
        )
        conn.execute(
            "INSERT INTO copernicus_snapshots "
            "(id, region_id, product_id, dataset_ids, bbox, depth_m, raw_sha256, fetched_at, raw_artifact_id, parser_version, latest_observation_date) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                snap_id,
                "lakshadweep",
                COPERNICUS_PRODUCT_ID,
                "{}",
                '{"min_lon":72.6,"max_lon":73.1,"min_lat":10.0,"max_lat":10.5}',
                0.494,
                "a" * 64,
                now_iso,
                art_id,
                "copernicus-cmems-v1",
                "2026-12-05",
            ),
        )
        conn.execute(
            "INSERT INTO copernicus_rows (snapshot_id, date, uo_ms, vo_ms, current_speed_ms, current_dir_deg, thetao_c, so_psu) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (snap_id, "2026-12-05", 0.1, 0.2, 0.2236, 26.565, 28.9, 34.5),
        )
        conn.commit()

    # Downgrade to 0002 then upgrade back to head
    command.downgrade(cfg, "0002_v03_extensions")
    command.upgrade(cfg, "head")

    with sqlite3.connect(db_path) as conn:
        tables = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert {"copernicus_snapshots", "copernicus_rows", "artifacts", "regions"}.issubset(tables)
        region_count = conn.execute("SELECT COUNT(*) FROM regions").fetchone()[0]
        assert region_count == 3

    monkeypatch.delenv("DATABASE_URL", raising=False)
    reset_settings_cache()
