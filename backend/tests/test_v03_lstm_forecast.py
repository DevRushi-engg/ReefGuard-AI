"""Unit and API tests for v0.3 Phase 2: leak-free LSTM SST dataset, serialization, and endpoint."""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
import sys
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file
from sqlalchemy.orm import Session
import torch

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.api.auth import router as auth_router  # noqa: E402
from app.api.forecast import _get_forecast_service, router as forecast_router  # noqa: E402
from app.config import Settings  # noqa: E402
from app.db import get_session_factory  # noqa: E402
from app.exceptions import AppError  # noqa: E402
from app.models import Artifact, ClimateRowRecord, ClimateSnapshot, Region  # noqa: E402
from app.schemas.common import ErrorDetail, ErrorEnvelope  # noqa: E402
from app.services.auth import AuthRateLimiter  # noqa: E402
from app.services.climate import ALLOWLISTED_STATIONS  # noqa: E402
from app.services.sst_forecast import SstLstmNet as ServiceSstLstmNet  # noqa: E402
from tests.conftest import authenticate_client  # noqa: E402
from experiments.v03.lstm_sst import (  # noqa: E402
    HORIZONS,
    LOOKBACK_DAYS,
    SCALED_FEATURES,
    STATION_IDS,
    SstLstmNet,
    build_partition_windows,
    compute_chronological_splits,
    compute_train_doy_climatology,
    fit_train_scaler,
    rows_to_daily_calendar_df,
)


def _make_synthetic_rows(
    start: dt.date,
    num_days: int,
    *,
    skip_dates: set[dt.date] | None = None,
    nan_sst_dates: set[dt.date] | None = None,
    base_sst: float = 28.5,
) -> list[dict]:
    skip_dates = skip_dates or set()
    nan_sst_dates = nan_sst_dates or set()
    rows: list[dict] = []
    for i in range(num_days):
        d = start + dt.timedelta(days=i)
        if d in skip_dates:
            continue
        seasonal = 1.2 * np.sin(2.0 * np.pi * d.timetuple().tm_yday / 365.25)
        sst = None if d in nan_sst_dates else float(base_sst + seasonal)
        rows.append(
            {
                "date": d,
                "sst_min_c": None if sst is None else sst - 0.6,
                "sst_max_c": None if sst is None else sst + 0.4,
                "sst_c": sst,
                "anomaly_c": None if sst is None else 0.3 + 0.1 * seasonal,
            }
        )
    return rows


def _make_standalone_forecast_app(settings: Settings) -> FastAPI:
    app = FastAPI()
    app.state.settings = settings
    app.state.auth_rate_limiter = AuthRateLimiter()

    @app.exception_handler(AppError)
    async def handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
        envelope = ErrorEnvelope(
            error=ErrorDetail(
                code=exc.code,
                message=exc.message,
                field=exc.field,
                request_id="test-req-id",
            )
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=envelope.model_dump(by_alias=True),
        )

    app.include_router(auth_router, prefix="/api/v1")
    app.include_router(forecast_router, prefix="/api/v1")
    return app


def _seed_region_and_snapshot(
    db: Session,
    *,
    region_id: str,
    rows: list[dict],
) -> None:
    now = dt.datetime.now(dt.timezone.utc)
    meta = ALLOWLISTED_STATIONS[region_id]
    region = Region(
        id=region_id,
        name=meta["name"],
        lat=10.325,
        lon=72.875,
        source_url=meta["url"],
        updated_at=now,
    )
    db.add(region)
    art = Artifact(
        id=uuid.uuid4(),
        kind="noaa_raw",
        relative_path=f"noaa/{region_id}/test-{uuid.uuid4()}.txt",
        content_type="text/plain",
        sha256="a" * 64,
        bytes=128,
        created_at=now,
    )
    db.add(art)
    db.flush()

    snap = ClimateSnapshot(
        id=uuid.uuid4(),
        region_id=region_id,
        raw_sha256="b" * 64,
        fetched_at=now,
        raw_artifact_id=art.id,
        parser_version="noaa-crw-v1",
        latest_observation_date=max(r["date"] for r in rows) if rows else None,
    )
    db.add(snap)
    db.flush()

    for r in rows:
        db.add(
            ClimateRowRecord(
                snapshot_id=snap.id,
                date=r["date"],
                sst_min_c=r["sst_min_c"],
                sst_max_c=r["sst_max_c"],
                sst_c=r["sst_c"],
                anomaly_c=r["anomaly_c"],
                hotspot_c=0.0,
                dhw_c_weeks=0.0,
                alert_code=0,
            )
        )
    db.commit()


def _write_test_lstm_bundle(model_dir: Path) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    input_dim = len(SCALED_FEATURES) + 2 + len(STATION_IDS)
    net = ServiceSstLstmNet(
        input_dim=input_dim,
        hidden_size=16,
        num_layers=1,
        dropout=0.0,
        num_horizons=len(HORIZONS),
        predict_delta=True,
    )
    safetensors_save_file(net.state_dict(), str(model_dir / "model.safetensors"))
    config = {
        "model_id": "reefguard-lstm-sst-v03-test",
        "license": "agpl-3.0",
        "lookback_days": LOOKBACK_DAYS,
        "horizons": list(HORIZONS),
        "station_order": list(STATION_IDS),
        "scaled_features": list(SCALED_FEATURES),
        "cyclical_features": ["doy_sin", "doy_cos"],
        "input_dim": input_dim,
        "hidden_size": 16,
        "num_layers": 1,
        "dropout": 0.0,
        "predict_delta": True,
    }
    scaler = {
        "scaled_features": list(SCALED_FEATURES),
        "mean": [28.5, 0.3, 27.9, 28.9],
        "std": [1.0, 0.5, 1.0, 1.0],
    }
    (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (model_dir / "scaler.json").write_text(json.dumps(scaler), encoding="utf-8")


def test_chronological_splits_and_purge_gap_zero_overlap() -> None:
    with pytest.raises(ValueError, match=">= 30"):
        compute_chronological_splits(
            pd.Timestamp("2020-01-01"),
            pd.Timestamp("2025-12-31"),
            purge_days=14,
        )

    rows = _make_synthetic_rows(dt.date(2020, 1, 1), 1500)
    df_daily = rows_to_daily_calendar_df(rows)
    splits = compute_chronological_splits(
        df_daily.index.min(),
        df_daily.index.max(),
        train_frac=0.65,
        val_frac=0.15,
        purge_days=35,
    )

    assert (splits.val_start - splits.train_end).days - 1 >= 30
    assert (splits.test_start - splits.val_end).days - 1 >= 30

    tr = build_partition_windows(
        df_daily,
        station_id="lakshadweep",
        station_order=STATION_IDS,
        part_start=splits.train_start,
        part_end=splits.train_end,
    )
    va = build_partition_windows(
        df_daily,
        station_id="lakshadweep",
        station_order=STATION_IDS,
        part_start=splits.val_start,
        part_end=splits.val_end,
    )
    te = build_partition_windows(
        df_daily,
        station_id="lakshadweep",
        station_order=STATION_IDS,
        part_start=splits.test_start,
        part_end=splits.test_end,
    )

    assert len(tr.anchor_dates) > 0 and len(va.anchor_dates) > 0 and len(te.anchor_dates) > 0

    max_train_target = max(dt.date.fromisoformat(td[-1]) for td in tr.target_dates)
    min_val_lookback = dt.date.fromisoformat(va.anchor_dates[0]) - dt.timedelta(days=LOOKBACK_DAYS - 1)
    max_val_target = max(dt.date.fromisoformat(td[-1]) for td in va.target_dates)
    min_test_lookback = dt.date.fromisoformat(te.anchor_dates[0]) - dt.timedelta(days=LOOKBACK_DAYS - 1)

    assert max_train_target <= splits.train_end.date()
    assert min_val_lookback >= splits.val_start.date()
    assert (min_val_lookback - max_train_target).days > 30

    assert max_val_target <= splits.val_end.date()
    assert min_test_lookback >= splits.test_start.date()
    assert (min_test_lookback - max_val_target).days > 30


def test_calendar_gap_exclusion_never_shifts_or_interpolates() -> None:
    start = dt.date(2024, 1, 1)
    gap_date = start + dt.timedelta(days=75)
    nan_date = start + dt.timedelta(days=160)
    rows = _make_synthetic_rows(
        start,
        250,
        skip_dates={gap_date},
        nan_sst_dates={nan_date},
    )
    df_daily = rows_to_daily_calendar_df(rows)

    # Gap day must be present on daily calendar with NaN (never interpolated or omitted)
    assert pd.Timestamp(gap_date) in df_daily.index
    assert np.isnan(df_daily.loc[pd.Timestamp(gap_date), "sst_c"])
    assert np.isnan(df_daily.loc[pd.Timestamp(nan_date), "sst_c"])

    pw = build_partition_windows(
        df_daily,
        station_id="lakshadweep",
        station_order=STATION_IDS,
        part_start=df_daily.index.min(),
        part_end=df_daily.index.max(),
    )

    for anchor_str, tgt_strs in zip(pw.anchor_dates, pw.target_dates):
        anchor_d = dt.date.fromisoformat(anchor_str)
        lookback_start = anchor_d - dt.timedelta(days=LOOKBACK_DAYS - 1)
        for bad_date in (gap_date, nan_date):
            # Must not appear in lookback OR in target horizons
            assert not (lookback_start <= bad_date <= anchor_d)
            assert bad_date.isoformat() not in tgt_strs


def test_train_only_scaler_ignores_val_test_extremes() -> None:
    rows_train = _make_synthetic_rows(dt.date(2023, 1, 1), 150, base_sst=28.0)
    rows_val = _make_synthetic_rows(dt.date(2024, 1, 1), 150, base_sst=99.0)
    df_tr = rows_to_daily_calendar_df(rows_train)
    df_va = rows_to_daily_calendar_df(rows_val)

    tr_w = build_partition_windows(
        df_tr,
        station_id="lakshadweep",
        station_order=STATION_IDS,
        part_start=df_tr.index.min(),
        part_end=df_tr.index.max(),
    )
    va_w = build_partition_windows(
        df_va,
        station_id="lakshadweep",
        station_order=STATION_IDS,
        part_start=df_va.index.min(),
        part_end=df_va.index.max(),
    )
    assert va_w.x_raw.shape[0] > 0

    scaler = fit_train_scaler(tr_w.x_raw)
    # Train SST mean is ~28, completely unaffected by Val's 99°C values
    assert 26.5 <= scaler["mean"][0] <= 29.5

    clim = compute_train_doy_climatology(
        {"lakshadweep": pd.concat([df_tr, df_va])},
        df_tr.index.min(),
        df_tr.index.max(),
    )
    assert all(26.0 <= v <= 30.0 for v in clim["lakshadweep"].values())


def test_safetensors_serialization_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(7)
    net = SstLstmNet(input_dim=9, hidden_size=16, num_layers=1, dropout=0.0, num_horizons=3, predict_delta=True)
    net.eval()
    x = torch.randn(2, LOOKBACK_DAYS, 9)
    last_sst = torch.tensor([28.5, 29.1], dtype=torch.float32)
    with torch.inference_mode():
        expected = net(x, last_sst)

    weights_path = tmp_path / "model.safetensors"
    safetensors_save_file(net.state_dict(), str(weights_path))

    reloaded = ServiceSstLstmNet(
        input_dim=9, hidden_size=16, num_layers=1, dropout=0.0, num_horizons=3, predict_delta=True
    )
    reloaded.load_state_dict(safetensors_load_file(str(weights_path), device="cpu"))
    reloaded.eval()
    with torch.inference_mode():
        actual = reloaded(x, last_sst)

    assert torch.allclose(expected, actual, atol=1e-6)


def test_forecast_endpoint_disabled_503(isolated_env: Settings) -> None:
    _get_forecast_service.cache_clear()
    settings = isolated_env.model_copy(update={"enable_sst_forecast": False})
    app = _make_standalone_forecast_app(settings)
    with TestClient(app) as client:
        authenticate_client(client)
        resp = client.get("/api/v1/regions/lakshadweep/forecast")
    assert resp.status_code == 503
    assert resp.json()["error"]["code"] == "SST_FORECAST_DISABLED"


def test_forecast_endpoint_insufficient_history_and_gap(
    isolated_env: Settings,
    tmp_path: Path,
) -> None:
    _get_forecast_service.cache_clear()
    model_dir = tmp_path / "lstm_model"
    art_dir = tmp_path / "lstm_art"
    art_dir.mkdir(parents=True, exist_ok=True)
    _write_test_lstm_bundle(model_dir)

    settings = isolated_env.model_copy(
        update={
            "enable_sst_forecast": True,
            "lstm_model_dir": model_dir,
            "lstm_artifact_dir": art_dir,
        }
    )

    # Case 1: Only 45 days cached (< 60 required)
    with get_session_factory()() as db:
        rows_45 = _make_synthetic_rows(dt.date(2026, 1, 1), 45)
        _seed_region_and_snapshot(db, region_id="lakshadweep", rows=rows_45)

    # Case 2: 75 days span with a missing calendar day 19 days before end -> tail is only 19 valid days
    gap_day = dt.date(2026, 1, 1) + dt.timedelta(days=55)  # 75 - 55 - 1 = 19 days after gap
    with get_session_factory()() as db:
        rows_gap = _make_synthetic_rows(
            dt.date(2026, 1, 1), 75, skip_dates={gap_day}
        )
        _seed_region_and_snapshot(db, region_id="gulf_of_kutch", rows=rows_gap)

    app = _make_standalone_forecast_app(settings)
    with TestClient(app) as client:
        authenticate_client(client)
        r1 = client.get("/api/v1/regions/lakshadweep/forecast")
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["status"] == "insufficient_history"
        assert d1["validConsecutiveDays"] == 45
        assert d1["forecasts"] == []

        r2 = client.get("/api/v1/regions/gulf_of_kutch/forecast")
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["status"] == "insufficient_history"
        assert d2["validConsecutiveDays"] == 19
        assert d2["forecasts"] == []

        # Future as_of rejected cleanly
        future_date = (dt.datetime.now(dt.timezone.utc).date() + dt.timedelta(days=5)).isoformat()
        r_future = client.get(f"/api/v1/regions/lakshadweep/forecast?as_of={future_date}")
        assert r_future.status_code == 422
        assert r_future.json()["error"]["code"] == "FUTURE_DATE_NOT_ALLOWED"


def test_forecast_endpoint_ready_with_60_days(
    isolated_env: Settings,
    tmp_path: Path,
) -> None:
    _get_forecast_service.cache_clear()
    model_dir = tmp_path / "lstm_model"
    art_dir = tmp_path / "lstm_art"
    art_dir.mkdir(parents=True, exist_ok=True)
    _write_test_lstm_bundle(model_dir)

    settings = isolated_env.model_copy(
        update={
            "enable_sst_forecast": True,
            "lstm_model_dir": model_dir,
            "lstm_artifact_dir": art_dir,
        }
    )

    with get_session_factory()() as db:
        rows_65 = _make_synthetic_rows(dt.date(2026, 1, 1), 65)
        _seed_region_and_snapshot(db, region_id="gulf_of_mannar", rows=rows_65)

    app = _make_standalone_forecast_app(settings)
    with TestClient(app) as client:
        authenticate_client(client)
        resp = client.get("/api/v1/regions/gulf_of_mannar/forecast")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ready"
    assert body["experimental"] is True
    assert body["validConsecutiveDays"] == 60
    assert len(body["forecasts"]) == 3
    assert [f["horizonDays"] for f in body["forecasts"]] == [7, 14, 30]
    assert all(np.isfinite(f["predictedSstC"]) for f in body["forecasts"])
    assert "not a validated coral bleaching prediction" in body["disclaimer"].lower()


def test_real_trained_lstm_bundle_loads_and_serves_benchmarks(
    isolated_env: Settings,
) -> None:
    real_model_dir = REPO_ROOT / "models" / "v03" / "lstm"
    real_art_dir = REPO_ROOT / "artifacts" / "v03" / "lstm"
    if not (real_model_dir / "model.safetensors").is_file():
        pytest.skip("Real trained LSTM weights not present on disk")

    _get_forecast_service.cache_clear()
    settings = isolated_env.model_copy(
        update={
            "enable_sst_forecast": True,
            "lstm_model_dir": real_model_dir,
            "lstm_artifact_dir": real_art_dir,
        }
    )

    with get_session_factory()() as db:
        rows_65 = _make_synthetic_rows(dt.date(2026, 1, 1), 65)
        _seed_region_and_snapshot(db, region_id="lakshadweep", rows=rows_65)

    app = _make_standalone_forecast_app(settings)
    with TestClient(app) as client:
        authenticate_client(client)
        resp = client.get("/api/v1/regions/lakshadweep/forecast")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ready"
    assert body["modelId"] == "reefguard-lstm-sst-v03"
    assert len(body["forecasts"]) == 3
    assert len(body["benchmarks"]) == 3
    assert all(15.0 <= f["predictedSstC"] <= 40.0 for f in body["forecasts"])

