"""Black-box acceptance, leakage, feature-parity, SHAP, and API tests for Milestone M2 (NOAA CRW v3.1)."""
from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path
import shutil
import sys
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
from pydantic import SecretStr
import pytest
import requests
import xgboost as xgb

from app.api.auth import router as auth_router
from app.api.bleaching_risk import router as bleaching_risk_router
from app.api.bleaching_risk_noaa import router as bleaching_risk_noaa_router
from app.config import Settings
from app.db import Base, configure_db, get_engine
from app.exceptions import AppError
from app.schemas.bleaching_risk_noaa import NoaaBleachingAssessRequest
from app.schemas.common import ErrorDetail, ErrorEnvelope
from app.services.auth import AuthRateLimiter
from app.services.bleaching_risk_operational import (
    GridFetcherFn,
    OperationalBleachingRiskService,
)
from app.services.noaa_crw_features import (
    FEATURE_NAMES,
    FutureDateError,
    compute_features_from_daily_series,
    features_dict_to_vector,
    snap_to_crw_grid,
)
from tests.conftest import TEST_JWT_SECRET, authenticate_client

REPO_ROOT = Path(__file__).resolve().parents[2]
NOAA_MODEL_DIR = REPO_ROOT / "models" / "v03" / "xgboost_noaa_crw"
NOAA_ARTIFACT_DIR = REPO_ROOT / "artifacts" / "v03" / "xgboost_noaa_crw"
CORTAD_MODEL_DIR = REPO_ROOT / "models" / "v03" / "xgboost"
CORTAD_ARTIFACT_DIR = REPO_ROOT / "artifacts" / "v03" / "xgboost"
PARITY_SERIES_PATH = (
    REPO_ROOT / "datasets" / "v03" / "noaa_crw_matched_cache" / "parity_test_series.json"
)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_parity_series() -> list[dict]:
    if not PARITY_SERIES_PATH.is_file():
        pytest.skip(f"Parity series dataset not present at {PARITY_SERIES_PATH}")
    data = json.loads(PARITY_SERIES_PATH.read_text(encoding="utf-8"))
    assert len(data) == 10
    return data


def _build_standalone_noaa_app(
    settings: Settings,
    *,
    grid_fetcher: GridFetcherFn | None = None,
    include_cortad: bool = False,
) -> FastAPI:
    configure_db(settings.database_url)
    Base.metadata.create_all(bind=get_engine())
    app = FastAPI()
    app.state.settings = settings
    app.state.auth_rate_limiter = AuthRateLimiter()
    app.state.bleaching_risk_noaa = OperationalBleachingRiskService(
        settings,
        grid_fetcher=grid_fetcher,
    )

    @app.exception_handler(AppError)
    async def _app_err(request: Request, exc: AppError) -> JSONResponse:
        req_id = str(uuid.uuid4())
        body = ErrorEnvelope(
            error=ErrorDetail(
                code=exc.code,
                message=exc.message,
                field=exc.field,
                request_id=req_id,
            )
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=body.model_dump(mode="json", by_alias=True),
        )

    app.include_router(auth_router, prefix="/api/v1")
    app.include_router(bleaching_risk_noaa_router, prefix="/api/v1")
    if include_cortad:
        app.include_router(bleaching_risk_router, prefix="/api/v1")
    return app


def _make_settings(tmp_path: Path, **overrides) -> Settings:
    defaults = {
        "app_env": "test",
        "database_url": f"sqlite+pysqlite:///{tmp_path / 'test.sqlite3'}",
        "data_dir": tmp_path / "artifacts",
        "enable_noaa_bleaching_risk": True,
        "xgboost_noaa_model_dir": NOAA_MODEL_DIR,
        "xgboost_noaa_artifact_dir": NOAA_ARTIFACT_DIR,
        "noaa_erddap_cache_dir": tmp_path / "noaa_crw_cache",
        "enable_bleaching_risk_model": True,
        "xgboost_model_dir": CORTAD_MODEL_DIR,
        "xgboost_artifact_dir": CORTAD_ARTIFACT_DIR,
        "skip_model_load": True,
        "jwt_secret": SecretStr(TEST_JWT_SECRET),
    }
    defaults.update(overrides)
    return Settings(**defaults)


def _make_synthetic_daily_df(
    end_date: dt.date,
    *,
    n_days: int = 90,
    drop_dates: set[dt.date] | None = None,
    nan_current_day: bool = False,
) -> pd.DataFrame:
    drop_dates = drop_dates or set()
    rows: list[dict] = []
    for offset in range(n_days - 1, -1, -1):
        d = end_date - dt.timedelta(days=offset)
        if d in drop_dates:
            continue
        is_current = d == end_date
        if is_current and nan_current_day:
            rows.append(
                {
                    "time": f"{d.isoformat()}T12:00:00Z",
                    "CRW_SST": float("nan"),
                    "CRW_SSTANOMALY": float("nan"),
                    "CRW_HOTSPOT": float("nan"),
                    "CRW_DHW": float("nan"),
                }
            )
        else:
            rows.append(
                {
                    "time": f"{d.isoformat()}T12:00:00Z",
                    "CRW_SST": 29.5 + 0.01 * (n_days - offset),
                    "CRW_SSTANOMALY": 0.9,
                    "CRW_HOTSPOT": 0.6,
                    "CRW_DHW": 1.8,
                }
            )
    return pd.DataFrame(rows)


def _to_pacioos_csv(
    daily_series: list[dict], grid_lat: float, grid_lon: float
) -> str:
    lines = [
        "time,latitude,longitude,CRW_SST,CRW_SSTANOMALY,CRW_HOTSPOT,CRW_DHW",
        "UTC,degrees_north,degrees_east,degree_C,degree_C,degree_C,degree_C-weeks",
    ]
    for row in daily_series:
        lines.append(
            f"{row['time']},{grid_lat:.3f},{grid_lon:.3f},"
            f"{row['CRW_SST']},{row['CRW_SSTANOMALY']},{row['CRW_HOTSPOT']},{row['CRW_DHW']}"
        )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 1. Shared Feature-Parity & SHAP Additivity (parity_test_series.json)
# ---------------------------------------------------------------------------


def test_shared_feature_parity_and_shap_additivity_all_10_series(tmp_path: Path) -> None:
    series_list = _load_parity_series()

    ubj_path = NOAA_MODEL_DIR / "model.ubj"
    assert ubj_path.is_file(), "Operational NOAA CRW model.ubj must exist"
    ref_booster = xgb.Booster()
    ref_booster.load_model(str(ubj_path))

    # Build lookup by (grid_lat, grid_lon, assessment_date) -> daily_df
    series_by_key: dict[tuple[float, float, str], pd.DataFrame] = {}
    for item in series_list:
        g_lat, g_lon, _ = snap_to_crw_grid(item["latitude_deg"], item["longitude_deg"])
        assert g_lat == item["grid_lat"]
        assert g_lon == item["grid_lon"]
        series_by_key[(g_lat, g_lon, item["obs_date"])] = pd.DataFrame(item["daily_series"])

    def _mock_grid_fetcher(
        grid_lat: float, grid_lon: float, t_start: dt.date, assessment_date: dt.date
    ) -> pd.DataFrame:
        key = (round(grid_lat, 3), round(grid_lon, 3), assessment_date.isoformat())
        assert key in series_by_key, f"Unexpected grid query {key}"
        return series_by_key[key]

    settings = _make_settings(tmp_path)
    service = OperationalBleachingRiskService(settings, grid_fetcher=_mock_grid_fetcher)
    app = _build_standalone_noaa_app(settings, grid_fetcher=_mock_grid_fetcher)

    with TestClient(app) as client:
        authenticate_client(client)
        for item in series_list:
            expected_feats: dict[str, float] = item["expected_features"]
            daily_df = pd.DataFrame(item["daily_series"])

            # A. Direct feature extractor parity
            direct_feats = compute_features_from_daily_series(
                daily_df,
                item["latitude_deg"],
                item["longitude_deg"],
                item["obs_date"],
            )
            assert list(direct_feats.keys()) == FEATURE_NAMES
            max_direct_diff = max(
                abs(direct_feats[k] - float(expected_feats[k])) for k in FEATURE_NAMES
            )
            assert max_direct_diff == 0.0, (
                f"Direct feature parity mismatch for site {item['site_id']} on {item['obs_date']}"
            )

            # Reference booster probability computed from expected_features
            ref_vec = features_dict_to_vector(expected_feats).reshape(1, -1)
            ref_dmat = xgb.DMatrix(ref_vec, feature_names=FEATURE_NAMES, missing=np.nan)
            ref_prob = float(ref_booster.predict(ref_dmat)[0])

            # B. Direct OperationalBleachingRiskService.assess parity
            svc_resp = service.assess(
                NoaaBleachingAssessRequest(
                    latitude_deg=item["latitude_deg"],
                    longitude_deg=item["longitude_deg"],
                    assessment_date=item["obs_date"],
                    use_cache=False,
                )
            )
            max_svc_diff = max(
                abs(svc_resp.computed_features[k] - float(expected_feats[k]))
                for k in FEATURE_NAMES
            )
            assert max_svc_diff == 0.0
            assert abs(svc_resp.predicted_probability - round(ref_prob, 6)) <= 1e-6

            # C. HTTP TestClient /api/v1/bleaching-risk/noaa/assess parity & SHAP additivity
            http_resp = client.post(
                "/api/v1/bleaching-risk/noaa/assess",
                json={
                    "latitudeDeg": item["latitude_deg"],
                    "longitudeDeg": item["longitude_deg"],
                    "assessmentDate": item["obs_date"],
                    "useCache": False,
                },
            )
            assert http_resp.status_code == 200, http_resp.text
            body = http_resp.json()

            max_api_diff = max(
                abs(body["computedFeatures"][k] - float(expected_feats[k]))
                for k in FEATURE_NAMES
            )
            assert max_api_diff == 0.0
            assert abs(body["predictedProbability"] - round(ref_prob, 6)) <= 1e-6
            assert body["additivityError"] < 1e-4

            contribs = body["contributions"]
            assert len(contribs) == len(FEATURE_NAMES)
            # Sorted descending by absShapValue
            abs_vals = [c["absShapValue"] for c in contribs]
            assert abs_vals == sorted(abs_vals, reverse=True)

            contrib_sum = sum(float(c["shapValue"]) for c in contribs)
            assert math.isclose(contrib_sum, float(body["shapSum"]), rel_tol=0.0, abs_tol=1e-5)
            assert math.isclose(
                float(body["shapBaseValue"]) + float(body["shapSum"]),
                float(body["rawMargin"]),
                rel_tol=0.0,
                abs_tol=1e-4,
            )


# ---------------------------------------------------------------------------
# 2. Data Leakage & Temporal Isolation
# ---------------------------------------------------------------------------


def test_temporal_isolation_future_rows_ignored_or_rejected() -> None:
    series_list = _load_parity_series()
    sample = series_list[0]
    obs_date = dt.date.fromisoformat(sample["obs_date"])
    clean_df = pd.DataFrame(sample["daily_series"])

    baseline_features = compute_features_from_daily_series(
        clean_df,
        sample["latitude_deg"],
        sample["longitude_deg"],
        obs_date,
        strict_no_future_rows=True,
    )

    # Append extreme/corrupted future rows strictly after assessment_date
    future_rows = [
        {
            "time": f"{(obs_date + dt.timedelta(days=1)).isoformat()}T12:00:00Z",
            "CRW_SST": 44.5,
            "CRW_SSTANOMALY": 19.5,
            "CRW_HOTSPOT": 19.5,
            "CRW_DHW": 75.0,
        },
        {
            "time": f"{(obs_date + dt.timedelta(days=5)).isoformat()}T12:00:00Z",
            "CRW_SST": -9999.0,
            "CRW_SSTANOMALY": float("nan"),
            "CRW_HOTSPOT": 22.0,
            "CRW_DHW": 79.0,
        },
    ]
    polluted_df = pd.concat([clean_df, pd.DataFrame(future_rows)], ignore_index=True)

    # With strict_no_future_rows=False, future rows must have ZERO effect
    isolated_features = compute_features_from_daily_series(
        polluted_df,
        sample["latitude_deg"],
        sample["longitude_deg"],
        obs_date,
        strict_no_future_rows=False,
    )
    max_diff = max(
        abs(isolated_features[k] - baseline_features[k]) for k in FEATURE_NAMES
    )
    assert max_diff == 0.0

    # With strict_no_future_rows=True, future rows must raise FutureDateError
    with pytest.raises(FutureDateError):
        compute_features_from_daily_series(
            polluted_df,
            sample["latitude_deg"],
            sample["longitude_deg"],
            obs_date,
            strict_no_future_rows=True,
        )


def test_feature_contract_excludes_targets_and_baa_leakage() -> None:
    forbidden_exact = {
        "Percent_Bleaching",
        "Bleaching_Level",
        "Bleaching_Comments",
        "Sample_Comments",
        "Site_Comments",
        "CRW_BAA",
        "CRW_BAA_7D_MAX",
        "BAA",
        "SSTA_DHWMax",
        "TSA_DHWMax",
        "Temperature_Mean",
        "Temperature_Maximum",
        "Site_ID",
        "Sample_ID",
        "Reef_ID",
        "Date_Year",
    }
    feature_set = set(FEATURE_NAMES)
    assert feature_set.isdisjoint(forbidden_exact)
    for fname in FEATURE_NAMES:
        lower = fname.lower()
        assert "baa" not in lower
        assert "bleaching" not in lower
        assert "future" not in lower
        assert "target" not in lower


def test_eval_metrics_and_lstm_feasibility_artifacts_integrity() -> None:
    eval_path = NOAA_ARTIFACT_DIR / "eval_metrics.json"
    lstm_path = NOAA_ARTIFACT_DIR / "lstm_feasibility_report.json"
    manifest_path = NOAA_MODEL_DIR / "manifest.json"
    schema_path = NOAA_MODEL_DIR / "feature_schema.json"

    assert eval_path.is_file()
    assert lstm_path.is_file()
    assert manifest_path.is_file()
    assert schema_path.is_file()

    eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
    lstm_data = json.loads(lstm_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    schema = json.loads(schema_path.read_text(encoding="utf-8"))

    assert manifest["feature_names"] == FEATURE_NAMES
    assert schema["feature_names"] == FEATURE_NAMES

    # Zero overlapping sites in site holdout
    holdout = eval_data["site_grouped_evaluation"]["site_holdout_80_20"]
    assert holdout["site_overlap_count"] == 0
    assert holdout["train_sites"] > 0 and holdout["test_sites"] > 0

    # Site-disjoint chronological split present and strictly ordered
    chrono = eval_data["chronological_evaluation"]
    split_dates = chrono["split_dates"]
    assert split_dates["train_range"] < split_dates["val_range"] < split_dates["test_range"]
    assert split_dates["test_site_disjoint_events"] > 0
    assert chrono["test_site_disjoint_ge_2016"]["xgboost_balanced"]["n_samples"] == (
        split_dates["test_site_disjoint_events"]
    )

    # Baselines included & XGBoost outperforms majority_dummy and logistic_regression on site holdout & chrono site-disjoint
    for split_metrics in (
        eval_data["site_grouped_evaluation"]["group_kfold_5"],
        holdout["metrics"],
        chrono["test_all_ge_2016"],
        chrono["test_site_disjoint_ge_2016"],
    ):
        assert "majority_dummy" in split_metrics
        assert "logistic_regression" in split_metrics
        assert "xgboost_balanced" in split_metrics

    assert holdout["metrics"]["xgboost_balanced"]["roc_auc"] > (
        holdout["metrics"]["logistic_regression"]["roc_auc"]
    )
    assert holdout["metrics"]["xgboost_balanced"]["pr_auc"] > (
        holdout["metrics"]["logistic_regression"]["pr_auc"]
    )
    assert chrono["test_site_disjoint_ge_2016"]["xgboost_balanced"]["roc_auc"] > (
        chrono["test_site_disjoint_ge_2016"]["logistic_regression"]["roc_auc"]
    )

    # Indian-region subset metrics & caveat
    indian = eval_data["indian_region_evaluation"]
    assert indian["total_indian_region_matched_events"] > 0
    assert indian["global_holdout_evaluated_on_unseen_indian_sites"]["n_events"] > 0
    assert indian["indian_region_5fold_group_cv"]["n_events"] > 0
    assert isinstance(indian.get("caveat"), str) and len(indian["caveat"].strip()) > 20

    # Honest LSTM non-integration verdict
    verdict = lstm_data["empirical_verdict"]
    assert verdict["integrate_bleaching_lstm"] is False
    assert verdict["decision"] == "DO_NOT_INTEGRATE_LSTM_BLEACHING_FORECAST"
    assert len(verdict["reasons"]) >= 1
    assert "longitudinal_survey_density_audit" in lstm_data
    assert set(lstm_data["lead_time_crw_forecasting_experiments"].keys()) >= {
        "lead_7d",
        "lead_14d",
        "lead_30d",
    }


# ---------------------------------------------------------------------------
# 3. Strict Missing-Input & Error Envelope Gates
# ---------------------------------------------------------------------------


def test_error_envelope_422_gates(tmp_path: Path) -> None:
    def _dummy_fetcher(
        grid_lat: float, grid_lon: float, t_start: dt.date, assessment_date: dt.date
    ) -> pd.DataFrame:
        return _make_synthetic_daily_df(assessment_date, n_days=90)

    settings = _make_settings(tmp_path)
    app = _build_standalone_noaa_app(settings, grid_fetcher=_dummy_fetcher)

    with TestClient(app) as client:
        authenticate_client(client)
        # 422 INVALID_COORDINATES (lat 95, lon 200)
        r_coords = client.post(
            "/api/v1/bleaching-risk/noaa/assess",
            json={
                "latitudeDeg": 95.0,
                "longitudeDeg": 200.0,
                "assessmentDate": "2024-05-01",
            },
        )
        assert r_coords.status_code == 422
        assert r_coords.json()["error"]["code"] == "INVALID_COORDINATES"

        # 422 FUTURE_DATE_NOT_ALLOWED (today_utc + 2d)
        future_date = (dt.datetime.now(dt.timezone.utc).date() + dt.timedelta(days=2)).isoformat()
        r_future = client.post(
            "/api/v1/bleaching-risk/noaa/assess",
            json={
                "latitudeDeg": 10.325,
                "longitudeDeg": 72.875,
                "assessmentDate": future_date,
            },
        )
        assert r_future.status_code == 422
        assert r_future.json()["error"]["code"] == "FUTURE_DATE_NOT_ALLOWED"

        # 422 DATE_OUT_OF_CRW_COVERAGE (1980-01-01)
        r_old = client.post(
            "/api/v1/bleaching-risk/noaa/assess",
            json={
                "latitudeDeg": 10.325,
                "longitudeDeg": 72.875,
                "assessmentDate": "1980-01-01",
            },
        )
        assert r_old.status_code == 422
        assert r_old.json()["error"]["code"] == "DATE_OUT_OF_CRW_COVERAGE"

    # 422 NO_OCEAN_PIXEL_DATA (current-day NaN / land pixel)
    def _land_pixel_fetcher(
        grid_lat: float, grid_lon: float, t_start: dt.date, assessment_date: dt.date
    ) -> pd.DataFrame:
        return _make_synthetic_daily_df(assessment_date, n_days=90, nan_current_day=True)

    app_land = _build_standalone_noaa_app(settings, grid_fetcher=_land_pixel_fetcher)
    with TestClient(app_land) as client:
        authenticate_client(client)
        r_land = client.post(
            "/api/v1/bleaching-risk/noaa/assess",
            json={
                "latitudeDeg": 10.325,
                "longitudeDeg": 72.875,
                "assessmentDate": "2024-05-01",
            },
        )
        assert r_land.status_code == 422
        assert r_land.json()["error"]["code"] == "NO_OCEAN_PIXEL_DATA"

    # 422 INSUFFICIENT_CRW_HISTORY (< 60 valid days in 84-day window)
    def _short_history_fetcher(
        grid_lat: float, grid_lon: float, t_start: dt.date, assessment_date: dt.date
    ) -> pd.DataFrame:
        # Provide current day + trailing 44 days = 45 valid days (< 60 required in 84d window)
        return _make_synthetic_daily_df(assessment_date, n_days=45)

    app_short = _build_standalone_noaa_app(settings, grid_fetcher=_short_history_fetcher)
    with TestClient(app_short) as client:
        authenticate_client(client)
        r_short = client.post(
            "/api/v1/bleaching-risk/noaa/assess",
            json={
                "latitudeDeg": 10.325,
                "longitudeDeg": 72.875,
                "assessmentDate": "2024-05-01",
            },
        )
        assert r_short.status_code == 422
        assert r_short.json()["error"]["code"] == "INSUFFICIENT_CRW_HISTORY"


def test_error_envelope_503_disabled_corrupted_sha_and_erddap_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 503 BLEACHING_RISK_NOAA_DISABLED
    disabled_settings = _make_settings(tmp_path, enable_noaa_bleaching_risk=False)
    with TestClient(_build_standalone_noaa_app(disabled_settings)) as client:
        authenticate_client(client)
        r_info = client.get("/api/v1/bleaching-risk/noaa/model-info")
        assert r_info.status_code == 503
        assert r_info.json()["error"]["code"] == "BLEACHING_RISK_NOAA_DISABLED"

        r_assess = client.post(
            "/api/v1/bleaching-risk/noaa/assess",
            json={"latitudeDeg": 10.325, "longitudeDeg": 72.875, "assessmentDate": "2024-05-01"},
        )
        assert r_assess.status_code == 503
        assert r_assess.json()["error"]["code"] == "BLEACHING_RISK_NOAA_DISABLED"

    # 503 BLEACHING_RISK_NOAA_UNAVAILABLE (corrupted / mismatched model.ubj SHA-256)
    bad_model_dir = tmp_path / "corrupted_model"
    shutil.copytree(NOAA_MODEL_DIR, bad_model_dir)
    (bad_model_dir / "model.ubj").write_bytes(b"corrupted-ubj-bytes")
    corrupt_settings = _make_settings(tmp_path, xgboost_noaa_model_dir=bad_model_dir)
    with TestClient(_build_standalone_noaa_app(corrupt_settings)) as client:
        authenticate_client(client)
        r_bad_info = client.get("/api/v1/bleaching-risk/noaa/model-info")
        assert r_bad_info.status_code == 503
        assert r_bad_info.json()["error"]["code"] == "BLEACHING_RISK_NOAA_UNAVAILABLE"

        r_bad_assess = client.post(
            "/api/v1/bleaching-risk/noaa/assess",
            json={"latitudeDeg": 10.325, "longitudeDeg": 72.875, "assessmentDate": "2024-05-01"},
        )
        assert r_bad_assess.status_code == 503
        assert r_bad_assess.json()["error"]["code"] == "BLEACHING_RISK_NOAA_UNAVAILABLE"

    # 503 NOAA_CRW_ERDDAP_UNAVAILABLE (network error & no local cache exists)
    def _failing_get(self, url, *args, **kwargs):
        raise requests.ConnectionError("Simulated ERDDAP outage")

    monkeypatch.setattr(requests.Session, "get", _failing_get)
    net_settings = _make_settings(
        tmp_path, noaa_erddap_cache_dir=tmp_path / "empty_erddap_cache"
    )
    with TestClient(_build_standalone_noaa_app(net_settings, grid_fetcher=None)) as client:
        authenticate_client(client)
        r_net = client.post(
            "/api/v1/bleaching-risk/noaa/assess",
            json={
                "latitudeDeg": 10.325,
                "longitudeDeg": 72.875,
                "assessmentDate": "2024-05-01",
                "useCache": True,
            },
        )
        assert r_net.status_code == 503
        assert r_net.json()["error"]["code"] == "NOAA_CRW_ERDDAP_UNAVAILABLE"


# ---------------------------------------------------------------------------
# 4. API & Cache Round-Trip + Historical CoRTAD Preservation
# ---------------------------------------------------------------------------


def test_model_info_cache_roundtrip_and_cortad_preservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    series_list = _load_parity_series()
    sample = series_list[0]
    csv_body = _to_pacioos_csv(
        sample["daily_series"], sample["grid_lat"], sample["grid_lon"]
    )

    fetch_calls: list[str] = []

    class _FakeResponse:
        status_code = 200
        text = csv_body

    def _mock_session_get(self, url: str, *args, **kwargs):
        fetch_calls.append(url)
        return _FakeResponse()

    monkeypatch.setattr(requests.Session, "get", _mock_session_get)

    settings = _make_settings(
        tmp_path, noaa_erddap_cache_dir=tmp_path / "roundtrip_cache"
    )
    app = _build_standalone_noaa_app(settings, grid_fetcher=None, include_cortad=True)

    with TestClient(app) as client:
        authenticate_client(client)
        # 1. GET /api/v1/bleaching-risk/noaa/model-info
        info_resp = client.get("/api/v1/bleaching-risk/noaa/model-info")
        assert info_resp.status_code == 200, info_resp.text
        info = info_resp.json()
        assert info["status"] == "ready"
        assert info["modelId"] == "reefguard-xgb-noaa-crw-v31"
        assert info["indianRegionEvaluation"]["caveat"]
        assert (
            info["indianRegionEvaluation"]["global_holdout_evaluated_on_unseen_indian_sites"][
                "n_events"
            ]
            > 0
        )
        assert (
            info["lstmFeasibilityVerdict"]["empirical_verdict"]["decision"]
            == "DO_NOT_INTEGRATE_LSTM_BLEACHING_FORECAST"
        )
        preset_ids = {p["id"] for p in info["presetLocations"]}
        assert {"lakshadweep", "gulf_of_kutch", "gulf_of_mannar"}.issubset(preset_ids)

        # 2. First POST /assess with useCache=True -> live fetch once (cacheHit=False)
        req_payload = {
            "latitudeDeg": sample["latitude_deg"],
            "longitudeDeg": sample["longitude_deg"],
            "assessmentDate": sample["obs_date"],
            "useCache": True,
        }
        r1 = client.post("/api/v1/bleaching-risk/noaa/assess", json=req_payload)
        assert r1.status_code == 200, r1.text
        b1 = r1.json()
        assert b1["inputProvenance"]["cacheHit"] is False
        assert len(fetch_calls) == 1

        # 3. Second POST /assess with useCache=True -> cache hit (cacheHit=True), zero new fetches
        r2 = client.post("/api/v1/bleaching-risk/noaa/assess", json=req_payload)
        assert r2.status_code == 200, r2.text
        b2 = r2.json()
        assert b2["inputProvenance"]["cacheHit"] is True
        assert len(fetch_calls) == 1
        assert b2["predictedProbability"] == b1["predictedProbability"]
        assert b2["computedFeatures"] == b1["computedFeatures"]
        assert b2["additivityError"] < 1e-4

        # 4. Historical CoRTAD research endpoint preserved
        cortad_resp = client.get("/api/v1/research/bleaching-risk/evaluation")
        assert cortad_resp.status_code == 200, cortad_resp.text
        cortad = cortad_resp.json()
        assert cortad["liveIntegrationAllowed"] is False
        assert cortad["status"] == "experimental"
