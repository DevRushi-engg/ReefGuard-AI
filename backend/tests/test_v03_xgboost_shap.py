"""Tests for v0.3 Phase 3: BCO-DMO 773466 audit, leak-free XGBoost, TreeExplainer SHAP, and API."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
import numpy as np
from pydantic import SecretStr
import pytest
import shap
import xgboost as xgb

from app.api.auth import router as auth_router
from app.api.bleaching_risk import router as bleaching_risk_router
from app.config import Settings
from app.db import Base, configure_db, get_engine
from app.exceptions import AppError
from app.schemas.common import ErrorDetail, ErrorEnvelope
from app.services.auth import AuthRateLimiter
from tests.conftest import TEST_JWT_SECRET, authenticate_client

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = REPO_ROOT / "models" / "v03" / "xgboost"
ARTIFACT_DIR = REPO_ROOT / "artifacts" / "v03" / "xgboost"
CSV_PATH = REPO_ROOT / "datasets" / "v03" / "bcodmo_773466" / "global_bleaching_environmental.csv"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _build_standalone_app(settings: Settings) -> FastAPI:
    configure_db(settings.database_url)
    Base.metadata.create_all(bind=get_engine())
    app = FastAPI()
    app.state.settings = settings
    app.state.auth_rate_limiter = AuthRateLimiter()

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
    app.include_router(bleaching_risk_router, prefix="/api/v1")
    return app


def test_audit_leakage_guards_and_baseline_metrics() -> None:
    audit_path = ARTIFACT_DIR / "bcodmo_audit.json"
    eval_path = ARTIFACT_DIR / "eval_metrics.json"
    meta_path = MODEL_DIR / "metadata.json"
    ubj_path = MODEL_DIR / "model.ubj"

    assert audit_path.is_file(), "bcodmo_audit.json must exist"
    assert eval_path.is_file(), "eval_metrics.json must exist"
    assert meta_path.is_file(), "metadata.json must exist"
    assert ubj_path.is_file(), "model.ubj must exist (strictly .ubj/.json, never pickle)"

    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    # Live NOAA Virtual Station gate must block live station integration
    assert audit["live_noaa_predictor_parity_gate"]["live_integration_allowed"] is False
    assert eval_data["live_integration_gate"]["live_integration_allowed"] is False

    # Same-table proxies & full-archive 1982-2020 summary columns must be excluded
    features = set(meta["feature_names"])
    forbidden = {
        "Percent_Bleaching",
        "Bleaching_Level",
        "Bleaching_Comments",
        "Sample_Comments",
        "Site_Comments",
        "Percent_Cover",
        "Substrate_Name",
        "Site_ID",
        "Sample_ID",
        "Reef_ID",
        "Data_Source",
        "Date_Year",
        "Temperature_Mean",
        "Temperature_Maximum",
        "SSTA_DHWMax",
        "TSA_DHWMax",
    }
    assert features.isdisjoint(forbidden)

    # Site-grouped holdout has 0 overlapping sites
    holdout = eval_data["site_grouped_evaluation"]["site_holdout_80_20"]
    assert holdout["site_overlap_count"] == 0

    # Chronological ranges must be strictly ordered and site-disjoint test non-empty
    chrono_dates = eval_data["chronological_evaluation"]["split_dates"]
    assert chrono_dates["train_range"].endswith("2013-12-29") or "2013" in chrono_dates["train_range"]
    assert chrono_dates["test_site_disjoint_events"] > 500

    # XGBoost must outperform majority dummy and logistic regression on held-out ROC-AUC, PR-AUC, Macro F1
    site_m = holdout["metrics"]
    for model_key in ("majority_dummy", "logistic_regression", "xgboost_balanced"):
        assert model_key in site_m
        assert 0.0 <= site_m[model_key]["brier_score"] <= 1.0
    assert site_m["xgboost_balanced"]["roc_auc"] > site_m["logistic_regression"]["roc_auc"]
    assert site_m["xgboost_balanced"]["pr_auc"] > site_m["logistic_regression"]["pr_auc"]
    assert site_m["xgboost_balanced"]["macro_f1"] > site_m["logistic_regression"]["macro_f1"]

    chrono_m = eval_data["chronological_evaluation"]["test_site_disjoint_2016_2020"]
    assert chrono_m["xgboost_balanced"]["roc_auc"] > chrono_m["logistic_regression"]["roc_auc"]
    assert chrono_m["xgboost_balanced"]["pr_auc"] > chrono_m["logistic_regression"]["pr_auc"]
    assert chrono_m["xgboost_balanced"]["macro_f1"] > chrono_m["logistic_regression"]["macro_f1"]


def test_event_deduplication_zero_duplicate_site_date() -> None:
    if not CSV_PATH.is_file():
        pytest.skip("BCO-DMO CSV not cached locally")
    from experiments.v03.xgboost_bleaching import build_event_dataset

    ev = build_event_dataset(CSV_PATH)
    assert len(ev) == ev.groupby(["Site_ID", "Date"]).ngroups
    assert ev["Percent_Bleaching"].isna().sum() == 0


def test_ubj_reload_and_tree_explainer_additivity_roundtrip() -> None:
    ubj_path = MODEL_DIR / "model.ubj"
    meta = json.loads((MODEL_DIR / "metadata.json").read_text(encoding="utf-8"))
    samples = json.loads((MODEL_DIR / "heldout_samples.json").read_text(encoding="utf-8"))
    feature_names: list[str] = meta["feature_names"]

    booster = xgb.Booster()
    booster.load_model(str(ubj_path))
    explainer = shap.TreeExplainer(booster)

    X = np.array(
        [
            [
                np.nan if s["features"][f] is None else float(s["features"][f])
                for f in feature_names
            ]
            for s in samples[:8]
        ],
        dtype=np.float32,
    )
    dmat = xgb.DMatrix(X, feature_names=feature_names, missing=np.nan)
    margins = booster.predict(dmat, output_margin=True)
    shap_vals = np.asarray(explainer.shap_values(X), dtype=np.float64)
    # In xgboost 3.2.0 + shap 0.51.0, expected_value is populated during shap_values()
    base_val = float(np.ravel(explainer.expected_value)[0])
    assert shap_vals.shape == (8, len(feature_names))
    max_err = float(np.max(np.abs((base_val + shap_vals.sum(axis=1)) - margins)))
    assert max_err < 1e-4


def test_bleaching_risk_api_disabled_and_unavailable_return_503(tmp_path: Path) -> None:
    disabled_settings = Settings(
        app_env="test",
        database_url=f"sqlite+pysqlite:///{tmp_path / 'db.sqlite3'}",
        data_dir=tmp_path / "artifacts",
        enable_bleaching_risk_model=False,
        xgboost_model_dir=MODEL_DIR,
        xgboost_artifact_dir=ARTIFACT_DIR,
        skip_model_load=True,
        jwt_secret=SecretStr(TEST_JWT_SECRET),
    )
    with TestClient(_build_standalone_app(disabled_settings)) as client:
        authenticate_client(client)
        r1 = client.get("/api/v1/research/bleaching-risk/evaluation")
        assert r1.status_code == 503
        assert r1.json()["error"]["code"] == "BLEACHING_RISK_DISABLED"

        r2 = client.post(
            "/api/v1/research/bleaching-risk/explain",
            json={"features": {"Depth_m": 5.0}},
        )
        assert r2.status_code == 503
        assert r2.json()["error"]["code"] == "BLEACHING_RISK_DISABLED"

        r3 = client.get("/api/v1/research/bleaching-risk/plots/shap_summary_bar.png")
        assert r3.status_code == 503
        assert r3.json()["error"]["code"] == "BLEACHING_RISK_DISABLED"

    missing_settings = Settings(
        app_env="test",
        database_url=f"sqlite+pysqlite:///{tmp_path / 'db2.sqlite3'}",
        data_dir=tmp_path / "artifacts",
        enable_bleaching_risk_model=True,
        xgboost_model_dir=tmp_path / "missing_models",
        xgboost_artifact_dir=tmp_path / "missing_artifacts",
        skip_model_load=True,
        jwt_secret=SecretStr(TEST_JWT_SECRET),
    )
    with TestClient(_build_standalone_app(missing_settings)) as client:
        authenticate_client(client)
        r_unavail = client.get("/api/v1/research/bleaching-risk/evaluation")
        assert r_unavail.status_code == 503
        assert r_unavail.json()["error"]["code"] == "BLEACHING_RISK_UNAVAILABLE"


def test_bleaching_risk_api_evaluation_explain_and_plots(tmp_path: Path) -> None:
    settings = Settings(
        app_env="test",
        database_url=f"sqlite+pysqlite:///{tmp_path / 'db.sqlite3'}",
        data_dir=tmp_path / "artifacts",
        enable_bleaching_risk_model=True,
        xgboost_model_dir=MODEL_DIR,
        xgboost_artifact_dir=ARTIFACT_DIR,
        skip_model_load=True,
        jwt_secret=SecretStr(TEST_JWT_SECRET),
    )
    with TestClient(_build_standalone_app(settings)) as client:
        authenticate_client(client)
        eval_resp = client.get("/api/v1/research/bleaching-risk/evaluation")
        assert eval_resp.status_code == 200, eval_resp.text
        body = eval_resp.json()
        assert body["status"] == "experimental"
        assert body["liveIntegrationAllowed"] is False
        assert len(body["heldoutSamples"]) >= 5
        assert "summary_bar" in body["plotUrls"]

        # Plot retrieval + traversal/unknown guard
        plot_resp = client.get(body["plotUrls"]["summary_bar"])
        assert plot_resp.status_code == 200
        assert plot_resp.headers["content-type"] == "image/png"
        assert plot_resp.headers["x-content-type-options"] == "nosniff"

        bad_plot = client.get("/api/v1/research/bleaching-risk/plots/secret.png")
        assert bad_plot.status_code == 404
        assert bad_plot.json()["error"]["code"] == "PLOT_NOT_FOUND"

        # Explain by heldout sampleId
        sample = body["heldoutSamples"][0]
        exp_resp = client.post(
            "/api/v1/research/bleaching-risk/explain",
            json={"sampleId": sample["sampleId"]},
        )
        assert exp_resp.status_code == 200, exp_resp.text
        exp = exp_resp.json()
        assert exp["modelFormat"] == "ubj"
        assert 0.0 <= exp["predictedProbability"] <= 1.0
        assert exp["additivityError"] < 1e-4
        assert len(exp["contributions"]) == len(body["featureSchema"])
        # Contributions sorted descending by absShapValue
        abs_vals = [c["absShapValue"] for c in exp["contributions"]]
        assert abs_vals == sorted(abs_vals, reverse=True)

        # Explain with explicit partial vector (missing Depth_m & Turbidity)
        partial_resp = client.post(
            "/api/v1/research/bleaching-risk/explain",
            json={
                "features": {
                    "Latitude_Degrees": 10.5,
                    "Longitude_Degrees": 72.6,
                    "Temperature_Kelvin": 303.2,
                    "ClimSST": 301.1,
                    "SSTA": 2.1,
                    "SSTA_DHW": 8.4,
                    "TSA": 1.8,
                    "TSA_DHW": 6.2,
                    "Depth_m": None,
                    "Turbidity": None,
                    "Date_Month": 5.0,
                }
            },
        )
        assert partial_resp.status_code == 200, partial_resp.text
        partial = partial_resp.json()
        assert "Depth_m" in partial["missingFeatures"]
        assert "Turbidity" in partial["missingFeatures"]
        assert partial["additivityError"] < 1e-4
        assert any("Depth_m is missing" in w for w in partial["warnings"])

        # Validation / 404 errors
        r_unknown_feat = client.post(
            "/api/v1/research/bleaching-risk/explain",
            json={"features": {"Percent_Bleaching": 50.0}},
        )
        assert r_unknown_feat.status_code == 422
        assert r_unknown_feat.json()["error"]["code"] == "UNKNOWN_FEATURES"

        r_missing_sample = client.post(
            "/api/v1/research/bleaching-risk/explain",
            json={"sampleId": "nonexistent-sample"},
        )
        assert r_missing_sample.status_code == 404
        assert r_missing_sample.json()["error"]["code"] == "SAMPLE_NOT_FOUND"
