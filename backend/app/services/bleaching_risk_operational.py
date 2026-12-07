"""Operational NOAA CRW v3.1 XGBoost + TreeExplainer SHAP bleaching risk service."""
from __future__ import annotations

from dataclasses import dataclass
import datetime as dt
import hashlib
import io
import json
import math
from pathlib import Path
import threading
import time
from typing import Any, Callable
from urllib.parse import quote, urlparse

import numpy as np
import pandas as pd
import requests
import shap
import xgboost as xgb

from app.config import Settings
from app.exceptions import AppError
from app.schemas.bleaching_risk_noaa import (
    NoaaBleachingAssessRequest,
    NoaaBleachingAssessResponse,
    NoaaBleachingModelInfoResponse,
    NoaaCrwInputProvenance,
    NoaaFeatureMetadataItem,
    NoaaPresetLocation,
    NoaaShapContribution,
)
from app.services.noaa_crw_features import (
    CORE_GRID_COLUMNS,
    CRW_COVERAGE_START_DATE,
    FEATURE_DESCRIPTIONS,
    FEATURE_NAMES,
    LOOKBACK_DAYS,
    CrwFeatureError,
    compute_features_from_daily_series,
    features_dict_to_vector,
    normalize_daily_crw_dataframe,
    snap_to_crw_grid,
    validate_assessment_date,
    validate_coordinates,
)

ALLOWED_ERDDAP_HOSTS: frozenset[str] = frozenset(
    {
        "pae-paha.pacioos.hawaii.edu",
        "oceanwatch.pifsc.noaa.gov",
    }
)

PACIOOS_DHW_5KM_URL = "https://pae-paha.pacioos.hawaii.edu/erddap/griddap/dhw_5km"
PACIOOS_VARIABLES: tuple[str, ...] = (
    "CRW_SST",
    "CRW_SSTANOMALY",
    "CRW_HOTSPOT",
    "CRW_DHW",
)

OCEANWATCH_BASE_URL = "https://oceanwatch.pifsc.noaa.gov/erddap/griddap"
OCEANWATCH_DATASETS: tuple[tuple[str, str, str], ...] = (
    ("CRW_sst_v3_1", "analysed_sst", "CRW_SST"),
    ("CRW_sst_anom_v1_0", "sea_surface_temperature_anomaly", "CRW_SSTANOMALY"),
    ("CRW_hs_v1_0", "hotspot", "CRW_HOTSPOT"),
    ("CRW_dhw_v1_0", "degree_heating_week", "CRW_DHW"),
)

PRESET_LOCATIONS: list[NoaaPresetLocation] = [
    NoaaPresetLocation(
        id="lakshadweep",
        label="Lakshadweep, India",
        latitude_deg=10.325,
        longitude_deg=72.875,
        region_note="Arabian Sea atolls · NOAA CRW 5 km monitoring area",
    ),
    NoaaPresetLocation(
        id="gulf_of_kutch",
        label="Gulf of Kutch, India",
        latitude_deg=22.225,
        longitude_deg=69.575,
        region_note="North-west India coastal reefs · NOAA CRW 5 km monitoring area",
    ),
    NoaaPresetLocation(
        id="gulf_of_mannar",
        label="Gulf of Mannar, India",
        latitude_deg=8.850,
        longitude_deg=78.975,
        region_note="South-east India biosphere reserve · NOAA CRW 5 km monitoring area",
    ),
]

OPERATIONAL_DISCLAIMER = (
    "Experimental NOAA CRW v3.1 5 km satellite decision-support model trained on BCO-DMO 773466 "
    "(van Woesik & Kratochwill 2022, CC-BY-4.0) paired with gridded NOAA Coral Reef Watch v3.1 SST, "
    "SSTA, HotSpot, and DHW series. Satellite 5 km skin temperature indicators do not measure "
    "in-situ colony micro-climate, benthic depth, turbidity, or coral mortality; outputs are "
    "model scores with scale_pos_weight recall emphasis, not calibrated ecological certainty."
)


@dataclass(frozen=True)
class GridSeriesFetchResult:
    daily_df: pd.DataFrame
    erddap_server: str
    erddap_dataset_ids: list[str]
    fetched_at: str
    cache_hit: bool


GridFetcherFn = Callable[
    [float, float, dt.date, dt.date],
    GridSeriesFetchResult | pd.DataFrame,
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _assert_allowlisted_erddap_url(url: str) -> None:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or host not in ALLOWED_ERDDAP_HOSTS:
        raise AppError(
            status_code=503,
            code="NOAA_CRW_ERDDAP_UNAVAILABLE",
            message="Refused non-allowlisted ERDDAP endpoint.",
        )


def _format_erddap_time(d: dt.date) -> str:
    return f"{d.isoformat()}T12:00:00Z"


def _build_pacioos_grid_url(
    t_start: dt.date, t_end: dt.date, grid_lat: float, grid_lon: float
) -> str:
    t0 = _format_erddap_time(t_start)
    t1 = _format_erddap_time(t_end)
    slice_spec = (
        f"[({t0}):1:({t1})]"
        f"[({grid_lat:.3f}):1:({grid_lat:.3f})]"
        f"[({grid_lon:.3f}):1:({grid_lon:.3f})]"
    )
    query = ",".join(f"{var}{slice_spec}" for var in PACIOOS_VARIABLES)
    url = f"{PACIOOS_DHW_5KM_URL}.csv?{quote(query, safe='()[]:,')}"
    _assert_allowlisted_erddap_url(url)
    return url


def _build_oceanwatch_var_url(
    ds_id: str,
    src_var: str,
    t_start: dt.date,
    t_end: dt.date,
    grid_lat: float,
    ow_lon: float,
) -> str:
    t0 = _format_erddap_time(t_start)
    t1 = _format_erddap_time(t_end)
    slice_spec = (
        f"[({t0}):1:({t1})]"
        f"[({grid_lat:.3f}):1:({grid_lat:.3f})]"
        f"[({ow_lon:.3f}):1:({ow_lon:.3f})]"
    )
    url = f"{OCEANWATCH_BASE_URL}/{ds_id}.csv?{quote(f'{src_var}{slice_spec}', safe='()[]:,')}"
    _assert_allowlisted_erddap_url(url)
    return url


def _parse_pacioos_csv(
    csv_text: str, grid_lat: float, grid_lon: float
) -> pd.DataFrame:
    raw_df = pd.read_csv(io.StringIO(csv_text), skiprows=[1])
    if raw_df.empty:
        return pd.DataFrame(columns=["time", *PACIOOS_VARIABLES])
    raw_df["lat_r"] = pd.to_numeric(raw_df["latitude"], errors="coerce").round(3)
    raw_df["lon_r"] = pd.to_numeric(raw_df["longitude"], errors="coerce").round(3)
    target_lat = round(float(grid_lat), 3)
    target_lon = round(float(grid_lon), 3)
    mask = (raw_df["lat_r"] == target_lat) & (raw_df["lon_r"] == target_lon)
    cols = ["time", *PACIOOS_VARIABLES]
    missing_cols = [c for c in cols if c not in raw_df.columns]
    if missing_cols:
        raise ValueError(f"PacIOOS ERDDAP CSV missing columns: {missing_cols}")
    return raw_df.loc[mask, cols].copy()


def _parse_oceanwatch_var_csv(
    csv_text: str,
    src_var: str,
    out_var: str,
    grid_lat: float,
    grid_lon: float,
) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(csv_text), skiprows=[1])
    if df.empty:
        return pd.DataFrame(columns=["time", "grid_lat", "grid_lon", out_var])
    df["grid_lat"] = pd.to_numeric(df["latitude"], errors="coerce").round(3)
    lon_360 = pd.to_numeric(df["longitude"], errors="coerce")
    df["grid_lon"] = ((lon_360 + 180.0) % 360.0 - 180.0).round(3)
    target_lat = round(float(grid_lat), 3)
    target_lon = round(float(grid_lon), 3)
    mask = (df["grid_lat"] == target_lat) & (df["grid_lon"] == target_lon)
    if src_var not in df.columns:
        raise ValueError(f"OceanWatch ERDDAP CSV missing column: {src_var}")
    return df.loc[mask, ["time", "grid_lat", "grid_lon", src_var]].rename(
        columns={src_var: out_var}
    )


class OperationalBleachingRiskService:
    """Thread-safe service for NOAA CRW v3.1 grid XGBoost + TreeExplainer SHAP inference."""

    def __init__(
        self,
        settings: Settings,
        *,
        grid_fetcher: GridFetcherFn | None = None,
    ) -> None:
        self._settings = settings
        self._grid_fetcher = grid_fetcher
        self._lock = threading.Lock()
        self._loaded = False
        self._booster: xgb.Booster | None = None
        self._explainer: shap.TreeExplainer | None = None
        self._manifest: dict[str, Any] | None = None
        self._feature_schema: dict[str, Any] | None = None
        self._verified_sha256: str | None = None

    def _model_dir(self) -> Path:
        return self._settings.xgboost_noaa_model_dir.resolve()

    def _artifact_dir(self) -> Path:
        return self._settings.xgboost_noaa_artifact_dir.resolve()

    def _cache_dir(self) -> Path:
        return self._settings.noaa_erddap_cache_dir.resolve()

    def verify_artifacts_on_disk(self) -> tuple[bool, str | None]:
        """Lightweight disk & SHA-256 verification without triggering heavy ERDDAP calls."""
        model_dir = self._model_dir()
        art_dir = self._artifact_dir()
        manifest_path = model_dir / "manifest.json"
        schema_path = model_dir / "feature_schema.json"
        ubj_path = model_dir / "model.ubj"
        eval_path = art_dir / "eval_metrics.json"
        audit_path = art_dir / "matching_audit.json"
        lstm_path = art_dir / "lstm_feasibility_report.json"

        required = [manifest_path, schema_path, ubj_path, eval_path, audit_path, lstm_path]
        if not all(p.is_file() for p in required):
            return False, "BLEACHING_RISK_NOAA_UNAVAILABLE"

        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            schema = json.loads(schema_path.read_text(encoding="utf-8"))
            expected_sha = str(manifest.get("model_sha256") or "").strip().lower()
            actual_sha = _sha256_file(ubj_path).lower()
            if not expected_sha or actual_sha != expected_sha:
                return False, "BLEACHING_RISK_NOAA_UNAVAILABLE"
            if list(manifest.get("feature_names") or []) != FEATURE_NAMES:
                return False, "BLEACHING_RISK_NOAA_UNAVAILABLE"
            if list(schema.get("feature_names") or []) != FEATURE_NAMES:
                return False, "BLEACHING_RISK_NOAA_UNAVAILABLE"
        except Exception:
            return False, "BLEACHING_RISK_NOAA_UNAVAILABLE"

        return True, None

    def _ensure_loaded(self) -> None:
        if self._loaded and self._booster is not None and self._explainer is not None:
            return
        with self._lock:
            if self._loaded and self._booster is not None and self._explainer is not None:
                return
            model_dir = self._model_dir()
            manifest_path = model_dir / "manifest.json"
            schema_path = model_dir / "feature_schema.json"
            ubj_path = model_dir / "model.ubj"

            if not manifest_path.is_file() or not schema_path.is_file() or not ubj_path.is_file():
                raise AppError(
                    status_code=503,
                    code="BLEACHING_RISK_NOAA_UNAVAILABLE",
                    message=(
                        "NOAA CRW v3.1 XGBoost model artifacts (model.ubj, manifest.json, "
                        "feature_schema.json) are not present on disk."
                    ),
                )

            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                schema = json.loads(schema_path.read_text(encoding="utf-8"))
                expected_sha = str(manifest.get("model_sha256") or "").strip().lower()
                actual_sha = _sha256_file(ubj_path).lower()
                if not expected_sha or actual_sha != expected_sha:
                    raise AppError(
                        status_code=503,
                        code="BLEACHING_RISK_NOAA_UNAVAILABLE",
                        message="NOAA CRW v3.1 XGBoost model.ubj failed SHA-256 verification.",
                    )
                if list(manifest.get("feature_names") or []) != FEATURE_NAMES:
                    raise AppError(
                        status_code=503,
                        code="BLEACHING_RISK_NOAA_UNAVAILABLE",
                        message="NOAA CRW v3.1 model manifest feature_names do not match shared contract.",
                    )
                if list(schema.get("feature_names") or []) != FEATURE_NAMES:
                    raise AppError(
                        status_code=503,
                        code="BLEACHING_RISK_NOAA_UNAVAILABLE",
                        message="NOAA CRW v3.1 feature_schema.json does not match shared contract.",
                    )

                booster = xgb.Booster()
                booster.load_model(str(ubj_path))
                booster.set_param({"nthread": 4})

                try:
                    explainer = shap.TreeExplainer(booster)
                except ValueError:
                    cfg = json.loads(booster.save_config())
                    raw_bs = cfg["learner"]["learner_model_param"]["base_score"]
                    if isinstance(raw_bs, str) and raw_bs.startswith("[") and raw_bs.endswith("]"):
                        cfg["learner"]["learner_model_param"]["base_score"] = raw_bs.strip("[]")
                        booster.load_config(json.dumps(cfg))
                    explainer = shap.TreeExplainer(booster)
            except AppError:
                raise
            except Exception as exc:
                raise AppError(
                    status_code=503,
                    code="BLEACHING_RISK_NOAA_UNAVAILABLE",
                    message=f"Failed to load NOAA CRW v3.1 XGBoost/SHAP model: {type(exc).__name__}",
                ) from exc

            self._manifest = manifest
            self._feature_schema = schema
            self._verified_sha256 = actual_sha
            self._booster = booster
            self._explainer = explainer
            self._loaded = True

    def get_model_info(self) -> NoaaBleachingModelInfoResponse:
        self._ensure_loaded()
        assert self._manifest is not None
        assert self._verified_sha256 is not None

        art_dir = self._artifact_dir()
        eval_path = art_dir / "eval_metrics.json"
        audit_path = art_dir / "matching_audit.json"
        lstm_path = art_dir / "lstm_feasibility_report.json"

        if not eval_path.is_file() or not audit_path.is_file() or not lstm_path.is_file():
            raise AppError(
                status_code=503,
                code="BLEACHING_RISK_NOAA_UNAVAILABLE",
                message=(
                    "NOAA CRW v3.1 evaluation artifacts (eval_metrics.json, matching_audit.json, "
                    "lstm_feasibility_report.json) are missing on disk."
                ),
            )

        try:
            eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
            audit_data = json.loads(audit_path.read_text(encoding="utf-8"))
            lstm_data = json.loads(lstm_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise AppError(
                status_code=503,
                code="BLEACHING_RISK_NOAA_UNAVAILABLE",
                message=f"Failed to read NOAA CRW evaluation JSON artifacts: {type(exc).__name__}",
            ) from exc

        feature_schema = [
            NoaaFeatureMetadataItem(
                name=fname,
                unit=FEATURE_DESCRIPTIONS[fname]["unit"],
                description=FEATURE_DESCRIPTIONS[fname]["description"],
            )
            for fname in FEATURE_NAMES
        ]

        matching_outcomes = audit_data.get("matching_outcomes", {})
        indian_matching = audit_data.get("indian_region_matching", {})
        bcodmo_source = audit_data.get("bcodmo_source", {})
        erddap_source = audit_data.get("erddap_source", {})

        matching_audit_summary: dict[str, Any] = {
            "bcodmo_raw_rows": bcodmo_source.get("raw_csv_rows"),
            "deduplicated_site_date_events": bcodmo_source.get("deduplicated_site_date_events"),
            "eligible_events": bcodmo_source.get("eligible_events"),
            "matched_valid_events": matching_outcomes.get("matched_valid_events"),
            "matched_unique_sites": matching_outcomes.get("matched_unique_sites"),
            "matched_positive_events": matching_outcomes.get("matched_positive_events"),
            "matched_positive_rate_pct": matching_outcomes.get("matched_positive_rate_pct"),
            "coverage_rate_of_selected_pct": matching_outcomes.get("coverage_rate_of_selected_pct"),
            "land_pixel_exclusions": matching_outcomes.get("land_pixel_exclusions"),
            "insufficient_history_exclusions": matching_outcomes.get("insufficient_history_exclusions"),
            "matched_grid_distance_km": matching_outcomes.get("matched_grid_distance_km"),
            "date_precision_matched": matching_outcomes.get("date_precision_matched"),
            "era_counts_matched": matching_outcomes.get("era_counts_matched"),
            "indian_region_matching": indian_matching,
            "erddap_mirrors": self._manifest.get("dataset", {}).get("erddap_mirrors", []),
            "erddap_probe": erddap_source.get("probe"),
        }

        lstm_verdict: dict[str, Any] = {
            "empirical_verdict": lstm_data.get("empirical_verdict", {}),
            "longitudinal_survey_density_audit": lstm_data.get(
                "longitudinal_survey_density_audit", {}
            ),
            "lead_time_crw_forecasting_experiments": lstm_data.get(
                "lead_time_crw_forecasting_experiments", {}
            ),
        }

        return NoaaBleachingModelInfoResponse(
            model_id=str(self._manifest["model_id"]),
            model_format=str(self._manifest["model_format"]),
            model_sha256=self._verified_sha256,
            task_name=str(self._manifest["task"]["name"]),
            status="ready",
            decision_threshold=0.5,
            dataset_provenance=dict(self._manifest.get("dataset", {})),
            feature_schema=feature_schema,
            site_grouped_evaluation=eval_data.get("site_grouped_evaluation", {}),
            chronological_evaluation=eval_data.get("chronological_evaluation", {}),
            indian_region_evaluation=eval_data.get("indian_region_evaluation", {}),
            matching_audit_summary=matching_audit_summary,
            lstm_feasibility_verdict=lstm_verdict,
            preset_locations=PRESET_LOCATIONS,
            limitations=[str(x) for x in self._manifest.get("limitations", [])],
            disclaimer=OPERATIONAL_DISCLAIMER,
        )

    def _cache_file_path(
        self, grid_lat: float, grid_lon: float, assessment_date: dt.date
    ) -> Path:
        cache_dir = self._cache_dir()
        filename = f"crw_{grid_lat:+.3f}_{grid_lon:+.3f}_{assessment_date.isoformat()}.json"
        candidate = (cache_dir / filename).resolve()
        if not candidate.is_relative_to(cache_dir):
            raise AppError(
                status_code=500,
                code="INTERNAL_SERVER_ERROR",
                message="Invalid cache path resolution.",
            )
        return candidate

    def _read_valid_cache(
        self,
        grid_lat: float,
        grid_lon: float,
        assessment_date: dt.date,
        *,
        today_utc: dt.date,
    ) -> GridSeriesFetchResult | None:
        cache_path = self._cache_file_path(grid_lat, grid_lon, assessment_date)
        if not cache_path.is_file():
            return None
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            fetched_at = str(payload["fetched_at"])
            fetched_dt = dt.datetime.fromisoformat(fetched_at.replace("Z", "+00:00"))
            age_seconds = (
                dt.datetime.now(dt.timezone.utc) - fetched_dt.astimezone(dt.timezone.utc)
            ).total_seconds()
            # Recent (<14d) satellite products can receive delayed updates; historical dates are stable.
            ttl_seconds = (
                float(self._settings.climate_cache_ttl_seconds)
                if (today_utc - assessment_date).days <= 14
                else 30.0 * 86400.0
            )
            if age_seconds > ttl_seconds:
                return None

            rows = payload.get("rows", [])
            df = pd.DataFrame(rows)
            return GridSeriesFetchResult(
                daily_df=df,
                erddap_server=str(payload["erddap_server"]),
                erddap_dataset_ids=[str(x) for x in payload["erddap_dataset_ids"]],
                fetched_at=fetched_at,
                cache_hit=True,
            )
        except Exception:
            return None

    def _write_cache(
        self,
        grid_lat: float,
        grid_lon: float,
        assessment_date: dt.date,
        result: GridSeriesFetchResult,
    ) -> None:
        try:
            cache_dir = self._cache_dir()
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_path = self._cache_file_path(grid_lat, grid_lon, assessment_date)

            norm_df = normalize_daily_crw_dataframe(result.daily_df)
            rows: list[dict[str, Any]] = []
            for ts, row in norm_df.iterrows():
                rows.append(
                    {
                        "date": ts.date().isoformat(),
                        "sst_c": None if pd.isna(row["sst_c"]) else float(row["sst_c"]),
                        "ssta_c": None if pd.isna(row["ssta_c"]) else float(row["ssta_c"]),
                        "hotspot_c": None
                        if pd.isna(row["hotspot_c"])
                        else float(row["hotspot_c"]),
                        "dhw_c_weeks": None
                        if pd.isna(row["dhw_c_weeks"])
                        else float(row["dhw_c_weeks"]),
                    }
                )

            payload = {
                "grid_lat": grid_lat,
                "grid_lon": grid_lon,
                "assessment_date": assessment_date.isoformat(),
                "erddap_server": result.erddap_server,
                "erddap_dataset_ids": result.erddap_dataset_ids,
                "fetched_at": result.fetched_at,
                "rows": rows,
            }
            tmp_path = cache_dir / f".tmp_{cache_path.name}.{threading.get_ident()}"
            tmp_path.write_text(json.dumps(payload), encoding="utf-8")
            tmp_path.replace(cache_path)
        except Exception:
            # Caching failure must never break a valid live assessment
            pass

    def _fetch_pacioos_single_cell(
        self,
        session: requests.Session,
        grid_lat: float,
        grid_lon: float,
        t_start: dt.date,
        t_end: dt.date,
    ) -> GridSeriesFetchResult:
        url = _build_pacioos_grid_url(t_start, t_end, grid_lat, grid_lon)
        timeout = self._settings.noaa_erddap_timeout_seconds
        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                resp = session.get(url, timeout=timeout)
                if resp.status_code == 200:
                    df = _parse_pacioos_csv(resp.text, grid_lat, grid_lon)
                    return GridSeriesFetchResult(
                        daily_df=df,
                        erddap_server="https://pae-paha.pacioos.hawaii.edu/erddap",
                        erddap_dataset_ids=["dhw_5km"],
                        fetched_at=dt.datetime.now(dt.timezone.utc).isoformat(),
                        cache_hit=False,
                    )
                last_exc = RuntimeError(f"HTTP {resp.status_code}")
                if resp.status_code in (429, 500, 502, 503, 504) and attempt == 0:
                    time.sleep(0.5)
                    continue
                break
            except Exception as exc:
                last_exc = exc
                if attempt == 0:
                    time.sleep(0.5)
        raise RuntimeError(f"PacIOOS ERDDAP unavailable: {type(last_exc).__name__}")

    def _fetch_oceanwatch_single_cell(
        self,
        session: requests.Session,
        grid_lat: float,
        grid_lon: float,
        t_start: dt.date,
        t_end: dt.date,
    ) -> GridSeriesFetchResult:
        ow_lon = round((grid_lon + 360.0) % 360.0, 3)
        timeout = self._settings.noaa_erddap_timeout_seconds
        dfs: list[pd.DataFrame] = []
        for ds_id, src_var, out_var in OCEANWATCH_DATASETS:
            url = _build_oceanwatch_var_url(
                ds_id, src_var, t_start, t_end, grid_lat, ow_lon
            )
            resp_text: str | None = None
            last_exc: Exception | None = None
            for attempt in range(2):
                try:
                    resp = session.get(url, timeout=timeout)
                    if resp.status_code == 200:
                        resp_text = resp.text
                        break
                    last_exc = RuntimeError(f"HTTP {resp.status_code}")
                    if resp.status_code in (429, 500, 502, 503, 504) and attempt == 0:
                        time.sleep(0.5)
                        continue
                    break
                except Exception as exc:
                    last_exc = exc
                    if attempt == 0:
                        time.sleep(0.5)
            if resp_text is None:
                raise RuntimeError(
                    f"OceanWatch ERDDAP {ds_id} unavailable: {type(last_exc).__name__}"
                )
            dfs.append(
                _parse_oceanwatch_var_csv(
                    resp_text, src_var, out_var, grid_lat, grid_lon
                )
            )

        merged = dfs[0]
        for nxt in dfs[1:]:
            merged = merged.merge(nxt, on=["time", "grid_lat", "grid_lon"], how="inner")
        return GridSeriesFetchResult(
            daily_df=merged[
                ["time", "CRW_SST", "CRW_SSTANOMALY", "CRW_HOTSPOT", "CRW_DHW"]
            ].copy(),
            erddap_server="https://oceanwatch.pifsc.noaa.gov/erddap",
            erddap_dataset_ids=[ds for ds, _, _ in OCEANWATCH_DATASETS],
            fetched_at=dt.datetime.now(dt.timezone.utc).isoformat(),
            cache_hit=False,
        )

    def _fetch_erddap_series(
        self,
        grid_lat: float,
        grid_lon: float,
        t_start: dt.date,
        assessment_date: dt.date,
        *,
        use_cache: bool,
        today_utc: dt.date,
        grid_fetcher: GridFetcherFn | None = None,
    ) -> GridSeriesFetchResult:
        active_fetcher = grid_fetcher or self._grid_fetcher
        if active_fetcher is not None:
            raw = active_fetcher(grid_lat, grid_lon, t_start, assessment_date)
            if isinstance(raw, GridSeriesFetchResult):
                return raw
            return GridSeriesFetchResult(
                daily_df=raw,
                erddap_server="injected-grid-fetcher",
                erddap_dataset_ids=["dhw_5km"],
                fetched_at=dt.datetime.now(dt.timezone.utc).isoformat(),
                cache_hit=False,
            )

        if use_cache:
            cached = self._read_valid_cache(
                grid_lat, grid_lon, assessment_date, today_utc=today_utc
            )
            if cached is not None:
                return cached

        with requests.Session() as session:
            session.headers.update(
                {
                    "User-Agent": "ReefGuard-AI/0.3 (NOAA CRW v3.1 grid assessment)",
                    "Accept-Encoding": "gzip, deflate",
                }
            )
            errors: list[str] = []
            try:
                res = self._fetch_pacioos_single_cell(
                    session, grid_lat, grid_lon, t_start, assessment_date
                )
                self._write_cache(grid_lat, grid_lon, assessment_date, res)
                return res
            except Exception as exc:
                errors.append(str(exc))

            try:
                res = self._fetch_oceanwatch_single_cell(
                    session, grid_lat, grid_lon, t_start, assessment_date
                )
                self._write_cache(grid_lat, grid_lon, assessment_date, res)
                return res
            except Exception as exc:
                errors.append(str(exc))

        raise AppError(
            status_code=503,
            code="NOAA_CRW_ERDDAP_UNAVAILABLE",
            message=(
                "Live NOAA CRW v3.1 ERDDAP servers (PacIOOS and OceanWatch) could not return data "
                f"for grid cell ({grid_lat:.3f}, {grid_lon:.3f}) ending {assessment_date.isoformat()}, "
                "and no valid local cache was available. Note that near-real-time CRW v3.1 satellite "
                "products typically lag UTC today by 1–3 days."
            ),
        )

    def assess(
        self,
        payload: NoaaBleachingAssessRequest,
        *,
        today_utc: dt.date | None = None,
        grid_fetcher: GridFetcherFn | None = None,
    ) -> NoaaBleachingAssessResponse:
        self._ensure_loaded()
        assert self._manifest is not None
        assert self._booster is not None
        assert self._explainer is not None
        assert self._verified_sha256 is not None

        ref_today = today_utc or dt.datetime.now(dt.timezone.utc).date()

        try:
            lat, lon = validate_coordinates(payload.latitude_deg, payload.longitude_deg)
            raw_date = (
                payload.assessment_date
                if payload.assessment_date is not None
                else (ref_today - dt.timedelta(days=2))
            )
            obs_date = validate_assessment_date(raw_date, today_utc=ref_today)
            grid_lat, grid_lon, grid_dist_km = snap_to_crw_grid(lat, lon)
        except CrwFeatureError as exc:
            raise AppError(
                status_code=422,
                code=exc.error_code,
                message=exc.message,
                field=exc.field,
            ) from exc

        t_start = max(
            CRW_COVERAGE_START_DATE,
            obs_date - dt.timedelta(days=LOOKBACK_DAYS - 1),
        )

        fetch_res = self._fetch_erddap_series(
            grid_lat,
            grid_lon,
            t_start,
            obs_date,
            use_cache=payload.use_cache,
            today_utc=ref_today,
            grid_fetcher=grid_fetcher,
        )

        try:
            features = compute_features_from_daily_series(
                fetch_res.daily_df,
                lat,
                lon,
                obs_date,
                today_utc=ref_today,
            )
        except CrwFeatureError as exc:
            raise AppError(
                status_code=422,
                code=exc.error_code,
                message=exc.message,
                field=exc.field,
            ) from exc

        norm_df = normalize_daily_crw_dataframe(fetch_res.daily_df)
        obs_ts = pd.Timestamp(obs_date)
        start_ts = obs_ts - pd.Timedelta(days=LOOKBACK_DAYS - 1)
        window_df = norm_df.loc[(norm_df.index >= start_ts) & (norm_df.index <= obs_ts)]
        history_days_used = int(window_df[list(CORE_GRID_COLUMNS)].notna().all(axis=1).sum())
        valid_days_84d = int(round(features["valid_days_84d"]))

        vec = features_dict_to_vector(features).reshape(1, -1)
        with self._lock:
            dmat = xgb.DMatrix(vec, feature_names=FEATURE_NAMES, missing=np.nan)
            prob = float(self._booster.predict(dmat)[0])
            margin = float(self._booster.predict(dmat, output_margin=True)[0])
            shap_arr = np.asarray(self._explainer.shap_values(vec), dtype=np.float64)[0]
            base_val = float(np.ravel(self._explainer.expected_value)[0])

        prob = max(0.0, min(1.0, prob))
        shap_sum = float(np.sum(shap_arr))
        additivity_err = float(abs((base_val + shap_sum) - margin))

        if prob >= 0.70:
            risk_category = "high"
        elif prob >= 0.35:
            risk_category = "moderate"
        else:
            risk_category = "low"

        contributions: list[NoaaShapContribution] = []
        for idx, fname in enumerate(FEATURE_NAMES):
            sv = float(shap_arr[idx])
            if not math.isfinite(sv):
                sv = 0.0
            if sv > 1e-6:
                direction = "increases_risk"
            elif sv < -1e-6:
                direction = "decreases_risk"
            else:
                direction = "neutral"
            contributions.append(
                NoaaShapContribution(
                    feature=fname,
                    value=features[fname],
                    shap_value=round(sv, 6),
                    abs_shap_value=round(abs(sv), 6),
                    direction=direction,  # type: ignore[arg-type]
                    unit=FEATURE_DESCRIPTIONS[fname]["unit"],
                    description=FEATURE_DESCRIPTIONS[fname]["description"],
                )
            )
        contributions.sort(key=lambda c: c.abs_shap_value, reverse=True)

        warnings: list[str] = [
            "Predicted probability uses scale_pos_weight recall balancing on historical BCO-DMO 773466 events and is not calibrated ecological certainty.",
            f"Satellite 5 km CRW grid pixel ({grid_lat:.3f}, {grid_lon:.3f}) is {grid_dist_km:.2f} km from query coordinate ({lat:.4f}, {lon:.4f}).",
        ]
        if valid_days_84d < 84:
            warnings.append(
                f"84-day trailing satellite window had {valid_days_84d}/84 valid ocean observations (cloud/gap masking)."
            )
        if not (4.0 <= lat <= 25.0 and 65.0 <= lon <= 95.0):
            warnings.append(
                "Query coordinates lie outside the Indian Ocean evaluation box (4–25°N, 65–95°E); refer to global benchmark metrics."
            )

        provenance = NoaaCrwInputProvenance(
            erddap_dataset_ids=fetch_res.erddap_dataset_ids,
            erddap_server=fetch_res.erddap_server,
            matched_grid_lat=grid_lat,
            matched_grid_lon=grid_lon,
            grid_distance_km=grid_dist_km,
            assessment_date=obs_date.isoformat(),
            fetched_at=fetch_res.fetched_at,
            cache_hit=fetch_res.cache_hit,
            history_days_used=history_days_used,
            valid_days_84d=valid_days_84d,
        )

        return NoaaBleachingAssessResponse(
            model_id=str(self._manifest["model_id"]),
            model_format=str(self._manifest["model_format"]),
            model_sha256=self._verified_sha256,
            task_name=str(self._manifest["task"]["name"]),
            predicted_probability=round(prob, 6),
            predicted_label=1 if prob >= 0.5 else 0,
            decision_threshold=0.5,
            risk_category=risk_category,  # type: ignore[arg-type]
            raw_margin=round(margin, 6),
            shap_base_value=round(base_val, 6),
            shap_sum=round(shap_sum, 6),
            additivity_error=additivity_err,
            contributions=contributions,
            computed_features=features,
            input_provenance=provenance,
            warnings=warnings,
            limitations=[str(x) for x in self._manifest.get("limitations", [])],
            disclaimer=OPERATIONAL_DISCLAIMER,
        )


_SERVICE_CACHE_LOCK = threading.Lock()
_SERVICE_CACHE: dict[tuple[str, str, str], OperationalBleachingRiskService] = {}


def get_cached_operational_bleaching_risk_service(
    settings: Settings,
) -> OperationalBleachingRiskService:
    key = (
        str(settings.xgboost_noaa_model_dir.resolve()),
        str(settings.xgboost_noaa_artifact_dir.resolve()),
        str(settings.noaa_erddap_cache_dir.resolve()),
    )
    with _SERVICE_CACHE_LOCK:
        svc = _SERVICE_CACHE.get(key)
        if svc is None:
            svc = OperationalBleachingRiskService(settings)
            _SERVICE_CACHE[key] = svc
        return svc
