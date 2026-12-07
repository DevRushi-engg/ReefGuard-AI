"""Shared training & inference feature contract for NOAA CRW v3.1 bleaching risk model.

This module MUST remain pure Python + NumPy + Pandas (zero web/DB/HTTP dependencies)
so that both ``experiments/v03/xgboost_noaa_crw.py`` and runtime operational inference
(``backend/app/services/bleaching_risk_operational.py``) compute bit-identical features
from daily NOAA CRW v3.1 5 km gridded series.

Strict scientific & truthfulness invariants:
- Lookback window is strictly ``[assessment_date - 89d .. assessment_date]`` (90 days).
- Zero observations with ``date > assessment_date`` are ever read.
- Land pixels / missing current-day grid cells raise ``NoOceanPixelDataError``.
- Future dates (``assessment_date > today_utc``) raise ``FutureDateError``.
- Insufficient 84-day history raises ``InsufficientHistoryError``.
- No synthetic defaults, zero-filling, or Virtual Station polygon substitution.
"""
from __future__ import annotations

import datetime as dt
import math
from typing import Any

import numpy as np
import pandas as pd

# NOAA CRW v3.1 5 km grid specification (0.05 deg centers at ...025, ...075, ...)
CRW_GRID_STEP_DEG = 0.05
CRW_GRID_ORIGIN_DEG = 0.025
CRW_ERDDAP_DATASET_ID = "dhw_5km"
CRW_ERDDAP_PRODUCT_VERSION = "3.1"
CRW_COVERAGE_START_DATE = dt.date(1985, 4, 1)
CRW_MIN_HISTORY_READY_DATE = dt.date(1985, 6, 29)  # >= 90 days after 1985-04-01

LOOKBACK_DAYS = 90
WINDOW_84D = 84
WINDOW_30D = 30
WINDOW_7D = 7
TREND_LAG_DAYS = 14

MIN_VALID_DAYS_84D = 60
MIN_VALID_DAYS_30D = 20
MIN_VALID_DAYS_7D = 5

CORE_GRID_COLUMNS: tuple[str, ...] = (
    "sst_c",
    "ssta_c",
    "hotspot_c",
    "dhw_c_weeks",
)

FEATURE_NAMES: list[str] = [
    # Current-day CRW v3.1 grid cell values (date == assessment_date)
    "sst_c",
    "ssta_c",
    "hotspot_c",
    "dhw_c_weeks",
    # Backward-only rolling statistics (date <= assessment_date)
    "sst_mean_7d",
    "sst_std_7d",
    "sst_max_30d",
    "ssta_mean_30d",
    "ssta_max_30d",
    "hotspot_days_gt0_30d",
    "hotspot_max_30d",
    "dhw_max_84d",
    "dhw_trend_14d",
    "sst_anomaly_trend_14d",
    # Spatial, seasonal & observation-coverage descriptors
    "latitude_deg",
    "longitude_deg",
    "doy_sin",
    "doy_cos",
    "valid_days_84d",
]

FEATURE_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "sst_c": {
        "unit": "deg_C",
        "description": "NOAA CRW v3.1 5 km daily CoralTemp SST at assessment date",
    },
    "ssta_c": {
        "unit": "deg_C",
        "description": "NOAA CRW v3.1 5 km daily SST anomaly relative to daily climatology",
    },
    "hotspot_c": {
        "unit": "deg_C",
        "description": "NOAA CRW v3.1 5 km Coral Bleaching HotSpot (SST minus MMM climatology)",
    },
    "dhw_c_weeks": {
        "unit": "deg_C-weeks",
        "description": "NOAA CRW v3.1 5 km Degree Heating Weeks accumulated over trailing 12 weeks",
    },
    "sst_mean_7d": {
        "unit": "deg_C",
        "description": "7-day backward mean SST ([t-6d .. t])",
    },
    "sst_std_7d": {
        "unit": "deg_C",
        "description": "7-day backward SST standard deviation ([t-6d .. t])",
    },
    "sst_max_30d": {
        "unit": "deg_C",
        "description": "30-day backward maximum SST ([t-29d .. t])",
    },
    "ssta_mean_30d": {
        "unit": "deg_C",
        "description": "30-day backward mean SST anomaly ([t-29d .. t])",
    },
    "ssta_max_30d": {
        "unit": "deg_C",
        "description": "30-day backward maximum SST anomaly ([t-29d .. t])",
    },
    "hotspot_days_gt0_30d": {
        "unit": "days",
        "description": "Count of days with CRW HotSpot > 0 deg C in [t-29d .. t]",
    },
    "hotspot_max_30d": {
        "unit": "deg_C",
        "description": "30-day backward maximum CRW HotSpot ([t-29d .. t])",
    },
    "dhw_max_84d": {
        "unit": "deg_C-weeks",
        "description": "84-day (12-week) backward maximum DHW ([t-83d .. t])",
    },
    "dhw_trend_14d": {
        "unit": "deg_C-weeks",
        "description": "14-day DHW change: dhw(t) minus dhw(t-14d)",
    },
    "sst_anomaly_trend_14d": {
        "unit": "deg_C",
        "description": "14-day SST anomaly change: ssta(t) minus ssta(t-14d)",
    },
    "latitude_deg": {
        "unit": "deg_N",
        "description": "Site / query latitude in decimal degrees",
    },
    "longitude_deg": {
        "unit": "deg_E",
        "description": "Site / query longitude in decimal degrees",
    },
    "doy_sin": {
        "unit": "dimensionless",
        "description": "Cyclical day-of-year sine: sin(2*pi*doy/365.25)",
    },
    "doy_cos": {
        "unit": "dimensionless",
        "description": "Cyclical day-of-year cosine: cos(2*pi*doy/365.25)",
    },
    "valid_days_84d": {
        "unit": "days",
        "description": "Count of valid non-NaN ocean grid observations in [t-83d .. t]",
    },
}


class CrwFeatureError(ValueError):
    """Base typed error for NOAA CRW v3.1 feature validation & extraction."""

    error_code: str = "CRW_FEATURE_ERROR"

    def __init__(self, message: str, *, field: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.field = field


class InvalidCoordinatesError(CrwFeatureError):
    error_code = "INVALID_COORDINATES"


class FutureDateError(CrwFeatureError):
    error_code = "FUTURE_DATE_NOT_ALLOWED"


class DateOutOfCoverageError(CrwFeatureError):
    error_code = "DATE_OUT_OF_CRW_COVERAGE"


class NoOceanPixelDataError(CrwFeatureError):
    error_code = "NO_OCEAN_PIXEL_DATA"


class InsufficientHistoryError(CrwFeatureError):
    error_code = "INSUFFICIENT_CRW_HISTORY"


def validate_coordinates(latitude_deg: float, longitude_deg: float) -> tuple[float, float]:
    """Validate geographic coordinates in standard WGS84 bounds."""
    try:
        lat = float(latitude_deg)
        lon = float(longitude_deg)
    except (TypeError, ValueError) as exc:
        raise InvalidCoordinatesError("Latitude and longitude must be finite numbers.") from exc

    if not math.isfinite(lat) or not (-90.0 <= lat <= 90.0):
        raise InvalidCoordinatesError(
            f"Latitude {latitude_deg!r} must be between -90 and 90 degrees.",
            field="latitudeDeg",
        )
    if not math.isfinite(lon) or not (-180.0 <= lon <= 180.0):
        raise InvalidCoordinatesError(
            f"Longitude {longitude_deg!r} must be between -180 and 180 degrees.",
            field="longitudeDeg",
        )
    return lat, lon


def validate_assessment_date(
    assessment_date: dt.date | dt.datetime | pd.Timestamp | str,
    *,
    today_utc: dt.date | None = None,
) -> dt.date:
    """Parse and validate an assessment date against today UTC and CRW v3.1 start."""
    if isinstance(assessment_date, dt.datetime):
        parsed = assessment_date.date()
    elif isinstance(assessment_date, pd.Timestamp):
        parsed = assessment_date.date()
    elif isinstance(assessment_date, dt.date):
        parsed = assessment_date
    elif isinstance(assessment_date, str):
        try:
            parsed = dt.date.fromisoformat(assessment_date.strip()[:10])
        except ValueError as exc:
            raise CrwFeatureError(
                f"Invalid ISO assessment date: {assessment_date!r}",
                field="assessmentDate",
            ) from exc
    else:
        raise CrwFeatureError(
            f"Unsupported assessment date type: {type(assessment_date).__name__}",
            field="assessmentDate",
        )

    ref_today = today_utc or dt.datetime.now(dt.timezone.utc).date()
    if parsed > ref_today:
        raise FutureDateError(
            f"Assessment date {parsed.isoformat()} cannot be in the future (today UTC: {ref_today.isoformat()}).",
            field="assessmentDate",
        )
    if parsed < CRW_MIN_HISTORY_READY_DATE:
        raise DateOutOfCoverageError(
            f"Assessment date {parsed.isoformat()} precedes NOAA CRW v3.1 90-day history coverage ({CRW_MIN_HISTORY_READY_DATE.isoformat()}).",
            field="assessmentDate",
        )
    return parsed


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometers between two WGS84 coordinates."""
    r_km = 6371.0088
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return float(r_km * c)


def snap_to_crw_grid(latitude_deg: float, longitude_deg: float) -> tuple[float, float, float]:
    """Snap coordinates to nearest NOAA CRW 0.05° pixel center and return (grid_lat, grid_lon, distance_km)."""
    lat, lon = validate_coordinates(latitude_deg, longitude_deg)

    lat_idx = round((lat - CRW_GRID_ORIGIN_DEG) / CRW_GRID_STEP_DEG)
    grid_lat = round(lat_idx * CRW_GRID_STEP_DEG + CRW_GRID_ORIGIN_DEG, 3)
    grid_lat = min(89.975, max(-89.975, grid_lat))

    lon_idx = round((lon - CRW_GRID_ORIGIN_DEG) / CRW_GRID_STEP_DEG)
    grid_lon = round(lon_idx * CRW_GRID_STEP_DEG + CRW_GRID_ORIGIN_DEG, 3)
    if grid_lon > 179.975:
        grid_lon = -179.975
    elif grid_lon < -179.975:
        grid_lon = 179.975

    dist_km = haversine_km(lat, lon, grid_lat, grid_lon)
    return grid_lat, grid_lon, round(dist_km, 4)


def normalize_daily_crw_dataframe(daily_df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column aliases and date index without mutating caller DataFrame.

    Supports internal names (``sst_c``, ``ssta_c``, ``hotspot_c``, ``dhw_c_weeks``)
    or raw ERDDAP ``dhw_5km`` names (``CRW_SST``, ``CRW_SSTANOMALY``, ``CRW_HOTSPOT``, ``CRW_DHW``).
    """
    if daily_df is None or len(daily_df) == 0:
        return pd.DataFrame(columns=list(CORE_GRID_COLUMNS))

    df = daily_df.copy()
    rename_map = {
        "CRW_SST": "sst_c",
        "CRW_SSTANOMALY": "ssta_c",
        "CRW_HOTSPOT": "hotspot_c",
        "CRW_DHW": "dhw_c_weeks",
        "time": "date",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns and v not in df.columns})

    if "date" in df.columns:
        parsed_dates = pd.to_datetime(df["date"], utc=True, errors="coerce").dt.tz_convert(None).dt.normalize()
        df = df.assign(_date=parsed_dates).dropna(subset=["_date"]).set_index("_date")
    elif isinstance(df.index, pd.DatetimeIndex):
        idx = df.index
        if idx.tz is not None:
            idx = idx.tz_convert(None)
        df.index = idx.normalize()
    else:
        parsed_idx = pd.to_datetime(df.index, utc=True, errors="coerce").tz_convert(None).normalize()
        df = df.loc[parsed_idx.notna()].copy()
        df.index = parsed_idx[parsed_idx.notna()]

    for col in CORE_GRID_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float64)

    # Physical sanity bounds (reject sentinel values like -9999 or NaN)
    df.loc[(df["sst_c"] < -5.0) | (df["sst_c"] > 45.0), "sst_c"] = np.nan
    df.loc[(df["ssta_c"] < -25.0) | (df["ssta_c"] > 25.0), "ssta_c"] = np.nan
    df.loc[(df["hotspot_c"] < -30.0) | (df["hotspot_c"] > 25.0), "hotspot_c"] = np.nan
    df.loc[(df["dhw_c_weeks"] < 0.0) | (df["dhw_c_weeks"] > 80.0), "dhw_c_weeks"] = np.nan

    df = df[list(CORE_GRID_COLUMNS)].sort_index()
    if df.index.duplicated().any():
        df = df.groupby(level=0).mean()
    return df


def _trend_reference_value(
    series: pd.Series,
    assessment_ts: pd.Timestamp,
    *,
    lag_days: int = TREND_LAG_DAYS,
) -> float | None:
    """Return exact value at ``t - lag_days`` or deterministic mean of ``[t-17d .. t-11d]``."""
    exact_ts = assessment_ts - pd.Timedelta(days=lag_days)
    if exact_ts in series.index:
        val = float(series.loc[exact_ts])
        if math.isfinite(val):
            return val
    win_start = assessment_ts - pd.Timedelta(days=lag_days + 3)
    win_end = assessment_ts - pd.Timedelta(days=max(1, lag_days - 3))
    window = series.loc[win_start:win_end].dropna()
    if len(window) == 0:
        return None
    return float(window.mean())


def compute_features_from_daily_series(
    daily_df: pd.DataFrame,
    latitude_deg: float,
    longitude_deg: float,
    assessment_date: dt.date | dt.datetime | pd.Timestamp | str,
    *,
    today_utc: dt.date | None = None,
    min_valid_days_84d: int = MIN_VALID_DAYS_84D,
    strict_no_future_rows: bool = False,
) -> dict[str, float]:
    """Compute the exact 19-element NOAA CRW v3.1 feature dict for one assessment date.

    Strictly uses only observations in ``[assessment_date - 89d .. assessment_date]``.
    """
    lat, lon = validate_coordinates(latitude_deg, longitude_deg)
    obs_date = validate_assessment_date(assessment_date, today_utc=today_utc)
    obs_ts = pd.Timestamp(obs_date)
    lookback_start_ts = obs_ts - pd.Timedelta(days=LOOKBACK_DAYS - 1)

    norm_df = normalize_daily_crw_dataframe(daily_df)
    if strict_no_future_rows and len(norm_df) > 0 and (norm_df.index > obs_ts).any():
        raise FutureDateError(
            "Input daily series contains observations after assessment_date under strict_no_future_rows=True.",
            field="assessmentDate",
        )

    # Strictly slice <= assessment_date and reindex onto continuous 90-day daily calendar
    cal_idx = pd.date_range(start=lookback_start_ts, end=obs_ts, freq="D")
    sliced = norm_df.loc[(norm_df.index >= lookback_start_ts) & (norm_df.index <= obs_ts)]
    cal_df = sliced.reindex(cal_idx)

    # Current day MUST be a valid ocean pixel across all 4 core CRW fields
    current_row = cal_df.loc[obs_ts, list(CORE_GRID_COLUMNS)]
    if current_row.isna().any():
        raise NoOceanPixelDataError(
            f"No valid ocean pixel data on {obs_date.isoformat()} near ({lat:.4f}, {lon:.4f}) "
            "(land-masked or missing CRW v3.1 satellite observation).",
            field="latitudeDeg",
        )

    valid_mask = cal_df[list(CORE_GRID_COLUMNS)].notna().all(axis=1)

    w84_start = obs_ts - pd.Timedelta(days=WINDOW_84D - 1)
    w30_start = obs_ts - pd.Timedelta(days=WINDOW_30D - 1)
    w7_start = obs_ts - pd.Timedelta(days=WINDOW_7D - 1)

    df_84 = cal_df.loc[w84_start:obs_ts]
    df_30 = cal_df.loc[w30_start:obs_ts]
    df_7 = cal_df.loc[w7_start:obs_ts]

    valid_84 = int(valid_mask.loc[w84_start:obs_ts].sum())
    valid_30 = int(valid_mask.loc[w30_start:obs_ts].sum())
    valid_7 = int(valid_mask.loc[w7_start:obs_ts].sum())

    if valid_84 < min_valid_days_84d:
        raise InsufficientHistoryError(
            f"Insufficient 84-day CRW history ending {obs_date.isoformat()}: "
            f"{valid_84}/{WINDOW_84D} valid days (require >= {min_valid_days_84d}).",
            field="assessmentDate",
        )
    if valid_30 < MIN_VALID_DAYS_30D:
        raise InsufficientHistoryError(
            f"Insufficient 30-day CRW history ending {obs_date.isoformat()}: "
            f"{valid_30}/{WINDOW_30D} valid days (require >= {MIN_VALID_DAYS_30D}).",
            field="assessmentDate",
        )
    if valid_7 < MIN_VALID_DAYS_7D:
        raise InsufficientHistoryError(
            f"Insufficient 7-day CRW history ending {obs_date.isoformat()}: "
            f"{valid_7}/{WINDOW_7D} valid days (require >= {MIN_VALID_DAYS_7D}).",
            field="assessmentDate",
        )

    dhw_ref = _trend_reference_value(cal_df["dhw_c_weeks"], obs_ts, lag_days=TREND_LAG_DAYS)
    ssta_ref = _trend_reference_value(cal_df["ssta_c"], obs_ts, lag_days=TREND_LAG_DAYS)
    if dhw_ref is None or ssta_ref is None:
        raise InsufficientHistoryError(
            f"Missing 14-day baseline window ([t-17d..t-11d]) prior to {obs_date.isoformat()} for trend calculation.",
            field="assessmentDate",
        )

    sst_c = float(current_row["sst_c"])
    ssta_c = float(current_row["ssta_c"])
    hotspot_c = float(current_row["hotspot_c"])
    dhw_c_weeks = float(current_row["dhw_c_weeks"])

    sst_7 = df_7["sst_c"].dropna()
    sst_30 = df_30["sst_c"].dropna()
    ssta_30 = df_30["ssta_c"].dropna()
    hs_30 = df_30["hotspot_c"].dropna()
    dhw_84 = df_84["dhw_c_weeks"].dropna()

    doy = float(obs_ts.day_of_year)
    angle = 2.0 * math.pi * doy / 365.25

    features: dict[str, float] = {
        "sst_c": round(sst_c, 6),
        "ssta_c": round(ssta_c, 6),
        "hotspot_c": round(hotspot_c, 6),
        "dhw_c_weeks": round(dhw_c_weeks, 6),
        "sst_mean_7d": round(float(sst_7.mean()), 6),
        "sst_std_7d": round(float(sst_7.std(ddof=0)), 6),
        "sst_max_30d": round(float(sst_30.max()), 6),
        "ssta_mean_30d": round(float(ssta_30.mean()), 6),
        "ssta_max_30d": round(float(ssta_30.max()), 6),
        "hotspot_days_gt0_30d": float(int((hs_30 > 0.0).sum())),
        "hotspot_max_30d": round(float(hs_30.max()), 6),
        "dhw_max_84d": round(float(dhw_84.max()), 6),
        "dhw_trend_14d": round(dhw_c_weeks - dhw_ref, 6),
        "sst_anomaly_trend_14d": round(ssta_c - ssta_ref, 6),
        "latitude_deg": round(lat, 6),
        "longitude_deg": round(lon, 6),
        "doy_sin": round(math.sin(angle), 6),
        "doy_cos": round(math.cos(angle), 6),
        "valid_days_84d": float(valid_84),
    }

    # Final defensive finiteness check across exact FEATURE_NAMES order
    for name in FEATURE_NAMES:
        val = features[name]
        if not math.isfinite(val):
            raise CrwFeatureError(f"Non-finite computed feature {name}={val!r}")

    return features


def features_dict_to_vector(features: dict[str, float]) -> np.ndarray:
    """Convert feature dict to ordered float32 1D vector matching ``FEATURE_NAMES``."""
    return np.array([float(features[name]) for name in FEATURE_NAMES], dtype=np.float32)


def get_feature_schema_payload() -> dict[str, Any]:
    """Return canonical JSON-serializable schema metadata for model manifests & API."""
    return {
        "schema_version": "noaa-crw-v3.1-features-v1",
        "erddap_dataset_id": CRW_ERDDAP_DATASET_ID,
        "erddap_product_version": CRW_ERDDAP_PRODUCT_VERSION,
        "lookback_days": LOOKBACK_DAYS,
        "window_84d": WINDOW_84D,
        "min_valid_days_84d": MIN_VALID_DAYS_84D,
        "min_valid_days_30d": MIN_VALID_DAYS_30D,
        "min_valid_days_7d": MIN_VALID_DAYS_7D,
        "grid_step_deg": CRW_GRID_STEP_DEG,
        "grid_origin_deg": CRW_GRID_ORIGIN_DEG,
        "feature_names": list(FEATURE_NAMES),
        "n_features": len(FEATURE_NAMES),
        "feature_descriptions": FEATURE_DESCRIPTIONS,
    }
