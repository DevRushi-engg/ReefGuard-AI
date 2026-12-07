"""Copernicus Marine Service toolbox integration, NetCDF/xarray parser, and cache service."""
from __future__ import annotations

from dataclasses import dataclass
import datetime as dt
import hashlib
import importlib.util
import io
import json
import logging
import math
from pathlib import Path
import sys
import tempfile
from typing import Any
import uuid
import zipfile

import numpy as np
from pydantic import SecretStr
from sqlalchemy import desc, insert, select
from sqlalchemy.orm import Session

from app.config import Settings
from app.exceptions import AppError
from app.models import CopernicusRowRecord, CopernicusSnapshot, Region
from app.schemas.climate import GeoMarker
from app.schemas.copernicus import CopernicusBbox, CopernicusResult, CopernicusRow
from app.services.climate import get_region_or_404
from app.services.storage import create_artifact_record

logger = logging.getLogger(__name__)

COPERNICUS_PRODUCT_ID = "GLOBAL_ANALYSISFORECAST_PHY_001_024"
COPERNICUS_DATASET_ID = "cmems_mod_glo_phy-cur_anfc_0.083deg_P1D-m"
COPERNICUS_DATASET_IDS: dict[str, str] = {
    "currents": "cmems_mod_glo_phy-cur_anfc_0.083deg_P1D-m",
    "temperature": "cmems_mod_glo_phy-thetao_anfc_0.083deg_P1D-m",
    "salinity": "cmems_mod_glo_phy-so_anfc_0.083deg_P1D-m",
}
COPERNICUS_PARSER_VERSION = "copernicus-cmems-v1"
COPERNICUS_LICENSE = "Copernicus Marine Service License"
COPERNICUS_RESOLUTION = (
    "1/12 degree (~0.083 deg, ~9 km horizontal grid), 50 depth levels (0.49 m surface slice), daily mean"
)
COPERNICUS_CURRENT_CONVENTION = "flowing_toward_azimuth_deg_clockwise_from_north"
COPERNICUS_DISCLAIMER = (
    "External Copernicus Marine physical ocean analysis and forecast "
    "(GLOBAL_ANALYSISFORECAST_PHY_001_024, 1/12 deg ~9 km spatial resolution). "
    "Coarse ~9 km model grid cells do not resolve reef-scale micro-currents or direct colony temperatures; "
    "land-masked pixels are preserved as null and never zero-filled."
)

FALLBACK_REGION_COORDS: dict[str, tuple[float, float]] = {
    "lakshadweep": (10.3250, 72.8750),
    "gulf_of_kutch": (22.2250, 69.5750),
    "gulf_of_mannar": (8.8500, 78.9750),
}

BBOX_HALF_SPAN_DEG = 0.25
SURFACE_MIN_DEPTH_M = 0.494025
SURFACE_MAX_DEPTH_M = 1.5
MAX_ALLOWED_DEPTH_M = 5.0

_VALID_UNITS: dict[str, set[str]] = {
    "uo": {"m s-1", "m/s", "m s^-1", "meters per second"},
    "vo": {"m s-1", "m/s", "m s^-1", "meters per second"},
    "thetao": {"degrees_c", "degree_c", "degc", "c", "celsius"},
    "so": {"1e-3", "psu", "0.001", "practical salinity unit", "1"},
}

_PHYSICAL_BOUNDS: dict[str, tuple[float, float]] = {
    "uo": (-5.0, 5.0),
    "vo": (-5.0, 5.0),
    "thetao": (-3.0, 45.0),
    "so": (0.0, 45.0),
}


class CopernicusAuthError(Exception):
    """Raised when Copernicus Marine Service rejects credentials."""


class CopernicusEmptySubsetError(Exception):
    """Raised when a subset contains zero valid ocean observations."""


class CopernicusUpstreamError(Exception):
    """Raised on transient Copernicus Marine fetch or parse errors."""


def _can_import_module(name: str) -> bool:
    if name in sys.modules:
        return sys.modules[name] is not None
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def toolbox_available() -> bool:
    return (
        _can_import_module("copernicusmarine")
        and _can_import_module("xarray")
        and (_can_import_module("netCDF4") or _can_import_module("h5netcdf"))
    )


def _extract_secret(value: SecretStr | str | None) -> str:
    if value is None:
        return ""
    if isinstance(value, SecretStr):
        return value.get_secret_value().strip()
    return str(value).strip()


def resolve_region_coordinates(region: Region) -> tuple[float, float]:
    if region.lat is not None and region.lon is not None:
        return float(region.lat), float(region.lon)
    coords = FALLBACK_REGION_COORDS.get(region.id)
    if coords is None:
        raise AppError(
            status_code=422,
            code="REGION_COORDINATES_MISSING",
            message=f"No coordinates are configured for region '{region.id}'.",
            field="regionId",
        )
    return coords


def compute_region_bbox(
    lat: float,
    lon: float,
    *,
    half_span_deg: float = BBOX_HALF_SPAN_DEG,
) -> dict[str, float]:
    return {
        "min_lon": max(-180.0, round(lon - half_span_deg, 5)),
        "max_lon": min(180.0, round(lon + half_span_deg, 5)),
        "min_lat": max(-89.9, round(lat - half_span_deg, 5)),
        "max_lat": min(89.9, round(lat + half_span_deg, 5)),
    }


def _coord_name(ds: Any, candidates: tuple[str, ...]) -> str:
    for name in candidates:
        if name in ds.coords or name in ds.dims:
            return name
    raise ValueError(f"Missing required coordinate from {candidates}")


def _to_utc_date(val: Any) -> dt.date:
    if isinstance(val, dt.datetime):
        return val.date()
    if isinstance(val, dt.date):
        return val
    if isinstance(val, np.datetime64):
        day_str = str(np.datetime_as_string(val, unit="D"))
        return dt.date.fromisoformat(day_str[:10])
    if hasattr(val, "year") and hasattr(val, "month") and hasattr(val, "day"):
        return dt.date(int(val.year), int(val.month), int(val.day))
    return dt.date.fromisoformat(str(val)[:10])


def _validate_units(var: Any, var_name: str) -> None:
    units_raw = var.attrs.get("units")
    if units_raw is None:
        return
    normalized = " ".join(str(units_raw).strip().lower().split())
    allowed = _VALID_UNITS.get(var_name)
    if allowed is not None and normalized not in allowed:
        raise ValueError(f"Unexpected units '{units_raw}' for variable '{var_name}'")


def _select_shallowest_depth(ds: Any) -> tuple[Any, float]:
    depth_name = None
    for cand in ("depth", "elevation", "z"):
        if cand in ds.coords or cand in ds.dims:
            depth_name = cand
            break
    if depth_name is None:
        return ds, 0.494

    depth_vals = np.asarray(ds.coords[depth_name].values, dtype=np.float64).reshape(-1)
    if depth_vals.size == 0:
        raise ValueError("Empty depth coordinate in Copernicus dataset")
    if depth_name == "elevation":
        depth_vals = np.abs(depth_vals)
    idx = int(np.argmin(depth_vals))
    selected_depth = float(depth_vals[idx])
    if not math.isfinite(selected_depth) or selected_depth < 0.0 or selected_depth > MAX_ALLOWED_DEPTH_M:
        raise ValueError(f"Depth {selected_depth} m outside allowed surface slice 0..{MAX_ALLOWED_DEPTH_M} m")
    if depth_name in ds.dims:
        ds = ds.isel({depth_name: idx})
    return ds, selected_depth


def _extract_daily_series_from_dataset(
    ds: Any,
    *,
    var_names: tuple[str, ...],
    today_utc: dt.date,
) -> tuple[dict[dt.date, dict[str, float | None]], float]:
    for vn in var_names:
        if vn not in ds.data_vars:
            raise ValueError(f"Missing expected Copernicus variable '{vn}'")
        _validate_units(ds[vn], vn)

    lat_name = _coord_name(ds, ("latitude", "lat"))
    lon_name = _coord_name(ds, ("longitude", "lon"))
    time_name = _coord_name(ds, ("time",))

    lats = np.asarray(ds.coords[lat_name].values, dtype=np.float64)
    lons = np.asarray(ds.coords[lon_name].values, dtype=np.float64)
    if lats.size == 0 or lons.size == 0:
        raise ValueError("Empty spatial coordinates in Copernicus dataset")
    if np.any(~np.isfinite(lats)) or np.any(lats < -90.0) or np.any(lats > 90.0):
        raise ValueError("Out-of-range latitude coordinates in Copernicus dataset")
    if np.any(~np.isfinite(lons)) or np.any(lons < -180.0) or np.any(lons > 360.0):
        raise ValueError("Out-of-range longitude coordinates in Copernicus dataset")

    ds_surf, depth_m = _select_shallowest_depth(ds)
    times = ds_surf.coords[time_name].values
    if len(times) == 0:
        raise ValueError("Empty time coordinate in Copernicus dataset")

    daily: dict[dt.date, dict[str, float | None]] = {}
    for t_idx, raw_t in enumerate(times):
        obs_date = _to_utc_date(raw_t)
        if obs_date > today_utc:
            raise ValueError(f"Unexpected future Copernicus observation date: {obs_date.isoformat()}")
        entry: dict[str, float | None] = {}
        for vn in var_names:
            slice_arr = np.asarray(ds_surf[vn].isel({time_name: t_idx}).values, dtype=np.float64)
            valid_mask = np.isfinite(slice_arr) & (slice_arr > -99.0) & (slice_arr < 999.0)
            if not np.any(valid_mask):
                entry[vn] = None
                continue
            valid_vals = slice_arr[valid_mask]
            lo, hi = _PHYSICAL_BOUNDS[vn]
            if np.any((valid_vals < lo) | (valid_vals > hi)):
                raise ValueError(
                    f"Copernicus variable '{vn}' out of physical range [{lo}, {hi}] on {obs_date.isoformat()}"
                )
            entry[vn] = round(float(np.mean(valid_vals)), 5)
        daily[obs_date] = entry

    return daily, depth_m


@dataclass(frozen=True)
class ParsedCopernicusBundle:
    depth_m: float
    rows: list[dict[str, Any]]
    latest_observation_date: dt.date


def parse_copernicus_netcdf_files(
    *,
    currents_path: Path,
    temperature_path: Path,
    salinity_path: Path,
    today_utc: dt.date | None = None,
) -> ParsedCopernicusBundle:
    """Open, validate, and spatially average bounded NetCDF subsets using xarray."""
    import xarray as xr

    ref_today = today_utc or dt.datetime.now(dt.timezone.utc).date()
    depths: list[float] = []

    with xr.open_dataset(currents_path) as ds_cur:
        cur_series, d_cur = _extract_daily_series_from_dataset(
            ds_cur, var_names=("uo", "vo"), today_utc=ref_today
        )
        depths.append(d_cur)

    with xr.open_dataset(temperature_path) as ds_temp:
        temp_series, d_temp = _extract_daily_series_from_dataset(
            ds_temp, var_names=("thetao",), today_utc=ref_today
        )
        depths.append(d_temp)

    with xr.open_dataset(salinity_path) as ds_sal:
        sal_series, d_sal = _extract_daily_series_from_dataset(
            ds_sal, var_names=("so",), today_utc=ref_today
        )
        depths.append(d_sal)

    all_dates = sorted(set(cur_series) | set(temp_series) | set(sal_series))
    if not all_dates:
        raise CopernicusEmptySubsetError("No daily Copernicus observations found in subset.")

    rows: list[dict[str, Any]] = []
    any_valid_value = False
    for obs_date in all_dates:
        cur = cur_series.get(obs_date, {})
        temp = temp_series.get(obs_date, {})
        sal = sal_series.get(obs_date, {})

        uo_ms = cur.get("uo")
        vo_ms = cur.get("vo")
        thetao_c = round(temp["thetao"], 4) if temp.get("thetao") is not None else None
        so_psu = round(sal["so"], 4) if sal.get("so") is not None else None

        if uo_ms is not None and vo_ms is not None:
            current_speed_ms: float | None = round(math.hypot(uo_ms, vo_ms), 5)
            current_dir_deg: float | None = round(math.degrees(math.atan2(uo_ms, vo_ms)) % 360.0, 3)
        else:
            current_speed_ms = None
            current_dir_deg = None

        if any(v is not None for v in (uo_ms, vo_ms, thetao_c, so_psu)):
            any_valid_value = True

        rows.append(
            {
                "date": obs_date,
                "uo_ms": uo_ms,
                "vo_ms": vo_ms,
                "current_speed_ms": current_speed_ms,
                "current_dir_deg": current_dir_deg,
                "thetao_c": thetao_c,
                "so_psu": so_psu,
            }
        )

    if not any_valid_value:
        raise CopernicusEmptySubsetError(
            "All Copernicus grid cells in subset are land-masked or missing."
        )

    return ParsedCopernicusBundle(
        depth_m=round(depths[0], 4),
        rows=rows,
        latest_observation_date=all_dates[-1],
    )


def _is_auth_exception(exc: Exception) -> bool:
    cls_name = type(exc).__name__.lower()
    msg = str(exc).lower()
    auth_markers = (
        "credential",
        "unauthorized",
        "authentication",
        "forbidden",
        "401",
        "403",
        "invalid username",
        "invalid password",
        "login failed",
    )
    return any(m in cls_name or m in msg for m in auth_markers)


def _download_copernicus_subsets_to_dir(
    *,
    out_dir: Path,
    bbox: dict[str, float],
    start_date: dt.date,
    end_date: dt.date,
    username: str,
    password: str,
) -> tuple[Path, Path, Path]:
    import copernicusmarine

    specs = [
        (COPERNICUS_DATASET_IDS["currents"], ["uo", "vo"], "cur.nc"),
        (COPERNICUS_DATASET_IDS["temperature"], ["thetao"], "thetao.nc"),
        (COPERNICUS_DATASET_IDS["salinity"], ["so"], "so.nc"),
    ]
    paths: list[Path] = []
    start_str = f"{start_date.isoformat()}T00:00:00"
    end_str = f"{end_date.isoformat()}T23:59:59"

    for dataset_id, variables, filename in specs:
        try:
            res = copernicusmarine.subset(
                dataset_id=dataset_id,
                variables=variables,
                minimum_longitude=bbox["min_lon"],
                maximum_longitude=bbox["max_lon"],
                minimum_latitude=bbox["min_lat"],
                maximum_latitude=bbox["max_lat"],
                minimum_depth=SURFACE_MIN_DEPTH_M,
                maximum_depth=SURFACE_MAX_DEPTH_M,
                start_datetime=start_str,
                end_datetime=end_str,
                output_directory=str(out_dir),
                output_filename=filename,
                username=username,
                password=password,
                disable_progress_bar=True,
                overwrite=True,
            )
            file_path = Path(res.file_path)
            if not file_path.is_file():
                raise CopernicusUpstreamError(f"Subset did not produce output file for {dataset_id}")
            paths.append(file_path)
        except Exception as exc:
            if _is_auth_exception(exc):
                raise CopernicusAuthError("Copernicus Marine authentication failed.") from exc
            if isinstance(exc, CopernicusUpstreamError):
                raise
            raise CopernicusUpstreamError(
                f"Copernicus Marine subset failed for {dataset_id}: {type(exc).__name__}"
            ) from exc

    return paths[0], paths[1], paths[2]


def _bundle_raw_zip(
    *,
    region_id: str,
    bbox: dict[str, float],
    currents_path: Path,
    temperature_path: Path,
    salinity_path: Path,
) -> bytes:
    manifest = {
        "region_id": region_id,
        "product_id": COPERNICUS_PRODUCT_ID,
        "dataset_ids": COPERNICUS_DATASET_IDS,
        "bbox": bbox,
        "parser_version": COPERNICUS_PARSER_VERSION,
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", json.dumps(manifest, indent=2, sort_keys=True))
        zf.write(currents_path, arcname="cur.nc")
        zf.write(temperature_path, arcname="thetao.nc")
        zf.write(salinity_path, arcname="so.nc")
    return buf.getvalue()


def has_verified_copernicus_snapshot(db: Session) -> bool:
    try:
        return db.scalar(select(CopernicusSnapshot.id).limit(1)) is not None
    except Exception:
        return False


def get_latest_copernicus_snapshot(db: Session, region_id: str) -> CopernicusSnapshot | None:
    return db.scalar(
        select(CopernicusSnapshot)
        .where(CopernicusSnapshot.region_id == region_id)
        .order_by(desc(CopernicusSnapshot.fetched_at))
        .limit(1)
    )


def _snapshot_cache_status(
    fetched_at: dt.datetime, *, ttl_seconds: int, now_utc: dt.datetime
) -> str:
    if fetched_at.tzinfo is None:
        fetched_at = fetched_at.replace(tzinfo=dt.timezone.utc)
    age = (now_utc - fetched_at).total_seconds()
    return "cached" if age <= ttl_seconds else "cached_stale"


def _row_record_to_schema(row: CopernicusRowRecord) -> CopernicusRow:
    return CopernicusRow(
        date=row.date.isoformat(),
        uo_ms=float(row.uo_ms) if row.uo_ms is not None else None,
        vo_ms=float(row.vo_ms) if row.vo_ms is not None else None,
        current_speed_ms=float(row.current_speed_ms) if row.current_speed_ms is not None else None,
        current_dir_deg=float(row.current_dir_deg) if row.current_dir_deg is not None else None,
        thetao_c=float(row.thetao_c) if row.thetao_c is not None else None,
        so_psu=float(row.so_psu) if row.so_psu is not None else None,
    )


def _base_copernicus_warnings(region_name: str, bbox: dict[str, float] | None) -> list[str]:
    bbox_note = (
        f" (±{BBOX_HALF_SPAN_DEG}° bbox [{bbox['min_lat']:.2f}..{bbox['max_lat']:.2f}, "
        f"{bbox['min_lon']:.2f}..{bbox['max_lon']:.2f}])"
        if bbox
        else ""
    )
    return [
        f"Regional 1/12° (~9 km) Copernicus Marine model grid mean for {region_name}{bbox_note}; "
        "not a direct colony current meter or temperature logger."
    ]


def build_copernicus_result_from_snapshot(
    db: Session,
    *,
    region: Region,
    snapshot: CopernicusSnapshot | None,
    days: int,
    as_of: dt.date | None,
    settings: Settings,
    status_override: str | None = None,
    extra_warnings: list[str] | None = None,
) -> CopernicusResult:
    now_utc = dt.datetime.now(dt.timezone.utc)
    lat, lon = resolve_region_coordinates(region)
    marker = GeoMarker(lat=lat, lon=lon)
    default_bbox = compute_region_bbox(lat, lon)
    bbox_dict = snapshot.bbox if snapshot is not None else default_bbox
    warnings_list = _base_copernicus_warnings(region.name, bbox_dict)
    if extra_warnings:
        warnings_list.extend(extra_warnings)

    if snapshot is None:
        warnings_list.append("No cached Copernicus Marine snapshot available for this region.")
        return CopernicusResult(
            region_id=region.id,
            region_name=region.name,
            marker=marker,
            product_id=COPERNICUS_PRODUCT_ID,
            dataset_ids=dict(COPERNICUS_DATASET_IDS),
            bbox=CopernicusBbox(**default_bbox),
            depth_m=None,
            fetched_at=None,
            observation_date=None,
            status="unavailable",
            current_convention=COPERNICUS_CURRENT_CONVENTION,
            resolution=COPERNICUS_RESOLUTION,
            license=COPERNICUS_LICENSE,
            latest=None,
            rows=[],
            warnings=warnings_list,
            disclaimer=COPERNICUS_DISCLAIMER,
            raw_sha256=None,
            raw_artifact_id=None,
            parser_version=COPERNICUS_PARSER_VERSION,
        )

    fetched_at = snapshot.fetched_at
    if fetched_at.tzinfo is None:
        fetched_at = fetched_at.replace(tzinfo=dt.timezone.utc)

    status = status_override or _snapshot_cache_status(
        fetched_at,
        ttl_seconds=settings.copernicus_cache_ttl_seconds,
        now_utc=now_utc,
    )

    latest_stmt = select(CopernicusRowRecord).where(
        CopernicusRowRecord.snapshot_id == snapshot.id
    )
    if as_of is not None:
        latest_stmt = latest_stmt.where(CopernicusRowRecord.date <= as_of)
    latest_row = db.scalar(
        latest_stmt.order_by(desc(CopernicusRowRecord.date)).limit(1)
    )

    if latest_row is None:
        if as_of is not None:
            warnings_list.append(
                f"No Copernicus observations on or before requested as_of date ({as_of.isoformat()})."
            )
        else:
            warnings_list.append("Cached Copernicus snapshot contains no observations.")
        return CopernicusResult(
            region_id=region.id,
            region_name=region.name,
            marker=marker,
            product_id=snapshot.product_id,
            dataset_ids=dict(snapshot.dataset_ids),
            bbox=CopernicusBbox(**snapshot.bbox),
            depth_m=float(snapshot.depth_m),
            fetched_at=fetched_at.isoformat(),
            observation_date=None,
            status=status,  # type: ignore[arg-type]
            current_convention=COPERNICUS_CURRENT_CONVENTION,
            resolution=COPERNICUS_RESOLUTION,
            license=COPERNICUS_LICENSE,
            latest=None,
            rows=[],
            warnings=warnings_list,
            disclaimer=COPERNICUS_DISCLAIMER,
            raw_sha256=snapshot.raw_sha256,
            raw_artifact_id=str(snapshot.raw_artifact_id) if snapshot.raw_artifact_id else None,
            parser_version=snapshot.parser_version,
        )

    cutoff = latest_row.date - dt.timedelta(days=days - 1)
    rows_db = db.scalars(
        select(CopernicusRowRecord)
        .where(
            CopernicusRowRecord.snapshot_id == snapshot.id,
            CopernicusRowRecord.date >= cutoff,
            CopernicusRowRecord.date <= latest_row.date,
        )
        .order_by(CopernicusRowRecord.date.asc())
    ).all()

    latest_schema = _row_record_to_schema(latest_row)
    rows_schema = [_row_record_to_schema(r) for r in rows_db]

    return CopernicusResult(
        region_id=region.id,
        region_name=region.name,
        marker=marker,
        product_id=snapshot.product_id,
        dataset_ids=dict(snapshot.dataset_ids),
        bbox=CopernicusBbox(**snapshot.bbox),
        depth_m=float(snapshot.depth_m),
        fetched_at=fetched_at.isoformat(),
        observation_date=latest_row.date.isoformat(),
        status=status,  # type: ignore[arg-type]
        current_convention=COPERNICUS_CURRENT_CONVENTION,
        resolution=COPERNICUS_RESOLUTION,
        license=COPERNICUS_LICENSE,
        latest=latest_schema,
        rows=rows_schema,
        warnings=warnings_list,
        disclaimer=COPERNICUS_DISCLAIMER,
        raw_sha256=snapshot.raw_sha256,
        raw_artifact_id=str(snapshot.raw_artifact_id) if snapshot.raw_artifact_id else None,
        parser_version=snapshot.parser_version,
    )


def ingest_copernicus_netcdf_bundle(
    db: Session,
    *,
    region: Region,
    bbox: dict[str, float],
    currents_path: Path,
    temperature_path: Path,
    salinity_path: Path,
    settings: Settings,
    days: int = 30,
) -> CopernicusResult:
    """Validate, parse, and atomically store Copernicus NetCDF subsets (for live refresh or tests)."""
    now_utc = dt.datetime.now(dt.timezone.utc)
    parsed = parse_copernicus_netcdf_files(
        currents_path=currents_path,
        temperature_path=temperature_path,
        salinity_path=salinity_path,
        today_utc=now_utc.date(),
    )
    bundle_bytes = _bundle_raw_zip(
        region_id=region.id,
        bbox=bbox,
        currents_path=currents_path,
        temperature_path=temperature_path,
        salinity_path=salinity_path,
    )
    digest = hashlib.sha256(bundle_bytes).hexdigest()

    snapshot_id = uuid.uuid4()
    raw_artifact = create_artifact_record(
        db,
        data_dir=settings.data_dir,
        kind="copernicus_raw",
        relative_path=f"copernicus/{region.id}/{snapshot_id}.zip",
        content_type="application/zip",
        data=bundle_bytes,
    )
    db.flush()

    snapshot = CopernicusSnapshot(
        id=snapshot_id,
        region_id=region.id,
        product_id=COPERNICUS_PRODUCT_ID,
        dataset_ids=dict(COPERNICUS_DATASET_IDS),
        bbox=dict(bbox),
        depth_m=parsed.depth_m,
        raw_sha256=digest,
        fetched_at=now_utc,
        raw_artifact_id=raw_artifact.id,
        parser_version=COPERNICUS_PARSER_VERSION,
        latest_observation_date=parsed.latest_observation_date,
    )
    db.add(snapshot)
    db.flush()

    row_mappings = [
        {
            "snapshot_id": snapshot.id,
            "date": r["date"],
            "uo_ms": r["uo_ms"],
            "vo_ms": r["vo_ms"],
            "current_speed_ms": r["current_speed_ms"],
            "current_dir_deg": r["current_dir_deg"],
            "thetao_c": r["thetao_c"],
            "so_psu": r["so_psu"],
        }
        for r in parsed.rows
    ]
    for idx in range(0, len(row_mappings), 2000):
        db.execute(insert(CopernicusRowRecord), row_mappings[idx : idx + 2000])
    db.commit()
    db.refresh(snapshot)

    return build_copernicus_result_from_snapshot(
        db,
        region=region,
        snapshot=snapshot,
        days=days,
        as_of=None,
        settings=settings,
        status_override="live",
    )


class CopernicusService:
    """Verified Copernicus Marine Service integration and capability state manager."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._verified_live = False
        self._auth_failed = False

    @property
    def has_credentials(self) -> bool:
        return bool(
            _extract_secret(self._settings.copernicusmarine_service_username)
            and _extract_secret(self._settings.copernicusmarine_service_password)
        )

    def _credentials_pair(self) -> tuple[str, str]:
        user = _extract_secret(self._settings.copernicusmarine_service_username)
        pwd = _extract_secret(self._settings.copernicusmarine_service_password)
        return user, pwd

    def mark_verified(self) -> None:
        self._verified_live = True
        self._auth_failed = False

    def mark_auth_failed(self) -> None:
        self._auth_failed = True
        self._verified_live = False

    def evaluate_state(self, db: Session | None = None) -> tuple[str, str | None, bool]:
        if not self.has_credentials:
            return "blocked", "CREDENTIALS_REQUIRED", False
        if not self._settings.enable_copernicus:
            return "disabled", "COPERNICUS_DISABLED", False
        if not toolbox_available():
            return "unavailable", "COPERNICUS_TOOLBOX_MISSING", False
        if self._auth_failed:
            return "failed", "COPERNICUS_AUTH_FAILED", False
        if self._verified_live or (db is not None and has_verified_copernicus_snapshot(db)):
            return "ready", None, True
        return "unavailable", "COPERNICUS_UNVERIFIED", False

    @property
    def status(self) -> str:
        st, _, _ = self.evaluate_state(db=None)
        return st

    @property
    def error_code(self) -> str | None:
        _, code, _ = self.evaluate_state(db=None)
        return code

    @property
    def live_integrated(self) -> bool:
        _, _, live = self.evaluate_state(db=None)
        return live

    @property
    def is_ready(self) -> bool:
        return self.live_integrated

    def describe_feasibility(self, db: Session | None = None) -> dict[str, Any]:
        st, err, live = self.evaluate_state(db=db)
        return {
            "id": "copernicus_marine",
            "status": st,
            "errorCode": err,
            "enabled": self._settings.enable_copernicus,
            "liveIntegrated": live,
            "productId": COPERNICUS_PRODUCT_ID,
            "datasetId": COPERNICUS_DATASET_ID,
            "datasetIds": dict(COPERNICUS_DATASET_IDS),
            "variables": ["uo", "vo", "thetao", "so"],
            "resolution": COPERNICUS_RESOLUTION,
            "license": COPERNICUS_LICENSE,
            "disclaimer": COPERNICUS_DISCLAIMER,
        }

    def read_cached_region(
        self,
        db: Session,
        *,
        region_id: str,
        days: int = 30,
        as_of: dt.date | None = None,
    ) -> CopernicusResult:
        region = get_region_or_404(db, region_id)
        today_utc = dt.datetime.now(dt.timezone.utc).date()
        if as_of is not None and as_of > today_utc:
            raise AppError(
                status_code=422,
                code="FUTURE_DATE_NOT_ALLOWED",
                message="Requested as_of date cannot be in the future.",
                field="as_of",
            )

        snapshot = get_latest_copernicus_snapshot(db, region.id)
        if snapshot is None:
            if not self.has_credentials:
                raise AppError(
                    status_code=503,
                    code="CREDENTIALS_REQUIRED",
                    message="Copernicus Marine credentials are not configured.",
                )
            if not self._settings.enable_copernicus:
                raise AppError(
                    status_code=503,
                    code="COPERNICUS_DISABLED",
                    message="Copernicus Marine integration is disabled.",
                )
            if not toolbox_available():
                raise AppError(
                    status_code=503,
                    code="COPERNICUS_TOOLBOX_MISSING",
                    message="Copernicus Marine Toolbox or NetCDF/xarray dependencies are missing.",
                )

        return build_copernicus_result_from_snapshot(
            db,
            region=region,
            snapshot=snapshot,
            days=days,
            as_of=as_of,
            settings=self._settings,
        )

    def refresh_region(
        self,
        db: Session,
        *,
        region_id: str,
        days: int = 30,
    ) -> CopernicusResult:
        region = get_region_or_404(db, region_id)
        if not self.has_credentials:
            raise AppError(
                status_code=503,
                code="CREDENTIALS_REQUIRED",
                message="Copernicus Marine credentials are not configured.",
            )
        if not self._settings.enable_copernicus:
            raise AppError(
                status_code=503,
                code="COPERNICUS_DISABLED",
                message="Copernicus Marine integration is disabled.",
            )
        if not toolbox_available():
            raise AppError(
                status_code=503,
                code="COPERNICUS_TOOLBOX_MISSING",
                message="Copernicus Marine Toolbox or NetCDF/xarray dependencies are missing.",
            )

        lat, lon = resolve_region_coordinates(region)
        bbox = compute_region_bbox(lat, lon)
        now_utc = dt.datetime.now(dt.timezone.utc)
        end_date = now_utc.date()
        fetch_days = max(30, min(days, 90))
        start_date = end_date - dt.timedelta(days=fetch_days - 1)
        username, password = self._credentials_pair()

        try:
            with tempfile.TemporaryDirectory(prefix="reefguard_cmems_") as tmp_dir:
                cur_p, thetao_p, so_p = _download_copernicus_subsets_to_dir(
                    out_dir=Path(tmp_dir),
                    bbox=bbox,
                    start_date=start_date,
                    end_date=end_date,
                    username=username,
                    password=password,
                )
                result = ingest_copernicus_netcdf_bundle(
                    db,
                    region=region,
                    bbox=bbox,
                    currents_path=cur_p,
                    temperature_path=thetao_p,
                    salinity_path=so_p,
                    settings=self._settings,
                    days=days,
                )
            self.mark_verified()
            return result
        except CopernicusAuthError as exc:
            db.rollback()
            self.mark_auth_failed()
            logger.warning("Copernicus authentication failed for %s", region_id)
            prior = get_latest_copernicus_snapshot(db, region.id)
            if prior is not None:
                return build_copernicus_result_from_snapshot(
                    db,
                    region=region,
                    snapshot=prior,
                    days=days,
                    as_of=None,
                    settings=self._settings,
                    extra_warnings=[
                        "Live Copernicus Marine authentication failed; showing previous verified cache."
                    ],
                )
            raise AppError(
                status_code=503,
                code="COPERNICUS_AUTH_FAILED",
                message="Copernicus Marine authentication failed and no cached snapshot is available.",
            ) from exc
        except CopernicusEmptySubsetError as exc:
            db.rollback()
            logger.warning("Copernicus empty/land-masked subset for %s", region_id)
            prior = get_latest_copernicus_snapshot(db, region.id)
            if prior is not None:
                return build_copernicus_result_from_snapshot(
                    db,
                    region=region,
                    snapshot=prior,
                    days=days,
                    as_of=None,
                    settings=self._settings,
                    extra_warnings=[
                        "Live Copernicus subset returned only land-masked/missing pixels; showing previous verified cache."
                    ],
                )
            raise AppError(
                status_code=503,
                code="COPERNICUS_EMPTY_SUBSET",
                message="Copernicus Marine subset contained no valid ocean pixels and no cache is available.",
            ) from exc
        except Exception as exc:
            db.rollback()
            logger.warning(
                "Copernicus refresh failed for %s: %s",
                region_id,
                type(exc).__name__,
            )
            prior = get_latest_copernicus_snapshot(db, region.id)
            if prior is not None:
                return build_copernicus_result_from_snapshot(
                    db,
                    region=region,
                    snapshot=prior,
                    days=days,
                    as_of=None,
                    settings=self._settings,
                    extra_warnings=[
                        "Live Copernicus Marine refresh failed or failed validation; showing previous verified cache."
                    ],
                )
            raise AppError(
                status_code=503,
                code="COPERNICUS_UNAVAILABLE",
                message="Live Copernicus Marine refresh failed and no cached snapshot is available.",
            ) from exc
