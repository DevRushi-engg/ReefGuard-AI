"""NOAA Coral Reef Watch virtual station adapter, parser, and cache service."""
from __future__ import annotations

from dataclasses import dataclass
import datetime as dt
import hashlib
import logging
import math
import time
from typing import Any
import urllib.error
import urllib.request
from urllib.parse import urlparse
import uuid

from sqlalchemy import desc, insert, select
from sqlalchemy.orm import Session

from app.config import Settings
from app.exceptions import AppError
from app.models import ClimateRowRecord, ClimateSnapshot, Region
from app.schemas.climate import ClimateResult, ClimateRow, GeoMarker, RegionSummary
from app.services.storage import create_artifact_record

logger = logging.getLogger(__name__)

PARSER_VERSION = "noaa-crw-v1"
MAX_NOAA_BYTES = 5 * 1024 * 1024
NOAA_TIMEOUT_SECONDS = 20
NOAA_MAX_RETRIES = 2

ALLOWLISTED_HOSTS = {
    "www.coralreefwatch.noaa.gov",
    "coralreefwatch.noaa.gov",
}

ALLOWLISTED_STATIONS: dict[str, dict[str, str]] = {
    "lakshadweep": {
        "name": "Lakshadweep, India",
        "url": "https://www.coralreefwatch.noaa.gov/product/vs/data/lakshadweep.txt",
    },
    "gulf_of_kutch": {
        "name": "Gulf of Kutch, India",
        "url": "https://www.coralreefwatch.noaa.gov/product/vs/data/gulf_of_kutch.txt",
    },
    "gulf_of_mannar": {
        "name": "Gulf of Mannar",
        "url": "https://www.coralreefwatch.noaa.gov/product/vs/data/gulf_of_mannar.txt",
    },
}

EXPECTED_HEADER = (
    "YYYY MM DD SST_MIN SST_MAX SST@90th_HS SSTA@90th_HS 90th_HS>0 DHW_from_90th_HS>1 BAA_7day_max"
).split()
NUMERIC_FIELDS = [
    "sst_min_c",
    "sst_max_c",
    "sst_c",
    "anomaly_c",
    "hotspot_c",
    "dhw_c_weeks",
    "alert_code",
]

ALERT_CODE_LABELS: dict[int, str] = {
    0: "No Stress",
    1: "Bleaching Watch",
    2: "Bleaching Warning",
    3: "Bleaching Alert Level 1",
    4: "Bleaching Alert Level 2",
    5: "Bleaching Alert Level 3",
    6: "Bleaching Alert Level 4",
    7: "Bleaching Alert Level 5",
}


def resolve_alert_label(code: int | None) -> str | None:
    if code is None:
        return None
    if code in ALERT_CODE_LABELS:
        return ALERT_CODE_LABELS[code]
    return f"Unknown (code {code})"


def parse_number(value: str, field: str) -> float | int | None:
    try:
        x = float(value)
    except ValueError as exc:
        raise ValueError(f"Non-numeric field value for {field}") from exc
    if not math.isfinite(x) or x <= -99.0 or x >= 999.0:
        return None
    if field == "alert_code":
        return int(x) if x.is_integer() and 0 <= x <= 7 else None
    if field in ("hotspot_c", "dhw_c_weeks") and x < 0.0:
        return None
    if field.startswith("sst_") and not (-3.0 <= x <= 50.0):
        return None
    if field == "anomaly_c" and not (-30.0 <= x <= 30.0):
        return None
    return x


def _parse_first_valid_date(raw: str) -> dt.date:
    """NOAA CRW headers use 'YYYY DD MM' format for First Valid DHW/BAA Date."""
    parts = raw.strip().split()
    if len(parts) != 3:
        raise ValueError("Invalid first-valid date metadata format")
    year, day, month = map(int, parts)
    return dt.date(year, month, day)


@dataclass(frozen=True)
class ParsedStationData:
    station_name: str
    lat: float
    lon: float
    first_valid_dhw_date: dt.date | None
    first_valid_baa_date: dt.date | None
    rows: list[dict[str, Any]]
    latest_observation_date: dt.date


def parse_noaa_station_text(text: str, *, today_utc: dt.date | None = None) -> ParsedStationData:
    lines = text.splitlines()

    def get_metadata(key: str, *, required: bool = True) -> str | None:
        matches = [i for i, line in enumerate(lines) if line.strip() == f"{key}:"]
        if not matches:
            if required:
                raise ValueError(f"Missing metadata: {key}")
            return None
        if len(matches) != 1 or matches[0] + 1 >= len(lines):
            raise ValueError(f"Malformed metadata: {key}")
        val = lines[matches[0] + 1].strip()
        if required and not val:
            raise ValueError(f"Empty metadata: {key}")
        return val or None

    name = get_metadata("Name", required=True)
    lon_raw = get_metadata("Polygon Middle Longitude", required=True)
    lat_raw = get_metadata("Polygon Middle Latitude", required=True)
    assert name is not None and lon_raw is not None and lat_raw is not None

    lon = float(lon_raw)
    lat = float(lat_raw)
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 360.0):
        raise ValueError("Invalid station coordinates")
    lon = (lon + 180.0) % 360.0 - 180.0

    dhw_meta = get_metadata("First Valid DHW Date", required=False)
    baa_meta = get_metadata("First Valid BAA Date", required=False)
    first_valid_dhw = _parse_first_valid_date(dhw_meta) if dhw_meta else None
    first_valid_baa = _parse_first_valid_date(baa_meta) if baa_meta else None

    header_indices = [i for i, line in enumerate(lines) if line.split() == EXPECTED_HEADER]
    if len(header_indices) != 1:
        raise ValueError("Unexpected NOAA column schema")

    rows: list[dict[str, Any]] = []
    seen_dates: set[dt.date] = set()
    for line in lines[header_indices[0] + 1 :]:
        if not line.strip():
            continue
        cells = line.split()
        if len(cells) != len(EXPECTED_HEADER):
            raise ValueError("Unexpected NOAA row width")
        year, month, day = map(int, cells[:3])
        obs_date = dt.date(year, month, day)
        if obs_date in seen_dates:
            raise ValueError(f"Duplicate observation date: {obs_date.isoformat()}")
        seen_dates.add(obs_date)

        parsed_vals = {
            field: parse_number(val, field)
            for field, val in zip(NUMERIC_FIELDS, cells[3:])
        }
        if first_valid_dhw is not None and obs_date < first_valid_dhw:
            parsed_vals["dhw_c_weeks"] = None
        if first_valid_baa is not None and obs_date < first_valid_baa:
            parsed_vals["alert_code"] = None

        rows.append({"date": obs_date, **parsed_vals})

    if not rows:
        raise ValueError("No NOAA observation rows found")

    rows.sort(key=lambda r: r["date"])
    latest_date = rows[-1]["date"]
    ref_today = today_utc or dt.datetime.now(dt.timezone.utc).date()
    if latest_date > ref_today:
        raise ValueError("Unexpected future NOAA observation date")

    return ParsedStationData(
        station_name=name,
        lat=lat,
        lon=lon,
        first_valid_dhw_date=first_valid_dhw,
        first_valid_baa_date=first_valid_baa,
        rows=rows,
        latest_observation_date=latest_date,
    )


def validate_noaa_url(url: str) -> None:
    parsed = urlparse(url)
    if (
        parsed.scheme != "https"
        or parsed.hostname not in ALLOWLISTED_HOSTS
        or parsed.username
        or parsed.password
        or parsed.port not in (None, 443)
    ):
        raise ValueError("Disallowed NOAA URL")


class _NOAAOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        validate_noaa_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class _NonRetryableFetchError(Exception):
    pass


def fetch_noaa_raw_bytes(url: str) -> bytes:
    """Fetch bounded NOAA text file with strict URL/redirect checks and retries on network/5xx only."""
    validate_noaa_url(url)
    opener = urllib.request.build_opener(_NOAAOnlyRedirectHandler())
    last_exc: Exception | None = None

    for attempt in range(NOAA_MAX_RETRIES + 1):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "ReefGuard-AI/0.1"}
            )
            with opener.open(req, timeout=NOAA_TIMEOUT_SECONDS) as resp:
                validate_noaa_url(resp.geturl())
                content_type = (resp.headers.get("Content-Type") or "").lower()
                if "text/html" in content_type:
                    raise _NonRetryableFetchError("Upstream returned HTML instead of station text")
                raw = resp.read(MAX_NOAA_BYTES + 1)
            if len(raw) > MAX_NOAA_BYTES:
                raise _NonRetryableFetchError("NOAA response exceeds 5 MiB safety cap")
            return raw
        except _NonRetryableFetchError:
            raise
        except urllib.error.HTTPError as exc:
            if 400 <= exc.code < 500:
                raise _NonRetryableFetchError(f"NOAA upstream HTTP {exc.code}") from exc
            last_exc = exc
        except ValueError as exc:
            raise _NonRetryableFetchError(str(exc)) from exc
        except Exception as exc:
            last_exc = exc

        if attempt < NOAA_MAX_RETRIES:
            time.sleep(0.5 * (2**attempt))

    raise RuntimeError("NOAA upstream fetch failed after retries") from last_exc


def _row_record_to_schema(row: ClimateRowRecord) -> ClimateRow:
    return ClimateRow(
        date=row.date.isoformat(),
        sst_min_c=float(row.sst_min_c) if row.sst_min_c is not None else None,
        sst_max_c=float(row.sst_max_c) if row.sst_max_c is not None else None,
        sst_c=float(row.sst_c) if row.sst_c is not None else None,
        anomaly_c=float(row.anomaly_c) if row.anomaly_c is not None else None,
        hotspot_c=float(row.hotspot_c) if row.hotspot_c is not None else None,
        dhw_c_weeks=float(row.dhw_c_weeks) if row.dhw_c_weeks is not None else None,
        alert_code=int(row.alert_code) if row.alert_code is not None else None,
    )


def _base_climate_warnings(station_name: str) -> list[str]:
    return [
        f"Regional 5 km satellite virtual station indicator ({station_name}); not a direct colony temperature sensor."
    ]


def get_region_or_404(db: Session, region_id: str) -> Region:
    if "\x00" in region_id:
        raise AppError(
            status_code=422,
            code="INVALID_REGION_ID",
            message="Region identifier must not contain NUL bytes.",
            field="regionId",
        )
    region = db.get(Region, region_id)
    if region is None:
        raise AppError(
            status_code=404,
            code="REGION_NOT_FOUND",
            message=f"Unknown allowlisted region '{region_id}'.",
            field="regionId",
        )
    return region


def get_latest_snapshot(db: Session, region_id: str) -> ClimateSnapshot | None:
    return db.scalar(
        select(ClimateSnapshot)
        .where(ClimateSnapshot.region_id == region_id)
        .order_by(desc(ClimateSnapshot.fetched_at))
        .limit(1)
    )


def _snapshot_cache_status(
    fetched_at: dt.datetime, *, ttl_seconds: int, now_utc: dt.datetime
) -> str:
    if fetched_at.tzinfo is None:
        fetched_at = fetched_at.replace(tzinfo=dt.timezone.utc)
    age = (now_utc - fetched_at).total_seconds()
    return "cached" if age <= ttl_seconds else "cached_stale"


def build_climate_result_from_snapshot(
    db: Session,
    *,
    region: Region,
    snapshot: ClimateSnapshot | None,
    days: int,
    as_of: dt.date | None,
    settings: Settings,
    status_override: str | None = None,
    extra_warnings: list[str] | None = None,
) -> ClimateResult:
    now_utc = dt.datetime.now(dt.timezone.utc)
    today_utc = now_utc.date()
    marker = (
        GeoMarker(lat=float(region.lat), lon=float(region.lon))
        if region.lat is not None and region.lon is not None
        else None
    )
    warnings_list = _base_climate_warnings(region.name)
    if extra_warnings:
        warnings_list.extend(extra_warnings)

    if snapshot is None:
        warnings_list.append("No cached NOAA snapshot available for this region.")
        return ClimateResult(
            station_id=region.id,
            station_name=region.name,
            marker=marker,
            source_url=region.source_url,
            fetched_at=None,
            observation_date=None,
            status="unavailable",
            delayed=False,
            latest=None,
            latest_alert_label=None,
            rows=[],
            warnings=warnings_list,
            raw_sha256=None,
            parser_version=PARSER_VERSION,
        )

    fetched_at = snapshot.fetched_at
    if fetched_at.tzinfo is None:
        fetched_at = fetched_at.replace(tzinfo=dt.timezone.utc)

    status = status_override or _snapshot_cache_status(
        fetched_at,
        ttl_seconds=settings.climate_cache_ttl_seconds,
        now_utc=now_utc,
    )

    latest_stmt = select(ClimateRowRecord).where(
        ClimateRowRecord.snapshot_id == snapshot.id
    )
    if as_of is not None:
        latest_stmt = latest_stmt.where(ClimateRowRecord.date <= as_of)
    latest_row = db.scalar(
        latest_stmt.order_by(desc(ClimateRowRecord.date)).limit(1)
    )

    if latest_row is None:
        if as_of is not None:
            warnings_list.append(
                f"No observations on or before requested as_of date ({as_of.isoformat()})."
            )
        else:
            warnings_list.append("Cached snapshot contains no observations.")
        return ClimateResult(
            station_id=region.id,
            station_name=region.name,
            marker=marker,
            source_url=region.source_url,
            fetched_at=fetched_at.isoformat(),
            observation_date=None,
            status=status,  # type: ignore[arg-type]
            delayed=False,
            latest=None,
            latest_alert_label=None,
            rows=[],
            warnings=warnings_list,
            raw_sha256=snapshot.raw_sha256,
            parser_version=snapshot.parser_version,
        )

    cutoff = latest_row.date - dt.timedelta(days=days - 1)
    rows_db = db.scalars(
        select(ClimateRowRecord)
        .where(
            ClimateRowRecord.snapshot_id == snapshot.id,
            ClimateRowRecord.date >= cutoff,
            ClimateRowRecord.date <= latest_row.date,
        )
        .order_by(ClimateRowRecord.date.asc())
    ).all()

    latest_schema = _row_record_to_schema(latest_row)
    rows_schema = [_row_record_to_schema(r) for r in rows_db]
    delayed = (today_utc - latest_row.date).days > settings.climate_delayed_days
    if delayed:
        warnings_list.append(
            f"Latest observation ({latest_row.date.isoformat()}) is older than {settings.climate_delayed_days} days."
        )

    return ClimateResult(
        station_id=region.id,
        station_name=region.name,
        marker=marker,
        source_url=region.source_url,
        fetched_at=fetched_at.isoformat(),
        observation_date=latest_row.date.isoformat(),
        status=status,  # type: ignore[arg-type]
        delayed=delayed,
        latest=latest_schema,
        latest_alert_label=resolve_alert_label(latest_schema.alert_code),
        rows=rows_schema,
        warnings=warnings_list,
        raw_sha256=snapshot.raw_sha256,
        parser_version=snapshot.parser_version,
    )


def read_cached_climate(
    db: Session,
    *,
    region_id: str,
    days: int,
    as_of: dt.date | None,
    settings: Settings,
) -> ClimateResult:
    region = get_region_or_404(db, region_id)
    today_utc = dt.datetime.now(dt.timezone.utc).date()
    if as_of is not None and as_of > today_utc:
        raise AppError(
            status_code=422,
            code="FUTURE_DATE_NOT_ALLOWED",
            message="Requested as_of date cannot be in the future.",
            field="as_of",
        )
    snapshot = get_latest_snapshot(db, region.id)
    return build_climate_result_from_snapshot(
        db,
        region=region,
        snapshot=snapshot,
        days=days,
        as_of=as_of,
        settings=settings,
    )


def ingest_noaa_raw_bytes(
    db: Session,
    *,
    region: Region,
    raw_bytes: bytes,
    settings: Settings,
    days: int = 90,
) -> ClimateResult:
    """Validate, parse, and atomically store NOAA station bytes; reusable for live refresh or tests."""
    digest = hashlib.sha256(raw_bytes).hexdigest()
    now_utc = dt.datetime.now(dt.timezone.utc)
    parsed = parse_noaa_station_text(
        raw_bytes.decode("utf-8-sig"),
        today_utc=now_utc.date(),
    )

    latest_snapshot = get_latest_snapshot(db, region.id)
    region.name = parsed.station_name
    region.lat = parsed.lat
    region.lon = parsed.lon
    region.updated_at = now_utc

    if latest_snapshot is not None and latest_snapshot.raw_sha256 == digest:
        latest_snapshot.fetched_at = now_utc
        latest_snapshot.latest_observation_date = parsed.latest_observation_date
        db.commit()
        db.refresh(latest_snapshot)
        snapshot = latest_snapshot
    else:
        snapshot_id = uuid.uuid4()
        raw_artifact = create_artifact_record(
            db,
            data_dir=settings.data_dir,
            kind="noaa_raw",
            relative_path=f"noaa/{region.id}/{snapshot_id}.txt",
            content_type="text/plain; charset=utf-8",
            data=raw_bytes,
        )
        db.flush()

        snapshot = ClimateSnapshot(
            id=snapshot_id,
            region_id=region.id,
            raw_sha256=digest,
            fetched_at=now_utc,
            raw_artifact_id=raw_artifact.id,
            parser_version=PARSER_VERSION,
            latest_observation_date=parsed.latest_observation_date,
        )
        db.add(snapshot)
        db.flush()

        row_mappings = [
            {
                "snapshot_id": snapshot.id,
                "date": r["date"],
                "sst_min_c": r["sst_min_c"],
                "sst_max_c": r["sst_max_c"],
                "sst_c": r["sst_c"],
                "anomaly_c": r["anomaly_c"],
                "hotspot_c": r["hotspot_c"],
                "dhw_c_weeks": r["dhw_c_weeks"],
                "alert_code": r["alert_code"],
            }
            for r in parsed.rows
        ]
        for idx in range(0, len(row_mappings), 2000):
            db.execute(insert(ClimateRowRecord), row_mappings[idx : idx + 2000])
        db.commit()
        db.refresh(snapshot)

    return build_climate_result_from_snapshot(
        db,
        region=region,
        snapshot=snapshot,
        days=days,
        as_of=None,
        settings=settings,
        status_override="live",
    )


def refresh_region_climate(
    db: Session,
    *,
    region_id: str,
    settings: Settings,
    days: int = 90,
) -> ClimateResult:
    region = get_region_or_404(db, region_id)
    try:
        raw_bytes = fetch_noaa_raw_bytes(region.source_url)
        return ingest_noaa_raw_bytes(
            db,
            region=region,
            raw_bytes=raw_bytes,
            settings=settings,
            days=days,
        )
    except Exception as exc:
        db.rollback()
        logger.warning("NOAA refresh failed for %s: %s", region_id, type(exc).__name__)
        prior_snapshot = get_latest_snapshot(db, region.id)
        safe_msg = (
            "Live NOAA station refresh failed or failed schema validation; showing previous verified cache."
            if prior_snapshot is not None
            else "Live NOAA station refresh failed and no cached snapshot is available."
        )
        return build_climate_result_from_snapshot(
            db,
            region=region,
            snapshot=prior_snapshot,
            days=days,
            as_of=None,
            settings=settings,
            extra_warnings=[safe_msg],
        )


def list_regions_with_status(db: Session, settings: Settings) -> list[RegionSummary]:
    now_utc = dt.datetime.now(dt.timezone.utc)
    regions = db.scalars(select(Region).order_by(Region.id.asc())).all()
    summaries: list[RegionSummary] = []
    for region in regions:
        snap = get_latest_snapshot(db, region.id)
        marker = (
            GeoMarker(lat=float(region.lat), lon=float(region.lon))
            if region.lat is not None and region.lon is not None
            else None
        )
        if snap is None:
            status = "unavailable"
            latest_obs = None
            fetched_at = None
        else:
            fetched_at = snap.fetched_at
            if fetched_at.tzinfo is None:
                fetched_at = fetched_at.replace(tzinfo=dt.timezone.utc)
            status = _snapshot_cache_status(
                fetched_at,
                ttl_seconds=settings.climate_cache_ttl_seconds,
                now_utc=now_utc,
            )
            latest_obs = snap.latest_observation_date
        summaries.append(
            RegionSummary(
                id=region.id,
                name=region.name,
                marker=marker,
                source_url=region.source_url,
                latest_observation_date=latest_obs,
                fetched_at=fetched_at,
                status=status,  # type: ignore[arg-type]
            )
        )
    return summaries
