"""Bounded, cached, resumable BCO-DMO 773466 + NOAA CRW v3.1 ERDDAP matching pipeline.

Matches deduplicated (Site_ID, Date) coral bleaching observations from
``datasets/v03/bcodmo_773466/global_bleaching_environmental.csv`` against historical
NOAA CRW v3.1 5 km gridded daily products via PacIOOS ERDDAP (``dhw_5km``, v3.1):
- ``CRW_SST`` (°C)
- ``CRW_SSTANOMALY`` (°C)
- ``CRW_HOTSPOT`` (°C)
- ``CRW_DHW`` (°C-weeks)

Design & scientific guarantees:
- Never downloads global rasters: queries tight spatial-temporal bounding boxes
  per 1°x1° x half-year cluster (``[min_obs - 89d .. max_obs]``).
- Resumable per-cluster cache stored in ``datasets/v03/noaa_crw_matched_cache/clusters/``
  keeping only daily rows at exact snapped ``0.05°`` site grid pixels.
- Audits & excludes pre-coverage events (< 1985-07-01), invalid coordinates,
  land/NaN pixels, and insufficient-history windows via the single shared contract
  in ``backend/app/services/noaa_crw_features.py``.
- Explicitly tags month-only imputed dates (``Date_Day == 15`` in Donner/Safaie/Setiawan).
- Always includes all Indian-region (``4..25°N, 65..95°E``) clusters plus a stratified
  multi-era global selection across ``<=2013``, ``2014-2015``, and ``>=2016``.

Usage:
    .venv/bin/python experiments/v03/bcodmo_noaa_crw_match.py
    .venv/bin/python experiments/v03/bcodmo_noaa_crw_match.py --max-clusters 450 --workers 4
    .venv/bin/python experiments/v03/bcodmo_noaa_crw_match.py --offline-only
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime as dt
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import threading
import time
from typing import Any
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.noaa_crw_features import (  # noqa: E402
    CRW_COVERAGE_START_DATE,
    CRW_ERDDAP_DATASET_ID,
    CRW_ERDDAP_PRODUCT_VERSION,
    CRW_MIN_HISTORY_READY_DATE,
    FEATURE_NAMES,
    LOOKBACK_DAYS,
    InsufficientHistoryError,
    NoOceanPixelDataError,
    compute_features_from_daily_series,
    snap_to_crw_grid,
)

CSV_PATH = REPO_ROOT / "datasets" / "v03" / "bcodmo_773466" / "global_bleaching_environmental.csv"
CACHE_DIR = REPO_ROOT / "datasets" / "v03" / "noaa_crw_matched_cache"
CLUSTER_CACHE_DIR = CACHE_DIR / "clusters"
MATCHED_EVENTS_CSV = CACHE_DIR / "matched_events.csv"
PARITY_SERIES_JSON = CACHE_DIR / "parity_test_series.json"
ARTIFACT_DIR = REPO_ROOT / "artifacts" / "v03" / "xgboost_noaa_crw"
AUDIT_JSON_PATH = ARTIFACT_DIR / "matching_audit.json"

ERDDAP_BASE_URL = "https://pae-paha.pacioos.hawaii.edu/erddap/griddap/dhw_5km"
ERDDAP_INFO_URL = "https://pae-paha.pacioos.hawaii.edu/erddap/info/dhw_5km/index.json"
ERDDAP_VARIABLES = ("CRW_SST", "CRW_SSTANOMALY", "CRW_HOTSPOT", "CRW_DHW")

OCEANWATCH_BASE_URL = "https://oceanwatch.pifsc.noaa.gov/erddap/griddap"
OCEANWATCH_DATASETS: tuple[tuple[str, str, str], ...] = (
    ("CRW_sst_v3_1", "analysed_sst", "CRW_SST"),
    ("CRW_sst_anom_v1_0", "sea_surface_temperature_anomaly", "CRW_SSTANOMALY"),
    ("CRW_hs_v1_0", "hotspot", "CRW_HOTSPOT"),
    ("CRW_dhw_v1_0", "degree_heating_week", "CRW_DHW"),
)

BLEACHING_THRESHOLD_PCT = 10.0
IMPUTED_DAY15_SOURCES = {"Donner", "Safaie", "Setiawan"}

INDIAN_LAT_MIN = 4.0
INDIAN_LAT_MAX = 25.0
INDIAN_LON_MIN = 65.0
INDIAN_LON_MAX = 95.0

_THREAD_LOCAL = threading.local()


def _get_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update(
            {
                "User-Agent": "ReefGuard-AI-Research/0.3 (academic coral bleaching CRW matching)",
                "Accept-Encoding": "gzip, deflate",
            }
        )
        _THREAD_LOCAL.session = sess
    return sess


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def probe_erddap_dataset() -> dict[str, Any]:
    """Probe PacIOOS ERDDAP dhw_5km metadata live before matching."""
    info: dict[str, Any] = {
        "erddap_base_url": ERDDAP_BASE_URL,
        "erddap_info_url": ERDDAP_INFO_URL,
        "dataset_id": CRW_ERDDAP_DATASET_ID,
        "reachable": False,
    }
    try:
        r = _get_session().get(ERDDAP_INFO_URL, timeout=15)
        info["http_status"] = r.status_code
        if r.status_code == 200:
            rows = r.json().get("table", {}).get("rows", [])
            attrs = {
                (row[1], row[2]): row[4]
                for row in rows
                if row[0] == "attribute" and len(row) >= 5
            }
            vars_found = sorted({row[1] for row in rows if row[0] == "variable"})
            info["reachable"] = True
            info["product_version"] = attrs.get(("NC_GLOBAL", "product_version"))
            info["institution"] = attrs.get(("NC_GLOBAL", "institution"))
            info["time_coverage_start"] = attrs.get(("NC_GLOBAL", "time_coverage_start"))
            info["time_coverage_end"] = attrs.get(("NC_GLOBAL", "time_coverage_end"))
            info["geospatial_lat_resolution"] = attrs.get(("NC_GLOBAL", "geospatial_lat_resolution"))
            info["geospatial_lon_resolution"] = attrs.get(("NC_GLOBAL", "geospatial_lon_resolution"))
            info["variables"] = vars_found
            info["required_variables_present"] = all(v in vars_found for v in ERDDAP_VARIABLES)
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def load_and_audit_bcodmo_events(csv_path: Path = CSV_PATH) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load BCO-DMO 773466, deduplicate (Site_ID, Date) events, and audit dates/coords."""
    df = pd.read_csv(
        csv_path,
        na_values=["nd", "ND", "NA", ""],
        keep_default_na=True,
        low_memory=False,
    )
    raw_rows = int(len(df))
    df["Percent_Bleaching"] = pd.to_numeric(df["Percent_Bleaching"], errors="coerce")
    df_lab = df.dropna(subset=["Percent_Bleaching", "Site_ID", "Date"]).copy()
    df_lab["Date_Parsed"] = pd.to_datetime(df_lab["Date"], errors="coerce")
    df_lab = df_lab.dropna(subset=["Date_Parsed"]).copy()

    ev = df_lab.groupby(["Site_ID", "Date"], as_index=False).agg(
        {
            "Percent_Bleaching": "mean",
            "Latitude_Degrees": "first",
            "Longitude_Degrees": "first",
            "Date_Year": "first",
            "Date_Month": "first",
            "Date_Day": "first",
            "Date_Parsed": "first",
            "Data_Source": "first",
            "Country_Name": "first",
            "Realm_Name": "first",
            "Ecoregion_Name": "first",
            "Ocean_Name": "first",
        }
    )

    total_events = int(len(ev))
    ev["obs_date"] = ev["Date_Parsed"].dt.date

    # Coordinate validity audit
    lat_ok = ev["Latitude_Degrees"].between(-90.0, 90.0) & np.isfinite(ev["Latitude_Degrees"])
    lon_ok = ev["Longitude_Degrees"].between(-180.0, 180.0) & np.isfinite(ev["Longitude_Degrees"])
    invalid_coord_count = int((~(lat_ok & lon_ok)).sum())
    ev = ev.loc[lat_ok & lon_ok].copy()

    # Date precision & CRW coverage audit
    is_imputed_source_day15 = ev["Data_Source"].isin(IMPUTED_DAY15_SOURCES) & (ev["Date_Day"] == 15)
    ev["date_precision"] = np.where(
        is_imputed_source_day15, "month_only_imputed_day15", "day_reported"
    )
    ev["is_day_15_any"] = ev["Date_Day"] == 15

    pre_coverage_mask = ev["obs_date"] < CRW_MIN_HISTORY_READY_DATE
    pre_coverage_count = int(pre_coverage_mask.sum())
    ev_elig = ev.loc[~pre_coverage_mask].copy().reset_index(drop=True)

    # Snap coordinates to 0.05° CRW grid
    snapped = [
        snap_to_crw_grid(float(lat), float(lon))
        for lat, lon in zip(ev_elig["Latitude_Degrees"], ev_elig["Longitude_Degrees"])
    ]
    ev_elig["grid_lat"] = [s[0] for s in snapped]
    ev_elig["grid_lon"] = [s[1] for s in snapped]
    ev_elig["grid_distance_km"] = [s[2] for s in snapped]

    ev_elig["in_indian_region"] = (
        ev_elig["Latitude_Degrees"].between(INDIAN_LAT_MIN, INDIAN_LAT_MAX)
        & ev_elig["Longitude_Degrees"].between(INDIAN_LON_MIN, INDIAN_LON_MAX)
    )
    ev_elig["is_india_country"] = ev_elig["Country_Name"] == "India"
    ev_elig["target"] = (ev_elig["Percent_Bleaching"] >= BLEACHING_THRESHOLD_PCT).astype(int)

    # Cluster key: (2-deg lat tile, 2-deg lon tile, half-year) for high-yield ERDDAP chunks
    ev_elig["lat_tile"] = np.floor(ev_elig["grid_lat"] / 2.0) * 2.0
    ev_elig["lon_tile"] = np.floor(ev_elig["grid_lon"] / 2.0) * 2.0
    half = np.where(ev_elig["Date_Parsed"].dt.month <= 6, "H1", "H2")
    ev_elig["half_yr"] = ev_elig["Date_Year"].astype(int).astype(str) + half
    ev_elig["cluster_id"] = (
        "t2_"
        + ev_elig["lat_tile"].map(lambda x: f"{int(round(x))}")
        + "_"
        + ev_elig["lon_tile"].map(lambda x: f"{int(round(x))}")
        + "_"
        + ev_elig["half_yr"]
    )

    audit = {
        "raw_csv_rows": raw_rows,
        "deduplicated_site_date_events": total_events,
        "invalid_coordinate_events_excluded": invalid_coord_count,
        "pre_crw_coverage_events_excluded": pre_coverage_count,
        "eligible_events": int(len(ev_elig)),
        "eligible_unique_sites": int(ev_elig["Site_ID"].nunique()),
        "eligible_unique_grid_pixels": int(ev_elig.groupby(["grid_lat", "grid_lon"]).ngroups),
        "date_precision_counts_eligible": {
            str(k): int(v) for k, v in ev_elig["date_precision"].value_counts().items()
        },
        "all_day_15_events_eligible": int(ev_elig["is_day_15_any"].sum()),
        "indian_region_eligible_events": int(ev_elig["in_indian_region"].sum()),
        "india_country_eligible_events": int(ev_elig["is_india_country"].sum()),
        "grid_snap_distance_km_eligible": {
            "mean": round(float(ev_elig["grid_distance_km"].mean()), 4),
            "median": round(float(ev_elig["grid_distance_km"].median()), 4),
            "max": round(float(ev_elig["grid_distance_km"].max()), 4),
        },
    }
    return ev_elig, audit


def select_stratified_clusters(
    ev_elig: pd.DataFrame, *, max_clusters: int | None
) -> tuple[list[str], dict[str, Any]]:
    """Select all Indian-region clusters plus a stratified multi-era global set."""
    cl = (
        ev_elig.groupby("cluster_id", as_index=False)
        .agg(
            n_events=("Site_ID", "count"),
            min_year=("Date_Year", "min"),
            has_indian=("in_indian_region", "any"),
        )
        .sort_values(["n_events", "cluster_id"], ascending=[False, True])
        .reset_index(drop=True)
    )

    if max_clusters is None or max_clusters <= 0 or max_clusters >= len(cl):
        selected_ids = cl["cluster_id"].tolist()
        return selected_ids, {
            "strategy": "all_eligible_clusters",
            "total_eligible_clusters": int(len(cl)),
            "selected_clusters": int(len(selected_ids)),
        }

    indian_ids = cl.loc[cl["has_indian"], "cluster_id"].tolist()
    non_indian = cl.loc[~cl["has_indian"]].copy()
    remaining_budget = max(0, max_clusters - len(indian_ids))

    # Chronological era buckets matching evaluation splits (<=2013, 2014-2015, >=2016)
    b_pre14 = non_indian[non_indian["min_year"] <= 2013]["cluster_id"].tolist()
    b_1415 = non_indian[non_indian["min_year"].isin([2014, 2015])]["cluster_id"].tolist()
    b_16plus = non_indian[non_indian["min_year"] >= 2016]["cluster_id"].tolist()

    # Allocate ~45% <=2013, ~20% 2014-2015, ~35% >=2016 (clamped to bucket sizes)
    q_1415 = min(len(b_1415), max(1, int(round(remaining_budget * 0.20))))
    q_16plus = min(len(b_16plus), max(1, int(round(remaining_budget * 0.35))))
    q_pre14 = min(len(b_pre14), remaining_budget - q_1415 - q_16plus)

    picked = list(indian_ids) + b_pre14[:q_pre14] + b_1415[:q_1415] + b_16plus[:q_16plus]
    if len(picked) < max_clusters:
        picked_set = set(picked)
        for cid in cl["cluster_id"].tolist():
            if cid not in picked_set:
                picked.append(cid)
                picked_set.add(cid)
                if len(picked) >= max_clusters:
                    break

    return picked, {
        "strategy": "indian_complete_plus_stratified_chronological_dense_clusters",
        "total_eligible_clusters": int(len(cl)),
        "selected_clusters": int(len(picked)),
        "indian_clusters_selected": int(len(indian_ids)),
        "pre_2014_clusters_selected": int(min(len(b_pre14), q_pre14)),
        "era_2014_2015_clusters_selected": int(min(len(b_1415), q_1415)),
        "era_2016_plus_clusters_selected": int(min(len(b_16plus), q_16plus)),
    }


def _build_erddap_url(
    t_start: dt.date,
    t_end: dt.date,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
) -> str:
    t0 = f"{t_start.isoformat()}T12:00:00Z"
    t1 = f"{t_end.isoformat()}T12:00:00Z"
    slice_spec = (
        f"[({t0}):1:({t1})]"
        f"[({lat_min:.3f}):1:({lat_max:.3f})]"
        f"[({lon_min:.3f}):1:({lon_max:.3f})]"
    )
    query = ",".join(f"{var}{slice_spec}" for var in ERDDAP_VARIABLES)
    return f"{ERDDAP_BASE_URL}.csv?{quote(query, safe='()[]:,')}"


def _fetch_from_pacioos(
    t_start: dt.date,
    t_end: dt.date,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    needed_pixels: set[tuple[float, float]],
    cluster_id: str,
) -> pd.DataFrame:
    url = _build_erddap_url(t_start, t_end, lat_min, lat_max, lon_min, lon_max)
    last_err: Exception | None = None
    resp_text: str | None = None
    for attempt in range(3):
        try:
            resp = _get_session().get(url, timeout=60)
            if resp.status_code == 200:
                resp_text = resp.text
                break
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (2**attempt))
                continue
            raise RuntimeError(f"PacIOOS HTTP {resp.status_code} for {cluster_id}: {resp.text[:200]}")
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * (2**attempt))

    if resp_text is None:
        raise RuntimeError(f"PacIOOS failed for {cluster_id}: {last_err}")

    raw_df = pd.read_csv(io.StringIO(resp_text), skiprows=[1])
    raw_df["lat_r"] = pd.to_numeric(raw_df["latitude"], errors="coerce").round(3)
    raw_df["lon_r"] = pd.to_numeric(raw_df["longitude"], errors="coerce").round(3)
    mask = [
        (float(la), float(lo)) in needed_pixels
        for la, lo in zip(raw_df["lat_r"], raw_df["lon_r"])
    ]
    return raw_df.loc[
        mask,
        ["time", "lat_r", "lon_r", "CRW_SST", "CRW_SSTANOMALY", "CRW_HOTSPOT", "CRW_DHW"],
    ].rename(columns={"lat_r": "grid_lat", "lon_r": "grid_lon"})


def _fetch_one_oceanwatch_var(
    ds_id: str,
    src_var: str,
    out_var: str,
    t_start: dt.date,
    t_end: dt.date,
    lat_min: float,
    lat_max: float,
    ow_lon_min: float,
    ow_lon_max: float,
    needed_pixels: set[tuple[float, float]],
) -> pd.DataFrame:
    t0 = f"{t_start.isoformat()}T12:00:00Z"
    t1 = f"{t_end.isoformat()}T12:00:00Z"
    slice_spec = (
        f"[({t0}):1:({t1})]"
        f"[({lat_min:.3f}):1:({lat_max:.3f})]"
        f"[({ow_lon_min:.3f}):1:({ow_lon_max:.3f})]"
    )
    url = f"{OCEANWATCH_BASE_URL}/{ds_id}.csv?{quote(f'{src_var}{slice_spec}', safe='()[]:,')}"
    last_err: Exception | None = None
    resp_text: str | None = None
    for attempt in range(3):
        try:
            resp = _get_session().get(url, timeout=75)
            if resp.status_code == 200:
                resp_text = resp.text
                break
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (2**attempt))
                continue
            raise RuntimeError(f"OceanWatch HTTP {resp.status_code} for {ds_id}: {resp.text[:200]}")
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * (2**attempt))

    if resp_text is None:
        raise RuntimeError(f"OceanWatch failed for {ds_id}: {last_err}")

    df = pd.read_csv(io.StringIO(resp_text), skiprows=[1])
    df["grid_lat"] = pd.to_numeric(df["latitude"], errors="coerce").round(3)
    lon_360 = pd.to_numeric(df["longitude"], errors="coerce")
    df["grid_lon"] = ((lon_360 + 180.0) % 360.0 - 180.0).round(3)
    mask = [
        (float(la), float(lo)) in needed_pixels
        for la, lo in zip(df["grid_lat"], df["grid_lon"])
    ]
    return df.loc[mask, ["time", "grid_lat", "grid_lon", src_var]].rename(
        columns={src_var: out_var}
    )


def _fetch_from_oceanwatch(
    t_start: dt.date,
    t_end: dt.date,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    needed_pixels: set[tuple[float, float]],
) -> pd.DataFrame:
    ow_lon_min = round((lon_min + 360.0) % 360.0, 3)
    ow_lon_max = round((lon_max + 360.0) % 360.0, 3)
    with ThreadPoolExecutor(max_workers=4) as sub_pool:
        futs = [
            sub_pool.submit(
                _fetch_one_oceanwatch_var,
                ds_id,
                src_var,
                out_var,
                t_start,
                t_end,
                lat_min,
                lat_max,
                ow_lon_min,
                ow_lon_max,
                needed_pixels,
            )
            for ds_id, src_var, out_var in OCEANWATCH_DATASETS
        ]
        dfs = [f.result() for f in futs]

    merged = dfs[0]
    for nxt in dfs[1:]:
        merged = merged.merge(nxt, on=["time", "grid_lat", "grid_lon"], how="inner")
    return merged[["time", "grid_lat", "grid_lon", "CRW_SST", "CRW_SSTANOMALY", "CRW_HOTSPOT", "CRW_DHW"]]


def _fetch_and_cache_cluster(
    cluster_id: str,
    cluster_df: pd.DataFrame,
    *,
    mirror: str = "oceanwatch",
    force_refresh: bool = False,
) -> tuple[str, str, int]:
    """Download one tight bbox cluster from ERDDAP and cache needed pixels to gzipped CSV."""
    cache_path = CLUSTER_CACHE_DIR / f"{cluster_id}.csv.gz"
    if cache_path.is_file() and not force_refresh:
        return cluster_id, "cached", 0

    min_obs = cluster_df["obs_date"].min()
    max_obs = cluster_df["obs_date"].max()
    t_start = max(CRW_COVERAGE_START_DATE, min_obs - dt.timedelta(days=LOOKBACK_DAYS - 1))
    t_end = max_obs

    lat_min = float(cluster_df["grid_lat"].min())
    lat_max = float(cluster_df["grid_lat"].max())
    lon_min = float(cluster_df["grid_lon"].min())
    lon_max = float(cluster_df["grid_lon"].max())

    needed_pixels = {
        (round(float(r.grid_lat), 3), round(float(r.grid_lon), 3))
        for r in cluster_df[["grid_lat", "grid_lon"]].drop_duplicates().itertuples(index=False)
    }

    if mirror == "pacioos":
        try:
            filtered = _fetch_from_pacioos(
                t_start, t_end, lat_min, lat_max, lon_min, lon_max, needed_pixels, cluster_id
            )
        except Exception:
            filtered = _fetch_from_oceanwatch(
                t_start, t_end, lat_min, lat_max, lon_min, lon_max, needed_pixels
            )
    else:
        try:
            filtered = _fetch_from_oceanwatch(
                t_start, t_end, lat_min, lat_max, lon_min, lon_max, needed_pixels
            )
        except Exception:
            filtered = _fetch_from_pacioos(
                t_start, t_end, lat_min, lat_max, lon_min, lon_max, needed_pixels, cluster_id
            )

    tmp_path = CACHE_DIR / f".tmp_{cluster_id}_{threading.get_ident()}.csv.gz"
    with gzip.open(tmp_path, "wt", encoding="utf-8", compresslevel=5) as gz:
        filtered.to_csv(gz, index=False)
    tmp_path.replace(cache_path)
    return cluster_id, "downloaded", int(len(filtered))


def run_matching_pipeline(
    *,
    max_clusters: int | None = 450,
    workers: int = 4,
    offline_only: bool = False,
    force_refresh: bool = False,
) -> dict[str, Any]:
    start_t = time.perf_counter()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    CLUSTER_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    erddap_probe = {"skipped_offline": True} if offline_only else probe_erddap_dataset()
    if not offline_only and not erddap_probe.get("reachable"):
        raise RuntimeError(f"PacIOOS ERDDAP dhw_5km is not reachable: {erddap_probe}")

    ev_elig, pre_audit = load_and_audit_bcodmo_events(CSV_PATH)
    selected_clusters, selection_meta = select_stratified_clusters(
        ev_elig, max_clusters=max_clusters
    )
    selected_set = set(selected_clusters)
    ev_sub = ev_elig.loc[ev_elig["cluster_id"].isin(selected_set)].copy()

    # Fetch missing clusters with resumable caching
    cluster_groups = {
        cid: grp.copy() for cid, grp in ev_sub.groupby("cluster_id", sort=False)
    }
    cached_count = 0
    downloaded_count = 0
    failed_clusters: list[dict[str, str]] = []

    if offline_only:
        available_cids = [
            cid for cid in selected_clusters if (CLUSTER_CACHE_DIR / f"{cid}.csv.gz").is_file()
        ]
        cached_count = len(available_cids)
        print(f"Offline mode: found {cached_count}/{len(selected_clusters)} cached clusters.")
    else:
        pending = [
            cid
            for cid in selected_clusters
            if force_refresh or not (CLUSTER_CACHE_DIR / f"{cid}.csv.gz").is_file()
        ]
        cached_count = len(selected_clusters) - len(pending)
        print(
            f"Matching {len(ev_sub)} events across {len(selected_clusters)} clusters "
            f"({cached_count} already cached, {len(pending)} to fetch with {workers} workers)...",
            flush=True,
        )
        if pending:
            with ThreadPoolExecutor(max_workers=max(1, min(workers, 6))) as pool:
                futures = {
                    pool.submit(
                        _fetch_and_cache_cluster,
                        cid,
                        cluster_groups[cid],
                        mirror="pacioos" if (idx % 3 == 0) else "oceanwatch",
                        force_refresh=force_refresh,
                    ): cid
                    for idx, cid in enumerate(pending)
                }
                done_n = 0
                for fut in as_completed(futures):
                    cid = futures[fut]
                    done_n += 1
                    try:
                        _, mode, nrows = fut.result()
                        if mode == "downloaded":
                            downloaded_count += 1
                        else:
                            cached_count += 1
                        if done_n % 10 == 0 or done_n == len(pending):
                            print(
                                f"  ERDDAP progress: {done_n}/{len(pending)} "
                                f"(downloaded={downloaded_count}, failed={len(failed_clusters)}, "
                                f"elapsed={time.perf_counter()-start_t:.1f}s)",
                                flush=True,
                            )
                    except Exception as exc:
                        failed_clusters.append({"cluster_id": cid, "error": str(exc)})
                        print(f"  WARN failed cluster {cid}: {exc}")

    # Compute exact features via shared contract
    matched_rows: list[dict[str, Any]] = []
    parity_samples: list[dict[str, Any]] = []
    land_pixel_exclusions = 0
    insufficient_history_exclusions = 0
    missing_cache_exclusions = 0
    indian_land_exclusions = 0
    indian_history_exclusions = 0

    today_ref = dt.datetime.now(dt.timezone.utc).date()
    for cid in selected_clusters:
        cache_path = CLUSTER_CACHE_DIR / f"{cid}.csv.gz"
        if not cache_path.is_file():
            missing_cache_exclusions += len(cluster_groups[cid])
            continue
        cl_ts = pd.read_csv(cache_path)
        cl_ts["grid_lat"] = pd.to_numeric(cl_ts["grid_lat"], errors="coerce").round(3)
        cl_ts["grid_lon"] = pd.to_numeric(cl_ts["grid_lon"], errors="coerce").round(3)

        by_px = {
            (round(float(la), 3), round(float(lo), 3)): grp
            for (la, lo), grp in cl_ts.groupby(["grid_lat", "grid_lon"], sort=False)
        }

        for row in cluster_groups[cid].itertuples(index=False):
            px_key = (round(float(row.grid_lat), 3), round(float(row.grid_lon), 3))
            px_df = by_px.get(px_key)
            if px_df is None or len(px_df) == 0:
                land_pixel_exclusions += 1
                if row.in_indian_region:
                    indian_land_exclusions += 1
                continue

            try:
                feats = compute_features_from_daily_series(
                    px_df,
                    float(row.Latitude_Degrees),
                    float(row.Longitude_Degrees),
                    row.obs_date,
                    today_utc=today_ref,
                )
            except NoOceanPixelDataError:
                land_pixel_exclusions += 1
                if row.in_indian_region:
                    indian_land_exclusions += 1
                continue
            except InsufficientHistoryError:
                insufficient_history_exclusions += 1
                if row.in_indian_region:
                    indian_history_exclusions += 1
                continue

            record: dict[str, Any] = {
                "Site_ID": int(row.Site_ID),
                "obs_date": row.obs_date.isoformat(),
                "Date_Year": int(row.Date_Year),
                "Percent_Bleaching": round(float(row.Percent_Bleaching), 4),
                "target": int(row.target),
                "Latitude_Degrees": float(row.Latitude_Degrees),
                "Longitude_Degrees": float(row.Longitude_Degrees),
                "grid_lat": float(row.grid_lat),
                "grid_lon": float(row.grid_lon),
                "grid_distance_km": float(row.grid_distance_km),
                "Data_Source": str(row.Data_Source),
                "date_precision": str(row.date_precision),
                "is_day_15_any": bool(row.is_day_15_any),
                "Country_Name": None if pd.isna(row.Country_Name) else str(row.Country_Name),
                "Realm_Name": None if pd.isna(row.Realm_Name) else str(row.Realm_Name),
                "Ecoregion_Name": None if pd.isna(row.Ecoregion_Name) else str(row.Ecoregion_Name),
                "in_indian_region": bool(row.in_indian_region),
                "is_india_country": bool(row.is_india_country),
                "cluster_id": cid,
            }
            for fn in FEATURE_NAMES:
                record[fn] = feats[fn]
            matched_rows.append(record)

            # Save up to 10 parity test cases (prefer Indian region + global mix)
            if len(parity_samples) < 10 and (
                row.in_indian_region or len(parity_samples) >= 5
            ):
                obs_str = row.obs_date.isoformat()
                start_str = (row.obs_date - dt.timedelta(days=LOOKBACK_DAYS - 1)).isoformat()
                sub_px = px_df.copy()
                sub_px["_d"] = pd.to_datetime(sub_px["time"], utc=True).dt.strftime("%Y-%m-%d")
                sub_px = sub_px[(sub_px["_d"] >= start_str) & (sub_px["_d"] <= obs_str)]
                parity_samples.append(
                    {
                        "site_id": int(row.Site_ID),
                        "obs_date": obs_str,
                        "latitude_deg": float(row.Latitude_Degrees),
                        "longitude_deg": float(row.Longitude_Degrees),
                        "grid_lat": float(row.grid_lat),
                        "grid_lon": float(row.grid_lon),
                        "in_indian_region": bool(row.in_indian_region),
                        "expected_features": feats,
                        "daily_series": sub_px[
                            ["time", "CRW_SST", "CRW_SSTANOMALY", "CRW_HOTSPOT", "CRW_DHW"]
                        ].to_dict(orient="records"),
                    }
                )

    matched_df = pd.DataFrame(matched_rows)
    if len(matched_df) == 0:
        raise RuntimeError("Matching produced 0 valid rows!")

    # Guarantee zero (Site_ID, obs_date) duplicates
    matched_df = matched_df.drop_duplicates(subset=["Site_ID", "obs_date"]).reset_index(drop=True)
    matched_df.to_csv(MATCHED_EVENTS_CSV, index=False)
    PARITY_SERIES_JSON.write_text(json.dumps(parity_samples, indent=2), encoding="utf-8")

    indian_matched = matched_df[matched_df["in_indian_region"]]
    india_country_matched = matched_df[matched_df["is_india_country"]]
    day_rep_matched = matched_df[matched_df["date_precision"] == "day_reported"]

    audit_report: dict[str, Any] = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "runtime_seconds": round(time.perf_counter() - start_t, 2),
        "bcodmo_source": {
            "csv_path": str(CSV_PATH.relative_to(REPO_ROOT)),
            "csv_sha256": _sha256_file(CSV_PATH),
            **pre_audit,
        },
        "erddap_source": {
            "primary_mirrors": [
                "https://oceanwatch.pifsc.noaa.gov/erddap/griddap/{CRW_sst_v3_1,CRW_sst_anom_v1_0,CRW_hs_v1_0,CRW_dhw_v1_0}",
                ERDDAP_BASE_URL,
            ],
            "base_url": ERDDAP_BASE_URL,
            "dataset_id": CRW_ERDDAP_DATASET_ID,
            "oceanwatch_dataset_ids": [d[0] for d in OCEANWATCH_DATASETS],
            "product_version": CRW_ERDDAP_PRODUCT_VERSION,
            "variables": list(ERDDAP_VARIABLES),
            "probe": erddap_probe,
        },
        "cluster_selection": selection_meta,
        "cache_summary": {
            "cluster_cache_dir": str(CLUSTER_CACHE_DIR.relative_to(REPO_ROOT)),
            "clusters_reused_from_cache": cached_count,
            "clusters_downloaded": downloaded_count,
            "failed_clusters": failed_clusters,
        },
        "matching_outcomes": {
            "candidate_events_in_selected_clusters": int(len(ev_sub)),
            "matched_valid_events": int(len(matched_df)),
            "matched_unique_sites": int(matched_df["Site_ID"].nunique()),
            "matched_positive_events": int(matched_df["target"].sum()),
            "matched_positive_rate_pct": round(float(matched_df["target"].mean() * 100.0), 2),
            "coverage_rate_of_selected_pct": round(
                float(len(matched_df) / max(len(ev_sub), 1) * 100.0), 2
            ),
            "land_pixel_exclusions": land_pixel_exclusions,
            "insufficient_history_exclusions": insufficient_history_exclusions,
            "missing_cache_exclusions": missing_cache_exclusions,
            "matched_grid_distance_km": {
                "mean": round(float(matched_df["grid_distance_km"].mean()), 4),
                "median": round(float(matched_df["grid_distance_km"].median()), 4),
                "max": round(float(matched_df["grid_distance_km"].max()), 4),
            },
            "date_precision_matched": {
                str(k): int(v) for k, v in matched_df["date_precision"].value_counts().items()
            },
            "day_reported_matched_events": int(len(day_rep_matched)),
            "era_counts_matched": {
                "le_2013": int((matched_df["Date_Year"] <= 2013).sum()),
                "2014_2015": int(matched_df["Date_Year"].isin([2014, 2015]).sum()),
                "ge_2016": int((matched_df["Date_Year"] >= 2016).sum()),
            },
            "realm_counts_matched": {
                str(k): int(v) for k, v in matched_df["Realm_Name"].value_counts(dropna=False).items()
            },
        },
        "indian_region_matching": {
            "bbox": {
                "lat_min": INDIAN_LAT_MIN,
                "lat_max": INDIAN_LAT_MAX,
                "lon_min": INDIAN_LON_MIN,
                "lon_max": INDIAN_LON_MAX,
            },
            "eligible_events": pre_audit["indian_region_eligible_events"],
            "matched_events": int(len(indian_matched)),
            "matched_unique_sites": int(indian_matched["Site_ID"].nunique()),
            "matched_positive_events": int(indian_matched["target"].sum()),
            "matched_positive_rate_pct": round(float(indian_matched["target"].mean() * 100.0), 2)
            if len(indian_matched) > 0
            else 0.0,
            "land_pixel_exclusions": indian_land_exclusions,
            "insufficient_history_exclusions": indian_history_exclusions,
            "india_country_matched_events": int(len(india_country_matched)),
            "india_country_positive_events": int(india_country_matched["target"].sum()),
            "countries_in_indian_box": {
                str(k): int(v) for k, v in indian_matched["Country_Name"].value_counts(dropna=False).items()
            },
        },
        "output_files": {
            "matched_events_csv": str(MATCHED_EVENTS_CSV.relative_to(REPO_ROOT)),
            "matched_events_sha256": _sha256_file(MATCHED_EVENTS_CSV),
            "parity_test_series_json": str(PARITY_SERIES_JSON.relative_to(REPO_ROOT)),
        },
    }
    AUDIT_JSON_PATH.write_text(json.dumps(audit_report, indent=2), encoding="utf-8")

    print(
        f"Matching complete: {len(matched_df)} valid events across {matched_df['Site_ID'].nunique()} sites "
        f"(land_excluded={land_pixel_exclusions}, hist_excluded={insufficient_history_exclusions}, "
        f"indian_region={len(indian_matched)}, elapsed={audit_report['runtime_seconds']}s)"
    )
    return audit_report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Match BCO-DMO 773466 bleaching events with NOAA CRW v3.1 ERDDAP daily grid"
    )
    parser.add_argument("--max-clusters", type=int, default=160)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--offline-only", action="store_true")
    parser.add_argument("--force-refresh", action="store_true")
    args = parser.parse_args()
    run_matching_pipeline(
        max_clusters=args.max_clusters,
        workers=args.workers,
        offline_only=args.offline_only,
        force_refresh=args.force_refresh,
    )


if __name__ == "__main__":
    main()
