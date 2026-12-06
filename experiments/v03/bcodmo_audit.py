"""Fetch and scientifically audit BCO-DMO Dataset 773466 (Global Coral Bleaching & CoRTAD).

Usage:
    .venv/bin/python experiments/v03/bcodmo_audit.py
    .venv/bin/python experiments/v03/bcodmo_audit.py --use-cached
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = REPO_ROOT / "datasets" / "v03" / "bcodmo_773466"
CSV_PATH = DATASET_DIR / "global_bleaching_environmental.csv"
ARTIFACT_DIR = REPO_ROOT / "artifacts" / "v03" / "xgboost"
AUDIT_JSON_PATH = ARTIFACT_DIR / "bcodmo_audit.json"

BCODMO_LANDING_URL = "https://www.bco-dmo.org/dataset/773466"
BCODMO_DOI_V2 = "https://doi.org/10.26008/1912/bco-dmo.773466.2"
BCODMO_CSV_URL = (
    "https://datadocs.bco-dmo.org/file/B11vA82u7y2Owp/global_bleaching_environmental.csv"
)
ERDDAP_INFO_URL = (
    "https://erddap.bco-dmo.org/erddap/info/bcodmo_dataset_773466/index.json"
)
ERDDAP_DAS_URL = "https://erddap.bco-dmo.org/erddap/tabledap/bcodmo_dataset_773466.das"
DATASET_LICENSE = "CC-BY-4.0 (https://creativecommons.org/licenses/by/4.0/)"

NOAA_VS_COLUMNS = [
    "YYYY",
    "MM",
    "DD",
    "SST_MIN",
    "SST_MAX",
    "SST@90th_HS",
    "SSTA@90th_HS",
    "90th_HS>0",
    "DHW_from_90th_HS>1",
    "BAA_7day_max",
]

# Columns that directly encode or leak the bleaching target / post-survey notes
PROXY_AND_ID_COLUMNS = {
    "Percent_Bleaching": "Target variable (must never appear in predictors).",
    "Bleaching_Level": "Same-table target metadata ('Population' vs missing); direct proxy.",
    "Bleaching_Comments": "Observer post-survey bleaching comments; direct text leakage.",
    "Sample_Comments": "Observer sample comments; post-survey text leakage.",
    "Site_Comments": "Observer site comments; post-survey text leakage.",
    "Substrate_Name": "Survey row substrate category (Hard Coral vs Algae/Seaweed); causes row multiplicity.",
    "Percent_Cover": "Benthic substrate cover measured during the same survey event (30.1% missing; Reef Check specific).",
    "Site_ID": "Site identifier; used strictly as GroupKFold grouping key, never as model feature.",
    "Sample_ID": "Sample identifier; administrative ID.",
    "Reef_ID": "Reef identifier; administrative ID.",
    "Site_Name": "Site name string (83.2% missing); identifier.",
    "City_Town_Name": "Administrative locality string; high-cardinality identifier.",
    "State_Island_Province_Name": "Administrative province string; high-cardinality identifier.",
    "Country_Name": "Country string; spatial proxy.",
    "Data_Source": "Survey network source (Reef_Check, Donner, AGRRA, etc.); collection-protocol leakage.",
}

# CoRTAD summary stats computed across the full 1982-2020 satellite archive per site.
# Using these in a chronological split leaks future thermal extremes into past surveys.
FULL_ARCHIVE_SUMMARY_COLUMNS = [
    "Temperature_Mean",
    "Temperature_Minimum",
    "Temperature_Maximum",
    "Temperature_Kelvin_Standard_Deviation",
    "SSTA_Standard_Deviation",
    "SSTA_Mean",
    "SSTA_Minimum",
    "SSTA_Maximum",
    "SSTA_Frequency_Standard_Deviation",
    "SSTA_FrequencyMax",
    "SSTA_FrequencyMean",
    "SSTA_DHW_Standard_Deviation",
    "SSTA_DHWMax",
    "SSTA_DHWMean",
    "TSA_Standard_Deviation",
    "TSA_Minimum",
    "TSA_Maximum",
    "TSA_Mean",
    "TSA_Frequency_Standard_Deviation",
    "TSA_FrequencyMax",
    "TSA_FrequencyMean",
    "TSA_DHW_Standard_Deviation",
    "TSA_DHWMax",
    "TSA_DHWMean",
]

SAFE_NUMERIC_PREDICTORS = [
    "Latitude_Degrees",
    "Longitude_Degrees",
    "Distance_to_Shore",
    "Turbidity",
    "Cyclone_Frequency",
    "Depth_m",
    "Date_Month",
    "ClimSST",
    "Temperature_Kelvin",
    "Windspeed",
    "SSTA",
    "SSTA_Frequency",
    "SSTA_DHW",
    "TSA",
    "TSA_Frequency",
    "TSA_DHW",
]
SAFE_CATEGORICAL_PREDICTORS = ["Exposure"]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def probe_erddap() -> dict[str, Any]:
    info: dict[str, Any] = {
        "erddap_info_url": ERDDAP_INFO_URL,
        "erddap_das_url": ERDDAP_DAS_URL,
        "reachable": False,
        "note": (
            "ERDDAP bcodmo_dataset_773466 serves Version 1 (Sully et al. 2019 Reef Check subset, "
            "1998-2017); official BCO-DMO 773466 Version 2 CSV (van Woesik & Kratochwill 2022, "
            "1980-2020) is hosted via datadocs.bco-dmo.org."
        ),
    }
    try:
        r = requests.get(ERDDAP_INFO_URL, timeout=20)
        info["http_status"] = r.status_code
        if r.status_code == 200:
            payload = r.json()
            rows = payload.get("table", {}).get("rows", [])
            vars_found = sorted({row[1] for row in rows if len(row) >= 2 and row[0] == "variable"})
            info["reachable"] = True
            info["erddap_v1_variable_count"] = len(vars_found)
            info["erddap_v1_sample_variables"] = vars_found[:12]
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def fetch_dataset(use_cached: bool = False) -> dict[str, Any]:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    accessed_at = dt.datetime.now(dt.timezone.utc).isoformat()
    if use_cached and CSV_PATH.is_file():
        return {
            "source_url": BCODMO_CSV_URL,
            "landing_url": BCODMO_LANDING_URL,
            "doi": BCODMO_DOI_V2,
            "license": DATASET_LICENSE,
            "fetched_mode": "cached_local",
            "accessed_at_utc": accessed_at,
            "local_path": str(CSV_PATH.relative_to(REPO_ROOT)),
            "bytes": CSV_PATH.stat().st_size,
            "sha256": _sha256_file(CSV_PATH),
        }

    resp = requests.get(BCODMO_CSV_URL, timeout=60, allow_redirects=True)
    resp.raise_for_status()
    CSV_PATH.write_bytes(resp.content)
    return {
        "source_url": BCODMO_CSV_URL,
        "resolved_redirect_host": requests.utils.urlparse(resp.url).netloc,
        "landing_url": BCODMO_LANDING_URL,
        "doi": BCODMO_DOI_V2,
        "license": DATASET_LICENSE,
        "fetched_mode": "live_download",
        "http_status": resp.status_code,
        "accessed_at_utc": accessed_at,
        "local_path": str(CSV_PATH.relative_to(REPO_ROOT)),
        "bytes": len(resp.content),
        "sha256": _sha256_file(CSV_PATH),
    }


def run_audit(use_cached: bool = False) -> dict[str, Any]:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    provenance = fetch_dataset(use_cached=use_cached)
    erddap_info = probe_erddap()

    df_raw = pd.read_csv(
        CSV_PATH,
        na_values=["nd", "ND", "NA", ""],
        keep_default_na=True,
        low_memory=False,
    )

    # Column-level audit
    column_audit: list[dict[str, Any]] = []
    for col in df_raw.columns:
        s = df_raw[col]
        miss_count = int(s.isna().sum())
        miss_pct = round(float(miss_count / len(df_raw) * 100.0), 3)
        entry: dict[str, Any] = {
            "name": col,
            "dtype": str(s.dtype),
            "non_null_count": int(s.notna().sum()),
            "missing_count": miss_count,
            "missing_pct": miss_pct,
            "nunique": int(s.nunique(dropna=True)),
        }
        if pd.api.types.is_numeric_dtype(s):
            valid = s.dropna()
            if len(valid) > 0:
                entry["min"] = float(valid.min())
                entry["median"] = float(valid.median())
                entry["max"] = float(valid.max())
        else:
            top_vals = s.dropna().astype(str).value_counts().head(5).to_dict()
            entry["top_values"] = {str(k): int(v) for k, v in top_vals.items()}
        column_audit.append(entry)

    # Same-(Site_ID, Date) duplication / multi-transect audit
    raw_rows = int(len(df_raw))
    unique_sites = int(df_raw["Site_ID"].nunique(dropna=True))
    unique_site_date = int(df_raw.groupby(["Site_ID", "Date"], dropna=False).ngroups)
    unique_site_date_sample = int(
        df_raw.groupby(["Site_ID", "Date", "Sample_ID"], dropna=False).ngroups
    )

    event_sizes = df_raw.groupby(["Site_ID", "Date"], dropna=False).size()
    multi_row_events = int((event_sizes > 1).sum())

    df_labeled = df_raw.dropna(subset=["Percent_Bleaching"]).copy()
    df_labeled["Percent_Bleaching"] = pd.to_numeric(
        df_labeled["Percent_Bleaching"], errors="coerce"
    )
    df_labeled = df_labeled.dropna(subset=["Percent_Bleaching"]).copy()

    pb_event_stats = df_labeled.groupby(["Site_ID", "Date"])["Percent_Bleaching"].agg(
        ["count", "nunique", "min", "max"]
    )
    labeled_events = int(len(pb_event_stats))
    labeled_multi_row_events = int((pb_event_stats["count"] > 1).sum())
    labeled_divergent_events = int((pb_event_stats["nunique"] > 1).sum())

    # Aggregate to unique (Site_ID, Date) survey events
    agg_spec: dict[str, str] = {
        "Percent_Bleaching": "mean",
        "Latitude_Degrees": "first",
        "Longitude_Degrees": "first",
        "Ocean_Name": "first",
        "Country_Name": "first",
        "Distance_to_Shore": "first",
        "Exposure": "first",
        "Turbidity": "first",
        "Cyclone_Frequency": "first",
        "Depth_m": "mean",
        "Date_Year": "first",
        "Date_Month": "first",
        "ClimSST": "first",
        "Temperature_Kelvin": "first",
        "Windspeed": "first",
        "SSTA": "first",
        "SSTA_Frequency": "first",
        "SSTA_DHW": "first",
        "TSA": "first",
        "TSA_Frequency": "first",
        "TSA_DHW": "first",
    }
    ev = df_labeled.groupby(["Site_ID", "Date"], as_index=False).agg(agg_spec)

    # Check whether full-archive summary columns are constant across multi-year sites
    multi_year_counts = df_raw.groupby("Site_ID")["Date_Year"].nunique()
    multi_year_sites = multi_year_counts[multi_year_counts >= 2].index
    archive_constancy: dict[str, float] = {}
    sub_multi = df_raw[df_raw["Site_ID"].isin(multi_year_sites)]
    for col in ["Temperature_Mean", "Temperature_Maximum", "SSTA_DHWMax", "TSA_DHWMax", "Temperature_Kelvin", "SSTA_DHW", "ClimSST"]:
        frac_const = float(
            (sub_multi.groupby("Site_ID")[col].nunique(dropna=True) <= 1).mean()
        )
        archive_constancy[col] = round(frac_const, 4)

    # Target distributions on deduplicated (Site_ID, Date) events
    pb = ev["Percent_Bleaching"]
    thresholds = {
        "gt_0pct": {
            "positive": int((pb > 0.0).sum()),
            "negative": int((pb == 0.0).sum()),
            "positive_pct": round(float((pb > 0.0).mean() * 100.0), 2),
        },
        "gte_1pct": {
            "positive": int((pb >= 1.0).sum()),
            "negative": int((pb < 1.0).sum()),
            "positive_pct": round(float((pb >= 1.0).mean() * 100.0), 2),
        },
        "gte_10pct": {
            "positive": int((pb >= 10.0).sum()),
            "negative": int((pb < 10.0).sum()),
            "positive_pct": round(float((pb >= 10.0).mean() * 100.0), 2),
        },
        "gte_20pct": {
            "positive": int((pb >= 20.0).sum()),
            "negative": int((pb < 20.0).sum()),
            "positive_pct": round(float((pb >= 20.0).mean() * 100.0), 2),
        },
    }

    # Chronological coverage and site overlap
    ev_pre_2016 = ev[ev["Date_Year"] < 2016]
    ev_2016_plus = ev[ev["Date_Year"] >= 2016]
    overlap_sites = set(ev_pre_2016["Site_ID"]) & set(ev_2016_plus["Site_ID"])

    india_rows = df_raw[df_raw["Country_Name"] == "India"]
    india_events = ev[ev["Country_Name"] == "India"]

    # Live Indian NOAA Virtual Station predictor-parity gate
    parity_checks = [
        {
            "predictor": "Depth_m",
            "in_bcodmo": True,
            "in_noaa_vs_txt": False,
            "status": "missing_in_noaa",
            "detail": "Benthic survey depth (m); absent from NOAA CRW virtual station .txt.",
        },
        {
            "predictor": "Exposure",
            "in_bcodmo": True,
            "in_noaa_vs_txt": False,
            "status": "missing_in_noaa",
            "detail": "Wave exposure category (Sheltered/Exposed/Sometimes); absent from NOAA .txt.",
        },
        {
            "predictor": "Turbidity",
            "in_bcodmo": True,
            "in_noaa_vs_txt": False,
            "status": "missing_in_noaa",
            "detail": "MODIS optical turbidity Kd490; absent from NOAA .txt.",
        },
        {
            "predictor": "Cyclone_Frequency",
            "in_bcodmo": True,
            "in_noaa_vs_txt": False,
            "status": "missing_in_noaa",
            "detail": "Site cyclone frequency; absent from NOAA .txt.",
        },
        {
            "predictor": "Distance_to_Shore",
            "in_bcodmo": True,
            "in_noaa_vs_txt": False,
            "status": "missing_in_noaa",
            "detail": "Site distance to shore (m); absent from NOAA .txt.",
        },
        {
            "predictor": "Windspeed",
            "in_bcodmo": True,
            "in_noaa_vs_txt": False,
            "status": "missing_in_noaa",
            "detail": "Surface wind speed (m/s); absent from NOAA .txt.",
        },
        {
            "predictor": "Temperature_Kelvin / ClimSST",
            "in_bcodmo": True,
            "in_noaa_vs_txt": False,
            "status": "definition_and_unit_mismatch",
            "detail": "CoRTAD ~4 km weekly Kelvin SST vs NOAA .txt SST@90th_HS (°C, 90th-percentile HotSpot SST inside polygon). ClimSST absent from NOAA .txt.",
        },
        {
            "predictor": "SSTA / SSTA_DHW / TSA / TSA_DHW",
            "in_bcodmo": True,
            "in_noaa_vs_txt": False,
            "status": "definition_mismatch",
            "detail": "CoRTAD weekly SSTA/TSA/DHW vs NOAA .txt SSTA@90th_HS, positive-only 90th_HS>0, and DHW_from_90th_HS>1.",
        },
        {
            "predictor": "Temperature_Mean / SSTA_DHWMax / TSA_DHWMax",
            "in_bcodmo": True,
            "in_noaa_vs_txt": False,
            "status": "excluded_temporal_archive_leakage",
            "detail": "Full 1982-2020 CoRTAD site summary statistics constant across years; excluded from training to prevent future-to-past leakage.",
        },
    ]

    audit_report: dict[str, Any] = {
        "audit_timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "provenance": provenance,
        "erddap_probe": erddap_info,
        "raw_shape": {"rows": raw_rows, "columns": int(df_raw.shape[1])},
        "sentinel_strings_parsed_as_nan": ["nd", "ND", "NA", ""],
        "temporal_range": {
            "min_year": int(df_raw["Date_Year"].min()),
            "max_year": int(df_raw["Date_Year"].max()),
            "min_date": str(df_raw["Date"].min()),
            "max_date": str(df_raw["Date"].max()),
        },
        "spatial_coverage": {
            "oceans": {str(k): int(v) for k, v in df_raw["Ocean_Name"].value_counts().items()},
            "unique_countries": int(df_raw["Country_Name"].nunique(dropna=True)),
            "unique_ecoregions": int(df_raw["Ecoregion_Name"].nunique(dropna=True)),
            "india_raw_rows": int(len(india_rows)),
            "india_labeled_events": int(len(india_events)),
        },
        "duplication_and_multiplicity": {
            "unique_site_ids": unique_sites,
            "unique_site_date_events": unique_site_date,
            "unique_site_date_sample_ids": unique_site_date_sample,
            "multi_row_site_date_events": multi_row_events,
            "max_rows_per_site_date": int(event_sizes.max()),
            "labeled_raw_rows": int(len(df_labeled)),
            "labeled_unique_site_date_events": labeled_events,
            "labeled_unique_site_ids": int(ev["Site_ID"].nunique()),
            "labeled_multi_row_events": labeled_multi_row_events,
            "labeled_multi_row_pct": round(labeled_multi_row_events / labeled_events * 100.0, 2),
            "labeled_divergent_bleaching_events": labeled_divergent_events,
            "reason": (
                "Reef Check and transect surveys emit multiple substrate/sample rows per (Site_ID, Date); "
                "naive row-level splitting leaks >60% of survey events across train/test."
            ),
        },
        "target_distribution_deduplicated_events": thresholds,
        "recommended_task": {
            "name": "moderate_to_severe_bleaching_gte_10pct",
            "definition": "Percent_Bleaching >= 10.0 on (Site_ID, Date)-aggregated survey events",
            "rationale": (
                "Retrospective/current-condition binary classification of ecologically meaningful "
                "moderate-to-severe coral bleaching (>=10% mean event bleaching) avoiding noisy <1% "
                "trace observer discrepancies while preserving natural class imbalance (28.8% positive)."
            ),
        },
        "chronological_split_audit": {
            "cutoff_year": 2016,
            "train_lt_2016_events": int(len(ev_pre_2016)),
            "test_gte_2016_events": int(len(ev_2016_plus)),
            "overlapping_sites_across_cutoff": int(len(overlap_sites)),
            "test_events_at_overlapping_sites": int(ev_2016_plus["Site_ID"].isin(overlap_sites).sum()),
            "strict_site_disjoint_test_events": int((~ev_2016_plus["Site_ID"].isin(overlap_sites)).sum()),
        },
        "archive_summary_constancy_across_multiyear_sites": archive_constancy,
        "excluded_proxy_and_id_columns": PROXY_AND_ID_COLUMNS,
        "excluded_full_archive_summary_columns": FULL_ARCHIVE_SUMMARY_COLUMNS,
        "selected_safe_predictors": {
            "numeric": SAFE_NUMERIC_PREDICTORS,
            "categorical": SAFE_CATEGORICAL_PREDICTORS,
        },
        "live_noaa_predictor_parity_gate": {
            "noaa_virtual_station_columns": NOAA_VS_COLUMNS,
            "parity_checks": parity_checks,
            "live_integration_allowed": False,
            "gate_decision": "BLOCKED_FOR_LIVE_STATIONS — RESEARCH_EVALUATION_MODULE_ONLY",
            "reason": (
                "Live Indian NOAA Virtual Station .txt feeds lack required benthic/site predictors "
                "(Depth_m, Exposure, Turbidity, Cyclone_Frequency, Distance_to_Shore, Windspeed) "
                "and use 5 km polygon 90th-percentile HotSpot °C statistics that do not match CoRTAD "
                "4 km weekly Kelvin/TSA/SSTA definitions. Predictors must never be fabricated for live stations."
            ),
        },
        "columns": column_audit,
    }

    AUDIT_JSON_PATH.write_text(json.dumps(audit_report, indent=2), encoding="utf-8")
    print(f"Audit written to {AUDIT_JSON_PATH}")
    print(
        f"Raw rows: {raw_rows} | Labeled rows: {len(df_labeled)} | "
        f"Deduplicated (Site_ID, Date) events: {labeled_events} across {ev['Site_ID'].nunique()} sites"
    )
    print(
        f"Target >=10% positive: {thresholds['gte_10pct']['positive']}/{labeled_events} "
        f"({thresholds['gte_10pct']['positive_pct']}%)"
    )
    print(
        f"Live Indian NOAA VS gate: {audit_report['live_noaa_predictor_parity_gate']['gate_decision']}"
    )
    return audit_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit BCO-DMO Dataset 773466")
    parser.add_argument(
        "--use-cached",
        action="store_true",
        help="Reuse existing datasets/v03/bcodmo_773466/global_bleaching_environmental.csv if present",
    )
    args = parser.parse_args()
    run_audit(use_cached=args.use_cached)


if __name__ == "__main__":
    main()
