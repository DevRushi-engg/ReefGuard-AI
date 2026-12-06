"""Historical audit of NOAA CRW Virtual Station datasets for ReefGuard AI v0.3 (Phase 2).

Uses ``app.services.climate`` parsing logic on all 3 allowlisted stations
(``lakshadweep``, ``gulf_of_kutch``, ``gulf_of_mannar``) to check:
- Raw chronological ordering and duplicate dates
- Sentinel / out-of-range / missing values per variable
- Strict daily calendar-day gaps (``freq='D'``)
- First valid dates (DHW, BAA, and per-variable non-null ranges)
- Total coverage and valid LSTM lookback/horizon window counts

Outputs ``artifacts/v03/lstm/noaa_historical_audit.json``.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.climate import (  # noqa: E402
    ALLOWLISTED_STATIONS,
    EXPECTED_HEADER,
    NUMERIC_FIELDS,
    fetch_noaa_raw_bytes,
    parse_noaa_station_text,
    parse_number,
)


def _find_latest_cached_txt(station_id: str, noaa_dir: Path) -> Path | None:
    station_dir = noaa_dir / station_id
    if not station_dir.is_dir():
        return None
    candidates = sorted(
        station_dir.glob("*.txt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def _inspect_raw_lines(text: str) -> dict[str, Any]:
    lines = text.splitlines()
    header_indices = [i for i, line in enumerate(lines) if line.split() == EXPECTED_HEADER]
    if len(header_indices) != 1:
        raise ValueError(f"Expected 1 NOAA header line, found {len(header_indices)}")

    raw_dates: list[dt.date] = []
    seen_dates: set[dt.date] = set()
    duplicate_dates: list[str] = []
    out_of_order_count = 0
    sentinel_counts: dict[str, int] = {f: 0 for f in NUMERIC_FIELDS}
    raw_value_counts: dict[str, int] = {f: 0 for f in NUMERIC_FIELDS}

    prev_date: dt.date | None = None
    for line in lines[header_indices[0] + 1 :]:
        if not line.strip():
            continue
        cells = line.split()
        if len(cells) != len(EXPECTED_HEADER):
            raise ValueError(f"Unexpected row width {len(cells)} != {len(EXPECTED_HEADER)}")
        y, m, d = map(int, cells[:3])
        obs_date = dt.date(y, m, d)
        raw_dates.append(obs_date)
        if obs_date in seen_dates:
            duplicate_dates.append(obs_date.isoformat())
        seen_dates.add(obs_date)
        if prev_date is not None and obs_date < prev_date:
            out_of_order_count += 1
        prev_date = obs_date

        for field, cell in zip(NUMERIC_FIELDS, cells[3:]):
            raw_value_counts[field] += 1
            if parse_number(cell, field) is None:
                sentinel_counts[field] += 1

    return {
        "raw_row_count": len(raw_dates),
        "raw_chronological": out_of_order_count == 0,
        "raw_out_of_order_transitions": out_of_order_count,
        "raw_duplicate_date_count": len(duplicate_dates),
        "raw_duplicate_dates": duplicate_dates[:20],
        "raw_sentinel_or_invalid_counts": sentinel_counts,
    }


def _find_contiguous_gaps(missing_dates: pd.DatetimeIndex) -> list[dict[str, Any]]:
    if len(missing_dates) == 0:
        return []
    gaps: list[dict[str, Any]] = []
    run_start = missing_dates[0]
    prev = missing_dates[0]
    run_len = 1
    for ts in missing_dates[1:]:
        if (ts - prev).days == 1:
            run_len += 1
            prev = ts
        else:
            gaps.append(
                {
                    "start": run_start.date().isoformat(),
                    "end": prev.date().isoformat(),
                    "days": run_len,
                }
            )
            run_start = ts
            prev = ts
            run_len = 1
    gaps.append(
        {
            "start": run_start.date().isoformat(),
            "end": prev.date().isoformat(),
            "days": run_len,
        }
    )
    return gaps


def _count_valid_windows(
    df_daily: pd.DataFrame,
    feature_cols: list[str],
    lookback: int = 60,
    horizons: tuple[int, ...] = (7, 14, 30),
) -> int:
    feat_valid = df_daily[feature_cols].notna().all(axis=1).to_numpy()
    target_valid = df_daily["sst_c"].notna().to_numpy()
    n = len(df_daily)
    max_h = max(horizons)
    count = 0
    for t in range(lookback - 1, n - max_h):
        if feat_valid[t - lookback + 1 : t + 1].all() and all(
            target_valid[t + h] for h in horizons
        ):
            count += 1
    return count


def audit_station(
    station_id: str,
    *,
    noaa_dir: Path,
    fetch_live: bool = False,
) -> dict[str, Any]:
    meta = ALLOWLISTED_STATIONS[station_id]
    source_kind = "cached"
    source_path: Path | None = _find_latest_cached_txt(station_id, noaa_dir)

    if fetch_live or source_path is None:
        raw_bytes = fetch_noaa_raw_bytes(meta["url"])
        source_kind = "live_fetch"
        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        text = raw_bytes.decode("utf-8-sig")
        source_ref = meta["url"]
    else:
        raw_bytes = source_path.read_bytes()
        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        text = raw_bytes.decode("utf-8-sig")
        source_ref = str(source_path.relative_to(REPO_ROOT))

    raw_stats = _inspect_raw_lines(text)
    # Use a safe upper-bound reference date if local machine clock lags or matches NOAA
    parsed = parse_noaa_station_text(
        text,
        today_utc=max(dt.datetime.now(dt.timezone.utc).date(), dt.date(2026, 12, 31)),
    )

    df = pd.DataFrame(parsed.rows)
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()

    start_date = df.index.min()
    end_date = df.index.max()
    full_calendar = pd.date_range(start=start_date, end=end_date, freq="D")
    df_daily = df.reindex(full_calendar)

    missing_idx = df_daily.index.difference(df.index)
    gap_runs = _find_contiguous_gaps(missing_idx)

    variable_stats: dict[str, Any] = {}
    for col in NUMERIC_FIELDS:
        series = pd.to_numeric(df_daily[col], errors="coerce")
        non_null_count = int(series.notna().sum())
        missing_count = int(series.isna().sum())
        total_days = int(len(df_daily))
        valid_dates = series.dropna().index
        first_valid = valid_dates.min().date().isoformat() if len(valid_dates) > 0 else None
        last_valid = valid_dates.max().date().isoformat() if len(valid_dates) > 0 else None
        vals = series.dropna().to_numpy(dtype=np.float64)
        variable_stats[col] = {
            "non_null_days": non_null_count,
            "missing_days_on_daily_grid": missing_count,
            "missing_pct_on_daily_grid": round(100.0 * missing_count / total_days, 4),
            "first_non_null_date": first_valid,
            "last_non_null_date": last_valid,
            "min": round(float(np.min(vals)), 4) if len(vals) > 0 else None,
            "max": round(float(np.max(vals)), 4) if len(vals) > 0 else None,
            "mean": round(float(np.mean(vals)), 4) if len(vals) > 0 else None,
            "std": round(float(np.std(vals)), 4) if len(vals) > 0 else None,
        }

    # Check consecutive valid tail length for live inference readiness
    tail_valid_sst = 0
    for val in reversed(df_daily["sst_c"].notna().to_numpy()):
        if bool(val):
            tail_valid_sst += 1
        else:
            break

    windows_4var = _count_valid_windows(
        df_daily, ["sst_c", "anomaly_c", "sst_min_c", "sst_max_c"]
    )
    windows_2var = _count_valid_windows(df_daily, ["sst_c", "anomaly_c"])

    return {
        "station_id": station_id,
        "station_name": parsed.station_name,
        "source_kind": source_kind,
        "source_ref": source_ref,
        "raw_sha256": sha256,
        "lat": parsed.lat,
        "lon": parsed.lon,
        "first_valid_dhw_date": (
            parsed.first_valid_dhw_date.isoformat() if parsed.first_valid_dhw_date else None
        ),
        "first_valid_baa_date": (
            parsed.first_valid_baa_date.isoformat() if parsed.first_valid_baa_date else None
        ),
        "start_date": start_date.date().isoformat(),
        "end_date": end_date.date().isoformat(),
        "expected_calendar_days": int(len(full_calendar)),
        "observed_row_count": int(len(df)),
        "missing_calendar_day_count": int(len(missing_idx)),
        "calendar_coverage_pct": round(100.0 * len(df) / len(full_calendar), 4),
        "calendar_gap_runs_count": len(gap_runs),
        "calendar_gap_runs": gap_runs[:50],
        "consecutive_valid_sst_tail_days": tail_valid_sst,
        "valid_windows_L60_H7_14_30_with_min_max": windows_4var,
        "valid_windows_L60_H7_14_30_sst_anom_only": windows_2var,
        "raw_checks": raw_stats,
        "variables": variable_stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit historical NOAA CRW Virtual Station files.")
    parser.add_argument(
        "--noaa-dir",
        type=Path,
        default=REPO_ROOT / "artifacts" / "noaa",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "artifacts" / "v03" / "lstm" / "noaa_historical_audit.json",
    )
    parser.add_argument(
        "--fetch-live",
        action="store_true",
        help="Fetch fresh NOAA station text files instead of reading cached local artifacts.",
    )
    args = parser.parse_args()

    stations_report: dict[str, Any] = {}
    for station_id in ALLOWLISTED_STATIONS:
        stations_report[station_id] = audit_station(
            station_id,
            noaa_dir=args.noaa_dir,
            fetch_live=args.fetch_live,
        )

    report = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "parser_module": "app.services.climate.parse_noaa_station_text",
        "stations": stations_report,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved NOAA historical audit to {args.output}")
    for sid, s in stations_report.items():
        print(
            f"- {sid}: {s['start_date']}..{s['end_date']} | "
            f"rows={s['observed_row_count']}/{s['expected_calendar_days']} "
            f"(missing_cal={s['missing_calendar_day_count']}, gaps={s['calendar_gap_runs_count']}) | "
            f"sst_missing={s['variables']['sst_c']['missing_days_on_daily_grid']} | "
            f"sst_min_missing={s['variables']['sst_min_c']['missing_days_on_daily_grid']} | "
            f"sst_max_missing={s['variables']['sst_max_c']['missing_days_on_daily_grid']} | "
            f"windows_4var={s['valid_windows_L60_H7_14_30_with_min_max']} | "
            f"windows_2var={s['valid_windows_L60_H7_14_30_sst_anom_only']}"
        )


if __name__ == "__main__":
    main()
