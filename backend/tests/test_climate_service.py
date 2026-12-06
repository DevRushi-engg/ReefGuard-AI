"""Synthetic unit tests ONLY for NOAA parser, caching, first-valid dates, and as_of rules."""
from __future__ import annotations

import datetime as dt

from fastapi.testclient import TestClient
import pytest

from app.config import Settings
from app.db import get_session_factory
from app.models import ClimateSnapshot, Region
from app.services.climate import (
    ingest_noaa_raw_bytes,
    parse_noaa_station_text,
    resolve_alert_label,
)

# Tagged synthetic test-only fixture (not real NOAA measurements).
SYNTHETIC_NOAA_FIXTURE = """Name:
Synthetic Reef Station
Polygon Middle Longitude:
72.8750
Polygon Middle Latitude:
10.3250
First Valid DHW Date:
2026 03 01
First Valid BAA Date:
2026 04 01
YYYY MM DD SST_MIN SST_MAX SST@90th_HS SSTA@90th_HS 90th_HS>0 DHW_from_90th_HS>1 BAA_7day_max
2026 01 01 28.0 29.0 28.5 0.1 0.0 0.0 0
2026 01 02 28.1 29.1 28.6 0.2 0.0 0.0 0
2026 01 03 28.2 29.2 28.7 0.5 0.2 1.1 1
2026 01 04 28.3 29.5 29.1 1.0 -999 4.5 3
2026 01 06 28.4 29.6 29.2 1.1 0.6 9999 5
"""


def test_parser_first_valid_dates_and_sentinels() -> None:
    parsed = parse_noaa_station_text(
        SYNTHETIC_NOAA_FIXTURE, today_utc=dt.date(2026, 1, 10)
    )
    assert parsed.station_name == "Synthetic Reef Station"
    assert parsed.lat == pytest.approx(10.325)
    assert parsed.lon == pytest.approx(72.875)
    assert parsed.first_valid_dhw_date == dt.date(2026, 1, 3)
    assert parsed.first_valid_baa_date == dt.date(2026, 1, 4)
    assert len(parsed.rows) == 5

    # Pre-valid DHW (< 2026-01-03) and pre-valid BAA (< 2026-01-04) mapped to None
    r0 = parsed.rows[0]
    assert r0["date"] == dt.date(2026, 1, 1)
    assert r0["dhw_c_weeks"] is None
    assert r0["alert_code"] is None

    r2 = parsed.rows[2]
    assert r2["date"] == dt.date(2026, 1, 3)
    assert r2["dhw_c_weeks"] == pytest.approx(1.1)
    assert r2["alert_code"] is None

    # Sentinels (-999, 9999) mapped to None
    r3 = parsed.rows[3]
    assert r3["hotspot_c"] is None
    assert r3["alert_code"] == 3

    r4 = parsed.rows[4]
    assert r4["dhw_c_weeks"] is None
    assert r4["alert_code"] == 5


def test_alert_scale_0_to_7_labels() -> None:
    expected = {
        0: "No Stress",
        1: "Bleaching Watch",
        2: "Bleaching Warning",
        3: "Bleaching Alert Level 1",
        4: "Bleaching Alert Level 2",
        5: "Bleaching Alert Level 3",
        6: "Bleaching Alert Level 4",
        7: "Bleaching Alert Level 5",
    }
    for code, label in expected.items():
        assert resolve_alert_label(code) == label
    assert resolve_alert_label(None) is None
    assert resolve_alert_label(99) == "Unknown (code 99)"


def test_parser_rejects_schema_drift_and_duplicates() -> None:
    with pytest.raises(ValueError, match="schema"):
        parse_noaa_station_text(SYNTHETIC_NOAA_FIXTURE.replace("SST_MIN", "BAD_COL"))
    dup = SYNTHETIC_NOAA_FIXTURE + "2026 01 06 28.4 29.6 29.2 1.1 0.6 0.0 0\n"
    with pytest.raises(ValueError, match="Duplicate"):
        parse_noaa_station_text(dup, today_utc=dt.date(2026, 1, 10))


def test_climate_cache_as_of_stale_and_refresh_failure_retains_cache(
    client_no_model: TestClient,
    isolated_env: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Uncached GET is strictly read-only -> unavailable
    r0 = client_no_model.get("/api/v1/regions/lakshadweep/climate")
    assert r0.status_code == 200
    assert r0.json()["status"] == "unavailable"
    assert r0.json()["latest"] is None
    assert r0.json()["rows"] == []

    # 2. Future as_of rejected with 422
    future = (dt.datetime.now(dt.timezone.utc).date() + dt.timedelta(days=2)).isoformat()
    r_fut = client_no_model.get(f"/api/v1/regions/lakshadweep/climate?as_of={future}")
    assert r_fut.status_code == 422
    assert r_fut.json()["error"]["code"] == "FUTURE_DATE_NOT_ALLOWED"

    # 3. Ingest synthetic fixture directly into DB cache
    today = dt.datetime.now(dt.timezone.utc).date()
    d1 = today - dt.timedelta(days=5)
    d2 = today - dt.timedelta(days=2)
    d3 = today - dt.timedelta(days=1)
    dynamic_txt = (
        "Name:\nLakshadweep, India\n"
        "Polygon Middle Longitude:\n72.8750\n"
        "Polygon Middle Latitude:\n10.3250\n"
        "YYYY MM DD SST_MIN SST_MAX SST@90th_HS SSTA@90th_HS 90th_HS>0 DHW_from_90th_HS>1 BAA_7day_max\n"
        f"{d1.year} {d1.month:02d} {d1.day:02d} 28.0 29.0 28.5 0.1 0.0 0.0 0\n"
        f"{d2.year} {d2.month:02d} {d2.day:02d} 29.0 30.0 29.8 1.2 0.5 2.0 1\n"
        f"{d3.year} {d3.month:02d} {d3.day:02d} 30.0 31.0 30.5 1.8 1.2 5.0 3\n"
    ).encode("utf-8")

    with get_session_factory()() as db:
        region = db.get(Region, "lakshadweep")
        assert region is not None
        res = ingest_noaa_raw_bytes(
            db, region=region, raw_bytes=dynamic_txt, settings=isolated_env
        )
        assert res.status == "live"
        assert res.latest_alert_label == "Bleaching Alert Level 1"

    # Re-ingest identical bytes -> same snapshot updated, not duplicated
    with get_session_factory()() as db:
        region = db.get(Region, "lakshadweep")
        assert region is not None
        ingest_noaa_raw_bytes(
            db, region=region, raw_bytes=dynamic_txt, settings=isolated_env
        )
        snaps = db.query(ClimateSnapshot).filter_by(region_id="lakshadweep").all()
        assert len(snaps) == 1

    # 4. Historical as_of stops at d2 (no d3 leakage!)
    r_hist = client_no_model.get(
        f"/api/v1/regions/lakshadweep/climate?days=90&as_of={d2.isoformat()}"
    )
    assert r_hist.status_code == 200
    hist_body = r_hist.json()
    assert hist_body["status"] == "cached"
    assert hist_body["observationDate"] == d2.isoformat()
    assert hist_body["latest"]["alert_code"] == 1
    assert hist_body["latestAlertLabel"] == "Bleaching Watch"
    assert [r["date"] for r in hist_body["rows"]] == [d1.isoformat(), d2.isoformat()]

    # 5. as_of earlier than earliest row -> 200 empty with warning
    too_early = (d1 - dt.timedelta(days=10)).isoformat()
    r_early = client_no_model.get(
        f"/api/v1/regions/lakshadweep/climate?as_of={too_early}"
    )
    assert r_early.status_code == 200
    assert r_early.json()["latest"] is None
    assert r_early.json()["rows"] == []
    assert any("before requested as_of" in w for w in r_early.json()["warnings"])

    # 6. Simulate stale snapshot (>6h) + failed refresh -> retains cached_stale!
    with get_session_factory()() as db:
        snap = db.query(ClimateSnapshot).filter_by(region_id="lakshadweep").one()
        snap.fetched_at = dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=8)
        db.commit()

    def _fail_fetch(url: str) -> bytes:
        raise RuntimeError("Simulated offline network")

    monkeypatch.setattr("app.services.climate.fetch_noaa_raw_bytes", _fail_fetch)
    r_ref_fail = client_no_model.post("/api/v1/regions/lakshadweep/refresh")
    assert r_ref_fail.status_code == 200
    fail_body = r_ref_fail.json()
    assert fail_body["status"] == "cached_stale"
    assert fail_body["observationDate"] == d3.isoformat()
    assert any("previous verified cache" in w for w in fail_body["warnings"])
