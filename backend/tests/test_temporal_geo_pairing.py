"""Regression tests for A2/A3 geographical & temporal pairing and uncertainty rules."""
from __future__ import annotations

import datetime as dt
import uuid

from app.schemas.climate import ClimateResult, ClimateRow, GeoMarker
from app.schemas.surveys import HealthResult, ImageOrigin, RoiBox
from app.services.evidence import RULE_VERSION, evaluate_evidence


def _sample_health(*, raw_label: str = "CORAL", review_required: bool = False) -> HealthResult:
    return HealthResult(
        status="complete",
        raw_label=raw_label,  # type: ignore[arg-type]
        display_label="Healthy hard coral" if raw_label == "CORAL" else "Bleached hard coral",
        scores={"CORAL": 0.91, "CORAL_BL": 0.09} if raw_label == "CORAL" else {"CORAL": 0.41, "CORAL_BL": 0.59},
        review_required=review_required,
        threshold=0.70,
        model_id="NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1",
        revision="678da240bd46d5a00d5d0f26cd5e4e129685ca71",
        device="cpu",
        roi=RoiBox(x=0.1, y=0.1, w=0.5, h=0.5),
        roi_method="manual",
        preprocessing_version="vit-rgb-224-v1",
        runtime_version="torch-2.15.0+cpu",
        elapsed_ms=115.0,
        warnings=[],
    )


def _sample_climate(
    *,
    obs_date: str = "2026-12-03",
    status: str = "cached",
    delayed: bool = False,
) -> ClimateResult:
    return ClimateResult(
        station_id="lakshadweep",
        station_name="Lakshadweep, India",
        marker=GeoMarker(lat=10.325, lon=72.875),
        status=status,  # type: ignore[arg-type]
        source_url="https://coralreefwatch.noaa.gov/product/vs/data/lakshadweep.txt",
        fetched_at="2026-12-05T10:00:00+00:00",
        observation_date=obs_date,
        delayed=delayed,
        latest=ClimateRow(
            date=obs_date,
            sst_c=30.1,
            anomaly_c=1.5,
            hotspot_c=0.4,
            dhw_c_weeks=0.0,
            alert_code=1,
        ),
        latest_alert_label="Bleaching Watch",
        parser_version="noaa-crw-v1",
        rows=[],
        warnings=[],
    )


def test_mismatched_dates_cannot_pair() -> None:
    """A photo from 2026-12-05 must NOT pair with 2025-01-14 environmental observations."""
    bundle = evaluate_evidence(
        health=_sample_health(),
        climate=_sample_climate(obs_date="2025-01-14"),
        environment_region_id="lakshadweep",
        image_origin=ImageOrigin(
            label="Lakshadweep survey",
            lat=10.325,
            lon=72.875,
            captured_on=dt.date(2026, 12, 5),
            provenance="known",
        ),
        pairing_confirmed=True,
        environment_as_of=None,
    )
    assert bundle.rule_version == RULE_VERSION
    assert bundle.geographical_match == "matched"
    assert bundle.temporal_context == "unverified_temporal_match"
    assert bundle.pairing_status == "unpaired"
    assert any("Temporal mismatch" in w for w in bundle.warnings)


def test_historical_context_is_explicitly_labeled() -> None:
    bundle = evaluate_evidence(
        health=_sample_health(),
        climate=_sample_climate(obs_date="2025-01-14"),
        environment_region_id="lakshadweep",
        image_origin=ImageOrigin(
            label="Lakshadweep survey",
            lat=10.325,
            lon=72.875,
            captured_on=dt.date(2026, 12, 5),
            provenance="known",
        ),
        pairing_confirmed=True,
        environment_as_of=dt.date(2025, 1, 14),
    )
    assert bundle.temporal_context == "historical_context"
    assert bundle.pairing_status == "unpaired"
    assert any("Historical observation selected" in w for w in bundle.warnings)


def test_geographical_mismatch_blocks_pairing() -> None:
    """Coordinates far from the selected NOAA station must block pairing."""
    bundle = evaluate_evidence(
        health=_sample_health(),
        climate=_sample_climate(obs_date="2026-12-03"),
        environment_region_id="lakshadweep",
        image_origin=ImageOrigin(
            label="Gulf of Mannar site",
            lat=8.85,
            lon=78.975,
            captured_on=dt.date(2026, 12, 3),
            provenance="known",
        ),
        pairing_confirmed=True,
    )
    assert bundle.geographical_match == "mismatched"
    assert bundle.temporal_context == "matched_observation"
    assert bundle.pairing_status == "unpaired"
    assert any("Geographical mismatch" in w for w in bundle.warnings)


def test_matched_geo_and_temporal_observation_pairs_cleanly() -> None:
    bundle = evaluate_evidence(
        health=_sample_health(),
        climate=_sample_climate(obs_date="2026-12-03"),
        environment_region_id="lakshadweep",
        image_origin=ImageOrigin(
            label="Lakshadweep Reef A",
            lat=10.35,
            lon=72.90,
            captured_on=dt.date(2026, 12, 5),
            provenance="known",
        ),
        pairing_confirmed=True,
    )
    assert bundle.geographical_match == "matched"
    assert bundle.temporal_context == "matched_observation"
    assert bundle.pairing_status == "paired"


def test_cache_freshness_and_upstream_delay_are_distinguished() -> None:
    bundle = evaluate_evidence(
        health=_sample_health(raw_label="CORAL_BL", review_required=True),
        climate=_sample_climate(obs_date="2026-12-03", status="cached_stale", delayed=True),
        environment_region_id="lakshadweep",
        image_origin=ImageOrigin(provenance="unknown"),
        pairing_confirmed=False,
    )
    assert any("Cache freshness warning" in w for w in bundle.warnings)
    assert any("Upstream observation delay" in w for w in bundle.warnings)
