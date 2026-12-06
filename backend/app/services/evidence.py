"""Rule-based transparent evidence synthesis (evidence-v2).

Keeps visual patch classification and regional NOAA satellite indicators strictly
separate; enforces independent geographical and temporal matching checks and never
computes a fused reef health score or bleaching probability.
"""
from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from typing import Literal

from app.schemas.climate import ClimateResult
from app.schemas.surveys import HealthResult, ImageOrigin, RecommendationItem

RULE_VERSION = "evidence-v2"
TEMPORAL_MATCH_WINDOW_DAYS = 7
GEO_MATCH_MAX_KM = 150.0

TemporalContext = Literal[
    "matched_observation",
    "historical_context",
    "unverified_temporal_match",
    "unpaired",
]
GeographicalMatch = Literal["matched", "mismatched", "unverified"]


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


@dataclass(frozen=True)
class EvidenceBundle:
    pairing_status: Literal["paired", "unpaired", "climate_unavailable"]
    temporal_context: TemporalContext
    geographical_match: GeographicalMatch
    recommendations: list[RecommendationItem]
    warnings: list[str]
    rule_version: str = RULE_VERSION


def evaluate_evidence(
    *,
    health: HealthResult,
    climate: ClimateResult | None,
    environment_region_id: str | None,
    image_origin: ImageOrigin,
    pairing_confirmed: bool,
    environment_as_of: dt.date | None = None,
) -> EvidenceBundle:
    recommendations: list[RecommendationItem] = []
    warnings: list[str] = []

    has_valid_climate = (
        climate is not None
        and climate.status != "unavailable"
        and climate.latest is not None
    )

    # 1. Independent geographical match check
    geographical_match: GeographicalMatch = "unverified"
    geo_distance_km: float | None = None
    if (
        climate is not None
        and climate.marker is not None
        and image_origin.provenance == "known"
        and image_origin.lat is not None
        and image_origin.lon is not None
    ):
        geo_distance_km = _haversine_km(
            image_origin.lat,
            image_origin.lon,
            climate.marker.lat,
            climate.marker.lon,
        )
        if geo_distance_km <= GEO_MATCH_MAX_KM:
            geographical_match = "matched"
        else:
            geographical_match = "mismatched"
            warnings.append(
                f"Geographical mismatch: image coordinates ({image_origin.lat:.3f}, {image_origin.lon:.3f}) "
                f"are {geo_distance_km:.0f} km from NOAA virtual station {climate.station_name} "
                f"(limit {GEO_MATCH_MAX_KM:.0f} km)."
            )

    # 2. Independent temporal match check
    temporal_context: TemporalContext = "unpaired"
    obs_date: dt.date | None = None
    if has_valid_climate and climate is not None and climate.observation_date:
        try:
            obs_date = dt.date.fromisoformat(climate.observation_date)
        except ValueError:
            obs_date = None

    if environment_region_id is not None and has_valid_climate and obs_date is not None:
        if environment_as_of is not None:
            if image_origin.captured_on is not None:
                delta = abs((image_origin.captured_on - obs_date).days)
                if delta <= TEMPORAL_MATCH_WINDOW_DAYS:
                    temporal_context = "matched_observation"
                else:
                    temporal_context = "historical_context"
                    warnings.append(
                        f"Historical observation selected ({obs_date.isoformat()}); image capture date "
                        f"({image_origin.captured_on.isoformat()}) differs by {delta} days — not contemporaneous evidence."
                    )
            else:
                temporal_context = "historical_context"
                warnings.append(
                    f"Intentionally selected historical NOAA observation ({obs_date.isoformat()}) with unverified image capture date."
                )
        elif image_origin.captured_on is not None:
            delta = abs((image_origin.captured_on - obs_date).days)
            if delta <= TEMPORAL_MATCH_WINDOW_DAYS:
                temporal_context = "matched_observation"
            else:
                temporal_context = "unverified_temporal_match"
                warnings.append(
                    f"Temporal mismatch: image capture date ({image_origin.captured_on.isoformat()}) and "
                    f"NOAA observation date ({obs_date.isoformat()}) differ by {delta} days "
                    f"(window <= {TEMPORAL_MATCH_WINDOW_DAYS} days); cannot imply contemporaneous conditions."
                )
        else:
            temporal_context = (
                "unverified_temporal_match"
                if image_origin.provenance == "known"
                else "unpaired"
            )
            if image_origin.provenance == "known":
                warnings.append(
                    "Image capture date is missing; temporal match with NOAA observation date is unverified."
                )

    # 3. Strict pairing_status combining provenance, geo, and temporal checks
    if environment_region_id is None:
        pairing_status: Literal["paired", "unpaired", "climate_unavailable"] = "unpaired"
    elif not has_valid_climate:
        pairing_status = "climate_unavailable"
    elif (
        pairing_confirmed
        and image_origin.provenance == "known"
        and geographical_match != "mismatched"
        and temporal_context == "matched_observation"
    ):
        pairing_status = "paired"
    else:
        pairing_status = "unpaired"

    if pairing_confirmed and image_origin.provenance == "unknown":
        warnings.append(
            "Pairing confirmation cannot establish local correlation when image provenance is unknown; marked unpaired."
        )
    if image_origin.provenance == "unknown":
        warnings.append("Image geographic/temporal origin is unknown.")
    if climate is not None and climate.status == "cached_stale":
        warnings.append(
            "Cache freshness warning: local NOAA snapshot cache is older than 6 hours (cached_stale)."
        )
    if climate is not None and climate.delayed and environment_as_of is None:
        warnings.append(
            "Upstream observation delay: latest NOAA observation date is more than 3 days behind today (UTC)."
        )

    # 1. Visual classifier evidence rule
    top_score = max(health.scores.values()) if health.scores else None
    score_evidence = (
        f"model={health.model_id}@{health.revision[:8]}",
        f"rawLabel={health.raw_label}",
        f"topScore={top_score:.3f}" if top_score is not None else "topScore=n/a",
        f"threshold={health.threshold:.2f}",
    )

    if health.raw_label == "CORAL_BL":
        recommendations.append(
            RecommendationItem(
                rule_id="visual_bleaching_detected",
                text=(
                    "Classifier flagged the confirmed hard-coral ROI as Bleached hard coral; "
                    "schedule expert visual review and repeat photo survey to verify extent."
                ),
                evidence=list(score_evidence),
            )
        )
    elif health.review_required:
        recommendations.append(
            RecommendationItem(
                rule_id="visual_review_required",
                text=(
                    "Classifier score is below the review threshold; treat output as uncertain "
                    "and perform manual expert review or capture a clearer hard-coral patch."
                ),
                evidence=list(score_evidence),
            )
        )
    else:
        recommendations.append(
            RecommendationItem(
                rule_id="visual_healthy_patch",
                text=(
                    "Classifier scored the selected hard-coral ROI as Healthy hard coral; "
                    "scores apply only to the confirmed crop and are not calibrated ecological certainty."
                ),
                evidence=list(score_evidence),
            )
        )

    # 2. Environmental NOAA indicator evidence rule
    if has_valid_climate and climate is not None and climate.latest is not None:
        latest = climate.latest
        alert_code = latest.alert_code
        alert_label = climate.latest_alert_label or "Unmapped alert code"
        env_evidence = [
            f"station={climate.station_id}",
            f"observationDate={climate.observation_date}",
            f"status={climate.status}",
            f"alertCode={alert_code}" if alert_code is not None else "alertCode=null",
            f"dhw={latest.dhw_c_weeks} C-weeks" if latest.dhw_c_weeks is not None else "dhw=null",
            f"hotspot={latest.hotspot_c} C" if latest.hotspot_c is not None else "hotspot=null",
        ]
        if alert_code is not None and alert_code > 0:
            recommendations.append(
                RecommendationItem(
                    rule_id="regional_thermal_stress_alert",
                    text=(
                        f"NOAA virtual station {climate.station_name} reported {alert_label} "
                        f"(code {alert_code}) on {climate.observation_date}; inspect regional thermal stress "
                        "conditions and plan follow-up monitoring."
                    ),
                    evidence=env_evidence,
                )
            )
        elif alert_code == 0:
            recommendations.append(
                RecommendationItem(
                    rule_id="regional_no_stress_observed",
                    text=(
                        f"NOAA virtual station {climate.station_name} reported No Stress (code 0) "
                        f"on {climate.observation_date}; this 5 km regional satellite indicator does not "
                        "rule out localized microhabitat stress."
                    ),
                    evidence=env_evidence,
                )
            )
        else:
            recommendations.append(
                RecommendationItem(
                    rule_id="regional_alert_missing",
                    text=(
                        f"NOAA virtual station {climate.station_name} had no valid alert code "
                        f"on {climate.observation_date}; review temperature and DHW rows directly."
                    ),
                    evidence=env_evidence,
                )
            )

    # 3. Provenance / pairing boundary rule
    if pairing_status == "paired" and climate is not None and climate.latest is not None:
        concordance_note = (
            "Concordant visual bleaching flag and elevated regional heat stress observed."
            if (
                health.raw_label == "CORAL_BL"
                and climate.latest.alert_code is not None
                and climate.latest.alert_code > 0
            )
            else "Visual patch classification and regional NOAA context are paired for observational review."
        )
        recommendations.append(
            RecommendationItem(
                rule_id="paired_observational_context",
                text=(
                    f"{concordance_note} Observational context only—does not establish direct causation "
                    "and no fused reef health score is computed."
                ),
                evidence=[
                    f"imageOriginProvenance={image_origin.provenance}",
                    f"pairingConfirmed={pairing_confirmed}",
                    f"regionId={environment_region_id}",
                ],
            )
        )
    elif pairing_status == "climate_unavailable":
        recommendations.append(
            RecommendationItem(
                rule_id="climate_context_unavailable",
                text=(
                    "Selected regional NOAA environmental snapshot was unavailable; survey saved as partial "
                    "with visual evidence only. Refresh the region cache to view current regional series."
                ),
                evidence=[
                    f"regionId={environment_region_id}",
                    f"climateStatus={climate.status if climate else 'unavailable'}",
                ],
            )
        )
    else:
        recommendations.append(
            RecommendationItem(
                rule_id="unpaired_context_boundary",
                text=(
                    "Image origin and regional NOAA context are unpaired; regional satellite observations "
                    "cannot establish local colony correlation and no fused health score is calculated."
                ),
                evidence=[
                    f"imageOriginProvenance={image_origin.provenance}",
                    f"pairingConfirmed={pairing_confirmed}",
                    f"regionId={environment_region_id or 'none'}",
                ],
            )
        )

    return EvidenceBundle(
        pairing_status=pairing_status,
        temporal_context=temporal_context,
        geographical_match=geographical_match,
        recommendations=recommendations,
        warnings=warnings,
    )
