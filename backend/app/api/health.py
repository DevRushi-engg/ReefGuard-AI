"""Health readiness endpoint."""
from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import (
    get_app_settings,
    get_copernicus_service,
    get_coral_detector_service,
    get_sam2_service,
    get_segmentation_service,
    get_taxonomy_service,
    get_vision_classifier,
)
from app.config import Settings
from app.db import check_db_health, get_db
from app.models import ClimateSnapshot
from app.schemas.health import (
    DbHealth,
    HealthResponse,
    ModelHealth,
    NoaaCacheHealth,
    SegmentationHealth,
)
from app.services.capabilities import build_capabilities_map
from app.services.copernicus import CopernicusService
from app.services.segmentation import SegmentationService
from app.services.vision import VisionClassifier

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def get_health(
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
    vision: VisionClassifier = Depends(get_vision_classifier),
    segmentation: SegmentationService = Depends(get_segmentation_service),
    sam2=Depends(get_sam2_service),
    taxonomy=Depends(get_taxonomy_service),
    coral_detector=Depends(get_coral_detector_service),
    copernicus: CopernicusService = Depends(get_copernicus_service),
) -> HealthResponse:
    db_status, db_latency_ms = check_db_health(db)

    regions_cached = 0
    oldest_fetched_at = None
    newest_fetched_at = None
    if db_status == "ok":
        try:
            row = db.execute(
                select(
                    func.count(func.distinct(ClimateSnapshot.region_id)),
                    func.min(ClimateSnapshot.fetched_at),
                    func.max(ClimateSnapshot.fetched_at),
                )
            ).one()
            regions_cached = int(row[0] or 0)
            oldest_fetched_at = row[1]
            newest_fetched_at = row[2]
        except Exception:
            pass

    overall_status = (
        "ok" if (db_status == "ok" and vision.status == "ready") else "degraded"
    )
    return HealthResponse(
        status=overall_status,  # type: ignore[arg-type]
        db=DbHealth(status=db_status, latency_ms=db_latency_ms),  # type: ignore[arg-type]
        model=ModelHealth(
            status=vision.status,  # type: ignore[arg-type]
            model_id=vision.model_id,
            revision=vision.revision,
            device=vision.device,
            runtime_version=vision.runtime_version,
            error_code=vision.error_code,
        ),
        segmentation=SegmentationHealth(
            status=segmentation.status,  # type: ignore[arg-type]
            model_id=segmentation.model_id,
            revision=segmentation.revision,
            device=segmentation.device,
            max_dim=segmentation.max_dim,
            allowlist_version=segmentation.allowlist_version,
            runtime_version=segmentation.runtime_version,
            error_code=segmentation.error_code,
        ),
        noaa_cache=NoaaCacheHealth(
            regions_cached=regions_cached,
            oldest_fetched_at=oldest_fetched_at,
            newest_fetched_at=newest_fetched_at,
        ),
        version=settings.reefguard_version,
        capabilities=build_capabilities_map(
            settings,
            vision=vision,
            segmentation=segmentation,
            sam2=sam2,
            taxonomy=taxonomy,
            coral_detector=coral_detector,
            copernicus=copernicus,
            db=db if db_status == "ok" else None,
        ),
    )
