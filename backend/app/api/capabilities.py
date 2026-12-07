"""Capabilities endpoint exposing v0.2.1 & v0.3 module readiness."""
from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import (
    get_app_settings,
    get_copernicus_service,
    get_coral_detector_service,
    get_current_user,
    get_sam2_service,
    get_segmentation_service,
    get_taxonomy_service,
    get_vision_classifier,
)
from app.config import Settings
from app.db import get_db
from app.schemas.capabilities import CapabilitiesResponse
from app.services.capabilities import build_capabilities_map
from app.services.copernicus import CopernicusService
from app.services.segmentation import SegmentationService
from app.services.vision import VisionClassifier

router = APIRouter(
    tags=["capabilities"],
    dependencies=[Depends(get_current_user)],
)


@router.get("/capabilities", response_model=CapabilitiesResponse)
def get_capabilities(
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
    vision: VisionClassifier = Depends(get_vision_classifier),
    segmentation: SegmentationService = Depends(get_segmentation_service),
    sam2=Depends(get_sam2_service),
    taxonomy=Depends(get_taxonomy_service),
    coral_detector=Depends(get_coral_detector_service),
    copernicus: CopernicusService = Depends(get_copernicus_service),
) -> CapabilitiesResponse:
    return CapabilitiesResponse(
        version=settings.reefguard_version,
        capabilities=build_capabilities_map(
            settings,
            vision=vision,
            segmentation=segmentation,
            sam2=sam2,
            taxonomy=taxonomy,
            coral_detector=coral_detector,
            copernicus=copernicus,
            db=db,
        ),
    )
