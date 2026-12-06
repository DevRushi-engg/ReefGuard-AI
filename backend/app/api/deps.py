"""FastAPI dependency helpers."""
from __future__ import annotations

from fastapi import Request

from app.config import Settings
from app.services.bleaching_risk import BleachingRiskService
from app.services.copernicus import CopernicusService
from app.services.coral_detection import CoralDetectorService
from app.services.sam2_segmentation import Sam2Service
from app.services.segmentation import SegmentationService
from app.services.sst_forecast import SstForecastService
from app.services.taxonomy import TaxonomyService
from app.services.vision import VisionClassifier
from app.services.vit_xai import VitXaiService


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_vision_classifier(request: Request) -> VisionClassifier:
    return request.app.state.vision


def get_segmentation_service(request: Request) -> SegmentationService:
    return request.app.state.segmentation


def get_sam2_service(request: Request) -> Sam2Service:
    return request.app.state.sam2


def get_sst_forecast_service(request: Request) -> SstForecastService:
    return request.app.state.sst_forecast


def get_bleaching_risk_service(request: Request) -> BleachingRiskService:
    return request.app.state.bleaching_risk


def get_coral_detector_service(request: Request) -> CoralDetectorService:
    return request.app.state.coral_detector


def get_taxonomy_service(request: Request) -> TaxonomyService:
    return request.app.state.taxonomy


def get_vit_xai_service(request: Request) -> VitXaiService:
    return request.app.state.vit_xai


def get_copernicus_service(request: Request) -> CopernicusService:
    return request.app.state.copernicus
