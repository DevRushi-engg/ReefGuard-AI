"""FastAPI dependency helpers."""
from __future__ import annotations

from fastapi import Request

from app.config import Settings
from app.services.sam2_segmentation import Sam2Service
from app.services.segmentation import SegmentationService
from app.services.vision import VisionClassifier


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_vision_classifier(request: Request) -> VisionClassifier:
    return request.app.state.vision


def get_segmentation_service(request: Request) -> SegmentationService:
    return request.app.state.segmentation


def get_sam2_service(request: Request) -> Sam2Service:
    return request.app.state.sam2
