"""Pydantic v2 boundary schemas for ReefGuard AI."""
from app.schemas.common import CamelModel, ErrorDetail, ErrorEnvelope
from app.schemas.climate import ClimateResult, ClimateRow, GeoMarker, RegionListResponse, RegionSummary
from app.schemas.health import (
    DbHealth,
    HealthResponse,
    ModelHealth,
    NoaaCacheHealth,
    SegmentationHealth,
)
from app.schemas.outlook import OutlookResponse
from app.schemas.segmentation import (
    PixelBox,
    RoiCandidate,
    SegmentationResponse,
    SemanticClassStat,
)
from app.schemas.surveys import (
    HealthResult,
    ImageOrigin,
    RecommendationItem,
    RoiBox,
    SurveyCreateRequest,
    SurveyImageMeta,
    SurveyListResponse,
    SurveyRecord,
)
from app.schemas.uploads import UploadResponse

__all__ = [
    "CamelModel",
    "ErrorDetail",
    "ErrorEnvelope",
    "GeoMarker",
    "RegionSummary",
    "RegionListResponse",
    "ClimateRow",
    "ClimateResult",
    "DbHealth",
    "ModelHealth",
    "SegmentationHealth",
    "NoaaCacheHealth",
    "HealthResponse",
    "OutlookResponse",
    "PixelBox",
    "RoiCandidate",
    "SemanticClassStat",
    "SegmentationResponse",
    "UploadResponse",
    "RoiBox",
    "ImageOrigin",
    "SurveyCreateRequest",
    "HealthResult",
    "SurveyImageMeta",
    "RecommendationItem",
    "SurveyRecord",
    "SurveyListResponse",
]
