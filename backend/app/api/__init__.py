"""API v1 router package."""
from fastapi import APIRouter

from app.api.admin import router as admin_router
from app.api.artifacts import router as artifacts_router
from app.api.auth import router as auth_router
from app.api.bleaching_risk import router as bleaching_risk_router
from app.api.bleaching_risk_noaa import router as bleaching_risk_noaa_router
from app.api.capabilities import router as capabilities_router
from app.api.copernicus import router as copernicus_router
from app.api.detection import router as detection_router
from app.api.forecast import router as forecast_router
from app.api.health import router as health_router
from app.api.outlook import router as outlook_router
from app.api.preprocessing import router as preprocessing_router
from app.api.regions import router as regions_router
from app.api.sam2 import router as sam2_router
from app.api.surveys import router as surveys_router
from app.api.taxonomy import router as taxonomy_router
from app.api.uploads import router as uploads_router

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(health_router)
api_router.include_router(auth_router)
api_router.include_router(admin_router)
api_router.include_router(capabilities_router)
api_router.include_router(regions_router)
api_router.include_router(copernicus_router)
api_router.include_router(forecast_router)
api_router.include_router(outlook_router)
api_router.include_router(bleaching_risk_router)
api_router.include_router(bleaching_risk_noaa_router)
api_router.include_router(uploads_router)
api_router.include_router(preprocessing_router)
api_router.include_router(sam2_router)
api_router.include_router(detection_router)
api_router.include_router(taxonomy_router)
api_router.include_router(surveys_router)
api_router.include_router(artifacts_router)
