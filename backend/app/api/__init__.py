"""API v1 router package."""
from fastapi import APIRouter

from app.api.artifacts import router as artifacts_router
from app.api.health import router as health_router
from app.api.outlook import router as outlook_router
from app.api.regions import router as regions_router
from app.api.surveys import router as surveys_router
from app.api.uploads import router as uploads_router

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(health_router)
api_router.include_router(regions_router)
api_router.include_router(outlook_router)
api_router.include_router(uploads_router)
api_router.include_router(surveys_router)
api_router.include_router(artifacts_router)
