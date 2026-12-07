"""FastAPI application factory, lifespan management, and unified error handling."""
from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import datetime as dt
import logging
import time
import uuid

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from sqlalchemy import select, update
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api import api_router
from app.config import Settings, get_settings
from app.db import get_session_factory
from app.exceptions import AppError
from app.models import Region, Survey
from app.schemas.common import ErrorDetail, ErrorEnvelope
from app.services.auth import AuthRateLimiter, ensure_initial_admin
from app.services.bleaching_risk import BleachingRiskService
from app.services.bleaching_risk_operational import OperationalBleachingRiskService
from app.services.climate import ALLOWLISTED_STATIONS
from app.services.copernicus import CopernicusService
from app.services.coral_detection import CoralDetectorService
from app.services.sam2_segmentation import Sam2Service
from app.services.segmentation import SegmentationService
from app.services.sst_forecast import SstForecastService
from app.services.storage import ensure_data_dirs
from app.services.taxonomy import TaxonomyService
from app.services.vision import VisionClassifier
from app.services.vit_xai import VitXaiService

logger = logging.getLogger("reefguard.api")


def _seed_regions_if_missing() -> None:
    session_factory = get_session_factory()
    with session_factory() as db:
        existing_ids = set(db.scalars(select(Region.id)).all())
        now = dt.datetime.now(dt.timezone.utc)
        added = False
        for region_id, meta in ALLOWLISTED_STATIONS.items():
            if region_id not in existing_ids:
                db.add(
                    Region(
                        id=region_id,
                        name=meta["name"],
                        lat=None,
                        lon=None,
                        source_url=meta["url"],
                        updated_at=now,
                    )
                )
                added = True
        if added:
            db.commit()


def _recover_interrupted_running_surveys() -> None:
    session_factory = get_session_factory()
    with session_factory() as db:
        db.execute(
            update(Survey)
            .where(Survey.status == "running")
            .values(status="failed")
        )
        db.commit()


def _ensure_initial_admin(settings: Settings) -> None:
    if not settings.initial_admin_email or settings.initial_admin_password is None:
        return
    pwd = settings.initial_admin_password.get_secret_value()
    if not pwd:
        return
    session_factory = get_session_factory()
    with session_factory() as db:
        ensure_initial_admin(
            db,
            email=settings.initial_admin_email,
            password=pwd,
        )


def create_app(
    settings_override: Settings | None = None,
    *,
    load_model_on_startup: bool = True,
) -> FastAPI:
    settings = settings_override or get_settings()
    settings.export_hf_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        ensure_data_dirs(settings.data_dir)
        vision: VisionClassifier = app.state.vision
        segmentation: SegmentationService = app.state.segmentation
        sam2: Sam2Service = app.state.sam2
        coral_detector: CoralDetectorService = app.state.coral_detector
        taxonomy: TaxonomyService = app.state.taxonomy
        try:
            _seed_regions_if_missing()
            _recover_interrupted_running_surveys()
            _ensure_initial_admin(settings)
        except Exception as exc:
            logger.warning("Startup DB bootstrap skipped/unavailable: %s", type(exc).__name__)

        if load_model_on_startup:
            vision.load()
            if vision.is_ready:
                try:
                    with get_session_factory()() as db:
                        vision.ensure_model_version_row(db)
                except Exception as exc:
                    logger.warning(
                        "Failed to record model_versions row on startup: %s",
                        type(exc).__name__,
                    )
            segmentation.load()
            sam2.load()
            coral_detector.load()
            taxonomy.load()
        try:
            yield
        finally:
            vision.shutdown()

    app = FastAPI(
        title="ReefGuard AI API",
        version=settings.reefguard_version,
        description=(
            "Local Semester I marine decision-support API combining binary hard-coral "
            "patch classification (M1 ViT, AGPL-3.0) with NOAA Coral Reef Watch virtual "
            "station regional thermal indicators."
        ),
        lifespan=lifespan,
        responses={
            400: {"model": ErrorEnvelope},
            401: {"model": ErrorEnvelope},
            403: {"model": ErrorEnvelope},
            404: {"model": ErrorEnvelope},
            409: {"model": ErrorEnvelope},
            413: {"model": ErrorEnvelope},
            415: {"model": ErrorEnvelope},
            422: {"model": ErrorEnvelope},
            429: {"model": ErrorEnvelope},
            503: {"model": ErrorEnvelope},
        },
    )

    app.state.settings = settings
    app.state.vision = VisionClassifier(settings)
    app.state.segmentation = SegmentationService(settings, app.state.vision)
    app.state.sam2 = Sam2Service(settings, app.state.vision)
    app.state.sst_forecast = SstForecastService(
        settings.lstm_model_dir, settings.lstm_artifact_dir
    )
    app.state.bleaching_risk = BleachingRiskService(settings)
    app.state.bleaching_risk_noaa = OperationalBleachingRiskService(settings)
    app.state.coral_detector = CoralDetectorService(settings, app.state.vision)
    app.state.taxonomy = TaxonomyService(settings, app.state.vision)
    app.state.vit_xai = VitXaiService(settings, app.state.vision)
    app.state.copernicus = CopernicusService(settings)
    app.state.auth_rate_limiter = AuthRateLimiter()

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "OPTIONS"],
        allow_headers=[
            "Content-Type",
            "Idempotency-Key",
            "X-Request-ID",
            "Authorization",
        ],
        expose_headers=["X-Request-ID"],
    )

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        req_id = (request.headers.get("X-Request-ID") or "").strip() or str(uuid.uuid4())
        request.state.request_id = req_id
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        response.headers["X-Request-ID"] = req_id
        logger.info(
            "request_id=%s method=%s path=%s status=%s elapsed_ms=%.2f",
            req_id,
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )
        return response

    def _error_response(
        request: Request,
        *,
        status_code: int,
        code: str,
        message: str,
        field: str | None = None,
    ) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None) or str(uuid.uuid4())
        body = ErrorEnvelope(
            error=ErrorDetail(
                code=code,
                message=message,
                field=field,
                request_id=req_id,
            )
        )
        return JSONResponse(
            status_code=status_code,
            content=body.model_dump(mode="json", by_alias=True),
            headers={"X-Request-ID": req_id},
        )

    @app.exception_handler(AppError)
    async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
        return _error_response(
            request,
            status_code=exc.status_code,
            code=exc.code,
            message=exc.message,
            field=exc.field,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        errors = exc.errors()
        field_name: str | None = None
        msg = "Request validation failed."
        if errors:
            first = errors[0]
            loc = [str(part) for part in first.get("loc", ()) if part not in ("body", "query", "path")]
            if loc:
                field_name = ".".join(loc)
            msg = str(first.get("msg") or msg)
        return _error_response(
            request,
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            code="VALIDATION_ERROR",
            message=msg,
            field=field_name,
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        code = f"HTTP_{exc.status_code}"
        if exc.status_code == 404:
            code = "NOT_FOUND"
        elif exc.status_code == 405:
            code = "METHOD_NOT_ALLOWED"
        return _error_response(
            request,
            status_code=exc.status_code,
            code=code,
            message=str(exc.detail) if exc.detail else "HTTP error occurred.",
            field=None,
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None) or str(uuid.uuid4())
        logger.exception("Unhandled error request_id=%s: %s", req_id, type(exc).__name__)
        return _error_response(
            request,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            code="INTERNAL_SERVER_ERROR",
            message="An unexpected internal error occurred.",
            field=None,
        )

    app.include_router(api_router)

    if settings.serve_frontend:
        dist_dir = settings.frontend_dist_dir.resolve()
        index_html = dist_dir / "index.html"
        if index_html.is_file():

            @app.get("/{full_path:path}", include_in_schema=False)
            async def serve_spa(full_path: str) -> FileResponse:
                clean = full_path.lstrip("/")
                if clean == "api" or clean.startswith("api/"):
                    raise StarletteHTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail="Not Found",
                    )
                if clean:
                    candidate = (dist_dir / clean).resolve()
                    if candidate.is_relative_to(dist_dir) and candidate.is_file():
                        return FileResponse(candidate)
                return FileResponse(index_html)

    return app


app = create_app()
