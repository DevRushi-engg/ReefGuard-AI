"""Survey creation, idempotency, persistence, listing, and detail endpoints."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from typing import Any
import uuid

from fastapi import APIRouter, Depends, Header, Query, Response, status
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import desc, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, joinedload

from app.api.deps import (
    ensure_owner_or_admin,
    get_app_settings,
    get_current_user,
    get_taxonomy_service,
    get_vision_classifier,
    get_vit_xai_service,
)
from app.config import Settings
from app.db import get_db
from app.exceptions import AppError
from app.models import AnalysisResult, Artifact, ClimateSnapshot, Region, Survey, Upload, User
from app.schemas.climate import ClimateResult, GeoMarker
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
from app.services.climate import (
    build_climate_result_from_snapshot,
    get_latest_snapshot,
    get_region_or_404,
)
from app.services.coral_detection import load_saved_detection_metadata
from app.services.evidence import RULE_VERSION, evaluate_evidence
from app.services.image_validation import (
    create_crop_artifact_from_upload,
    roi_to_pixel_box,
)
from app.services.pdf_report import generate_survey_pdf
from app.services.preprocessing import load_saved_preprocessing_metadata
from app.services.sam2_segmentation import load_saved_sam2_metadata
from app.services.segmentation import load_saved_segmentation_metadata
from app.services.storage import resolve_artifact_path
from app.services.taxonomy import TaxonomyService
from app.services.vision import VisionClassifier
from app.services.vit_xai import VitXaiService

router = APIRouter(prefix="/surveys", tags=["surveys"])


def _canonical_request_hash(payload: SurveyCreateRequest) -> str:
    dumped = payload.model_dump(mode="json", by_alias=True)
    # Keep v0.2.1 hash parity when all v0.3 optional fields are at their defaults.
    for opt_false_key in ("enableXai", "enableTaxonomy"):
        if dumped.get(opt_false_key) is False:
            dumped.pop(opt_false_key, None)
    for opt_none_key in (
        "preprocessingId",
        "sam2SegmentationId",
        "detectionId",
        "selectedDetectionBoxId",
    ):
        if dumped.get(opt_none_key) is None:
            dumped.pop(opt_none_key, None)
    canonical = json.dumps(
        dumped,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _reconstruct_climate_for_survey(
    db: Session,
    *,
    survey: Survey,
    analysis: AnalysisResult,
    settings: Settings,
    include_rows: bool,
) -> ClimateResult | None:
    if survey.region_id is None:
        return None

    evidence = analysis.climate_evidence or {}
    saved_status = evidence.get("status")
    saved_warnings = evidence.get("warnings")

    if analysis.climate_snapshot_id is None:
        # Climate was unavailable when the survey was created; never pull newer snapshots.
        if evidence and "stationId" in evidence:
            reconstructed = ClimateResult.model_validate(evidence)
            if not include_rows:
                reconstructed.rows = []
            return reconstructed
        region = db.get(Region, survey.region_id)
        if region is None:
            return None
        return build_climate_result_from_snapshot(
            db,
            region=region,
            snapshot=None,
            days=90 if include_rows else 1,
            as_of=analysis.climate_as_of,
            settings=settings,
        )

    pinned_snapshot = db.get(ClimateSnapshot, analysis.climate_snapshot_id)
    region = db.get(Region, survey.region_id)
    if pinned_snapshot is None or region is None:
        if evidence and "stationId" in evidence:
            reconstructed = ClimateResult.model_validate(evidence)
            if not include_rows:
                reconstructed.rows = []
            return reconstructed
        return None

    reconstructed = build_climate_result_from_snapshot(
        db,
        region=region,
        snapshot=pinned_snapshot,
        days=90 if include_rows else 1,
        as_of=analysis.climate_as_of,
        settings=settings,
        status_override=saved_status if isinstance(saved_status, str) else None,
    )
    if "fetchedAt" in evidence:
        reconstructed.fetched_at = (
            str(evidence["fetchedAt"]) if evidence["fetchedAt"] is not None else None
        )
    if "delayed" in evidence and isinstance(evidence["delayed"], bool):
        reconstructed.delayed = evidence["delayed"]
    if "marker" in evidence:
        raw_marker = evidence["marker"]
        reconstructed.marker = (
            GeoMarker.model_validate(raw_marker) if raw_marker is not None else None
        )
    if "stationName" in evidence and isinstance(evidence["stationName"], str):
        reconstructed.station_name = evidence["stationName"]
    if "sourceUrl" in evidence and isinstance(evidence["sourceUrl"], str):
        reconstructed.source_url = evidence["sourceUrl"]
    if isinstance(saved_warnings, list):
        reconstructed.warnings = [str(w) for w in saved_warnings]
    if not include_rows:
        reconstructed.rows = []
    return reconstructed


def _survey_to_record(
    db: Session,
    *,
    survey: Survey,
    settings: Settings,
    include_climate_rows: bool = True,
) -> SurveyRecord:
    analysis = survey.analysis_result
    upload = survey.upload
    if analysis is None or upload is None:
        raise AppError(
            status_code=500,
            code="SURVEY_RECORD_CORRUPT",
            message="Stored survey record is incomplete.",
        )

    health = HealthResult.model_validate(analysis.health) if analysis.health else None
    climate = _reconstruct_climate_for_survey(
        db,
        survey=survey,
        analysis=analysis,
        settings=settings,
        include_rows=include_climate_rows,
    )
    origin = ImageOrigin.model_validate(survey.image_origin)
    recommendations = [
        RecommendationItem.model_validate(r) for r in (analysis.recommendations or [])
    ]
    warnings_list = [str(w) for w in (analysis.warnings or [])]

    pairing_status = "unpaired"
    if analysis.climate_evidence and isinstance(
        analysis.climate_evidence.get("pairingStatus"), str
    ):
        pairing_status = analysis.climate_evidence["pairingStatus"]
    elif survey.region_id is not None and (
        climate is None or climate.status == "unavailable" or climate.latest is None
    ):
        pairing_status = "climate_unavailable"
    elif (
        survey.pairing_confirmed
        and origin.provenance == "known"
        and climate is not None
        and climate.status != "unavailable"
    ):
        pairing_status = "paired"

    temporal_context = "unpaired"
    geographical_match = "unverified"
    if analysis.climate_evidence:
        tc = analysis.climate_evidence.get("temporalContext")
        gm = analysis.climate_evidence.get("geographicalMatch")
        if isinstance(tc, str):
            temporal_context = tc
        if isinstance(gm, str):
            geographical_match = gm

    legacy_rule_warning: str | None = None
    if analysis.rule_version == "evidence-v1" and (
        pairing_status == "paired" or survey.region_id is not None
    ):
        legacy_rule_warning = (
            "Legacy evidence-v1 record: saved before independent geographical and temporal "
            "matching checks (evidence-v2). Verify capture date and station coordinates independently."
        )

    return SurveyRecord(
        id=survey.id,
        created_at=survey.created_at,
        status=survey.status,  # type: ignore[arg-type]
        image=SurveyImageMeta(
            upload_id=upload.id,
            width=upload.width,
            height=upload.height,
            original_sha256=upload.original_sha256,
            preview_url=f"/api/v1/artifacts/{upload.artifact_id}",
            crop_url=f"/api/v1/artifacts/{survey.crop_artifact_id}",
        ),
        image_origin=origin,
        environment_region_id=survey.region_id,
        environment_as_of=analysis.climate_as_of,
        pairing_confirmed=survey.pairing_confirmed,
        pairing_status=pairing_status,  # type: ignore[arg-type]
        temporal_context=temporal_context,  # type: ignore[arg-type]
        geographical_match=geographical_match,  # type: ignore[arg-type]
        legacy_rule_warning=legacy_rule_warning,
        notes=survey.notes,
        health=health,
        climate=climate,
        segmentation=analysis.segmentation,
        preprocessing=analysis.preprocessing,
        detection=analysis.detection,
        taxonomy=analysis.taxonomy,
        xai=analysis.xai,
        environmental_models=analysis.environmental_models,
        recommendations=recommendations,
        rule_version=analysis.rule_version,
        warnings=warnings_list,
    )


@router.post("", response_model=SurveyRecord, status_code=status.HTTP_201_CREATED)
async def create_survey(
    payload: SurveyCreateRequest,
    response: Response,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
    vision: VisionClassifier = Depends(get_vision_classifier),
    vit_xai: VitXaiService = Depends(get_vit_xai_service),
    taxonomy: TaxonomyService = Depends(get_taxonomy_service),
    current_user: User = Depends(get_current_user),
) -> SurveyRecord:
    if not idempotency_key or not idempotency_key.strip():
        raise AppError(
            status_code=400,
            code="IDEMPOTENCY_KEY_REQUIRED",
            message="Idempotency-Key header is required when creating a survey.",
            field="Idempotency-Key",
        )
    if "\x00" in idempotency_key:
        raise AppError(
            status_code=400,
            code="IDEMPOTENCY_KEY_INVALID",
            message="Idempotency-Key header must not contain NUL bytes.",
            field="Idempotency-Key",
        )
    idem_key = idempotency_key.strip()
    if len(idem_key) > 200:
        raise AppError(
            status_code=400,
            code="IDEMPOTENCY_KEY_INVALID",
            message="Idempotency-Key header exceeds 200 characters.",
            field="Idempotency-Key",
        )

    request_hash = _canonical_request_hash(payload)

    existing_survey = db.scalar(
        select(Survey)
        .options(joinedload(Survey.upload), joinedload(Survey.analysis_result))
        .where(
            Survey.owner_id == current_user.id,
            Survey.idempotency_key == idem_key,
        )
    )
    if existing_survey is not None:
        if existing_survey.request_hash != request_hash:
            raise AppError(
                status_code=409,
                code="IDEMPOTENCY_CONFLICT",
                message="Idempotency-Key was already used with a different request payload.",
                field="Idempotency-Key",
            )
        response.status_code = status.HTTP_200_OK
        return _survey_to_record(db, survey=existing_survey, settings=settings)

    if not payload.hard_coral_confirmed:
        raise AppError(
            status_code=422,
            code="HARD_CORAL_CONFIRMATION_REQUIRED",
            message="Explicit user confirmation that the ROI contains hard coral is required.",
            field="hardCoralConfirmed",
        )

    upload = db.scalar(
        select(Upload)
        .options(joinedload(Upload.artifact))
        .where(Upload.id == payload.upload_id)
    )
    if upload is None:
        raise AppError(
            status_code=404,
            code="UPLOAD_NOT_FOUND",
            message="Referenced uploadId does not exist.",
            field="uploadId",
        )
    ensure_owner_or_admin(
        owner_id=upload.owner_id,
        current_user=current_user,
        detail="You do not have permission to create a survey from this upload.",
    )

    now_utc = dt.datetime.now(dt.timezone.utc)
    expires_at = upload.expires_at
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=dt.timezone.utc)
    if expires_at < now_utc:
        raise AppError(
            status_code=422,
            code="UPLOAD_EXPIRED",
            message="Uploaded image has expired; please upload the image again.",
            field="uploadId",
        )

    # Validate ROI pixel dimensions before model invocation.
    roi_to_pixel_box(payload.roi, upload.width, upload.height)

    segmentation_meta: dict[str, Any] | None = None
    if payload.segmentation_id is not None:
        seg_json = resolve_artifact_path(
            settings.data_dir, f"seg/{payload.segmentation_id}.json"
        )
        if seg_json.is_file():
            segmentation_meta = load_saved_segmentation_metadata(
                settings.data_dir, payload.segmentation_id, upload.id
            )
        else:
            sam2_json = resolve_artifact_path(
                settings.data_dir, f"sam2/{payload.segmentation_id}.json"
            )
            if sam2_json.is_file():
                segmentation_meta = load_saved_sam2_metadata(
                    settings.data_dir, payload.segmentation_id, upload.id
                )
            else:
                segmentation_meta = load_saved_segmentation_metadata(
                    settings.data_dir, payload.segmentation_id, upload.id
                )

    if payload.sam2_segmentation_id is not None:
        sam2_meta = load_saved_sam2_metadata(
            settings.data_dir, payload.sam2_segmentation_id, upload.id
        )
        if segmentation_meta is None:
            segmentation_meta = sam2_meta
        elif str(payload.segmentation_id) != str(payload.sam2_segmentation_id):
            segmentation_meta = {**segmentation_meta, "sam2Prompt": sam2_meta}

    preprocessing_meta: dict[str, Any] | None = None
    if payload.preprocessing_id is not None:
        preprocessing_meta = load_saved_preprocessing_metadata(
            settings.data_dir, payload.preprocessing_id, upload.id
        )

    if payload.selected_detection_box_id is not None and payload.detection_id is None:
        raise AppError(
            status_code=422,
            code="DETECTION_ID_REQUIRED",
            message="detectionId is required when selectedDetectionBoxId is provided.",
            field="detectionId",
        )

    detection_meta: dict[str, Any] | None = None
    if payload.detection_id is not None:
        detection_meta = load_saved_detection_metadata(
            settings.data_dir, payload.detection_id, upload.id
        )
        if payload.selected_detection_box_id is not None:
            box_ids = {
                str(b.get("id"))
                for b in (detection_meta.get("boxes") or [])
                if isinstance(b, dict) and b.get("id") is not None
            }
            if payload.selected_detection_box_id not in box_ids:
                raise AppError(
                    status_code=422,
                    code="DETECTION_BOX_NOT_FOUND",
                    message="Referenced selectedDetectionBoxId was not found in detection results.",
                    field="selectedDetectionBoxId",
                )
        detection_meta = {
            **detection_meta,
            "selectedBoxId": payload.selected_detection_box_id,
        }

    region: Region | None = None
    if payload.environment_region_id is not None:
        region = get_region_or_404(db, payload.environment_region_id)
        if payload.environment_as_of is not None and payload.environment_as_of > now_utc.date():
            raise AppError(
                status_code=422,
                code="FUTURE_DATE_NOT_ALLOWED",
                message="Requested environmentAsOf date cannot be in the future.",
                field="environmentAsOf",
            )

    if not vision.is_ready:
        raise AppError(
            status_code=503,
            code=vision.error_code or "MODEL_UNAVAILABLE",
            message="Hard-coral classifier is currently unavailable; survey was not created.",
        )
    if payload.enable_xai and not vit_xai.is_ready:
        raise AppError(
            status_code=503,
            code=vit_xai.error_code or "VIT_XAI_UNAVAILABLE",
            message="ViT Visual Explainability is currently disabled or unavailable.",
        )
    if payload.enable_taxonomy and (not settings.enable_species_taxonomy or not taxonomy.is_ready):
        raise AppError(
            status_code=503,
            code=taxonomy.error_code or "TAXONOMY_UNAVAILABLE",
            message="Coral morphology taxonomy classifier is currently disabled or unavailable.",
        )

    survey_id = uuid.uuid4()
    crop_artifact, cropped_image = create_crop_artifact_from_upload(
        db,
        upload=upload,
        roi=payload.roi,
        survey_id=survey_id,
        data_dir=settings.data_dir,
        owner_id=current_user.id,
    )
    crop_path = resolve_artifact_path(settings.data_dir, crop_artifact.relative_path)
    xai_path = None

    try:
        inference = await vision.predict(cropped_image)
        xai_meta: dict[str, Any] | None = None
        if payload.enable_xai:
            xai_raw = await vision.run_exclusive(
                lambda: vit_xai.compute_attribution_sync(
                    cropped_image, target_label=inference.raw_label
                )
            )
            xai_meta = vit_xai.persist_xai_artifact_and_metadata(
                db,
                survey_id=survey_id,
                cropped_image=cropped_image,
                xai_out=xai_raw,
                owner_id=current_user.id,
            )
            xai_path = resolve_artifact_path(settings.data_dir, f"xai/{survey_id}.png")

        taxonomy_meta: dict[str, Any] | None = None
        if payload.enable_taxonomy:
            tax_raw = await vision.run_exclusive(
                lambda: taxonomy._predict_crop_sync(cropped_image)
            )
            tax_warnings = [
                f"Experimental {taxonomy.level}-level prediction on the confirmed hard-coral ROI only; does not claim species identity.",
                "Taxonomy output is independent of and never overrides M1 hard-coral bleaching health classification.",
            ]
            if tax_raw["review_required"]:
                tax_warnings.append(
                    f"Top confidence ({tax_raw['confidence']:.3f}) is below the {taxonomy._threshold:.2f} review threshold; marked Unresolved / low confidence."
                )
            taxonomy_meta = {
                "status": "complete",
                "level": "genus" if taxonomy.level == "genus" else "morphology",
                "predictedClass": tax_raw["predicted_class"],
                "displayLabel": tax_raw["display_label"],
                "scores": tax_raw["scores"],
                "confidence": tax_raw["confidence"],
                "threshold": taxonomy._threshold,
                "reviewRequired": tax_raw["review_required"],
                "modelId": taxonomy.model_id,
                "revision": taxonomy.revision,
                "device": taxonomy._device,
                "roi": payload.roi.model_dump(mode="json", by_alias=True),
                "elapsedMs": tax_raw["elapsed_ms"],
                "warnings": tax_warnings,
            }
    except Exception:
        db.rollback()
        crop_path.unlink(missing_ok=True)
        if xai_path is not None:
            xai_path.unlink(missing_ok=True)
        raise

    model_version_id = vision.ensure_model_version_row(db)
    health_result = HealthResult(
        status="complete",
        raw_label=inference.raw_label,  # type: ignore[arg-type]
        display_label=inference.display_label,  # type: ignore[arg-type]
        scores=inference.scores,
        review_required=inference.review_required,
        threshold=inference.threshold,
        model_id=inference.model_id,
        revision=inference.revision,
        device=inference.device,
        roi=payload.roi,
        roi_method=payload.roi_method,
        preprocessing_version=inference.preprocessing_version,
        runtime_version=inference.runtime_version,
        elapsed_ms=inference.elapsed_ms,
        error_code=None,
        warnings=inference.warnings,
    )

    pinned_snapshot: ClimateSnapshot | None = None
    climate_result: ClimateResult | None = None
    if region is not None:
        pinned_snapshot = get_latest_snapshot(db, region.id)
        climate_result = build_climate_result_from_snapshot(
            db,
            region=region,
            snapshot=pinned_snapshot,
            days=90,
            as_of=payload.environment_as_of,
            settings=settings,
        )

    evidence_bundle = evaluate_evidence(
        health=health_result,
        climate=climate_result,
        environment_region_id=region.id if region else None,
        image_origin=payload.image_origin,
        pairing_confirmed=payload.pairing_confirmed,
        environment_as_of=payload.environment_as_of,
    )

    survey_status = (
        "partial"
        if (
            region is not None
            and (
                climate_result is None
                or climate_result.status == "unavailable"
                or climate_result.latest is None
            )
        )
        else "complete"
    )

    climate_evidence_payload: dict[str, Any] = {
        "pairingStatus": evidence_bundle.pairing_status,
        "temporalContext": evidence_bundle.temporal_context,
        "geographicalMatch": evidence_bundle.geographical_match,
    }
    if climate_result is not None:
        climate_evidence_payload.update(
            climate_result.model_dump(mode="json", by_alias=True, exclude={"rows"})
        )
        climate_evidence_payload["rows"] = []

    survey = Survey(
        id=survey_id,
        owner_id=current_user.id,
        upload_id=upload.id,
        crop_artifact_id=crop_artifact.id,
        region_id=region.id if region else None,
        status=survey_status,
        image_origin=payload.image_origin.model_dump(mode="json", by_alias=True),
        roi=payload.roi.model_dump(mode="json", by_alias=True),
        pairing_confirmed=payload.pairing_confirmed,
        created_at=now_utc,
        notes=payload.notes,
        idempotency_key=idem_key,
        request_hash=request_hash,
    )
    analysis = AnalysisResult(
        id=uuid.uuid4(),
        survey_id=survey_id,
        model_version_id=model_version_id,
        health=health_result.model_dump(mode="json", by_alias=True),
        climate_snapshot_id=pinned_snapshot.id if pinned_snapshot else None,
        climate_as_of=payload.environment_as_of,
        climate_evidence=climate_evidence_payload,
        segmentation=segmentation_meta,
        preprocessing=preprocessing_meta,
        detection=detection_meta,
        taxonomy=taxonomy_meta,
        xai=xai_meta,
        recommendations=[
            item.model_dump(mode="json", by_alias=True)
            for item in evidence_bundle.recommendations
        ],
        warnings=evidence_bundle.warnings,
        rule_version=RULE_VERSION,
        elapsed_ms=inference.elapsed_ms,
    )

    try:
        db.add(survey)
        db.flush()
        db.add(analysis)
        db.commit()
    except IntegrityError:
        db.rollback()
        crop_path.unlink(missing_ok=True)
        if xai_path is not None:
            xai_path.unlink(missing_ok=True)
        # Concurrent idempotency race check
        raced = db.scalar(
            select(Survey)
            .options(joinedload(Survey.upload), joinedload(Survey.analysis_result))
            .where(
                Survey.owner_id == current_user.id,
                Survey.idempotency_key == idem_key,
            )
        )
        if raced is not None:
            if raced.request_hash != request_hash:
                raise AppError(
                    status_code=409,
                    code="IDEMPOTENCY_CONFLICT",
                    message="Idempotency-Key was already used with a different request payload.",
                    field="Idempotency-Key",
                )
            response.status_code = status.HTTP_200_OK
            return _survey_to_record(db, survey=raced, settings=settings)
        raise
    except Exception:
        db.rollback()
        crop_path.unlink(missing_ok=True)
        if xai_path is not None:
            xai_path.unlink(missing_ok=True)
        raise

    return SurveyRecord(
        id=survey.id,
        created_at=survey.created_at,
        status=survey.status,  # type: ignore[arg-type]
        image=SurveyImageMeta(
            upload_id=upload.id,
            width=upload.width,
            height=upload.height,
            original_sha256=upload.original_sha256,
            preview_url=f"/api/v1/artifacts/{upload.artifact_id}",
            crop_url=f"/api/v1/artifacts/{crop_artifact.id}",
        ),
        image_origin=payload.image_origin,
        environment_region_id=survey.region_id,
        environment_as_of=payload.environment_as_of,
        pairing_confirmed=survey.pairing_confirmed,
        pairing_status=evidence_bundle.pairing_status,
        temporal_context=evidence_bundle.temporal_context,
        geographical_match=evidence_bundle.geographical_match,
        legacy_rule_warning=None,
        notes=survey.notes,
        health=health_result,
        climate=climate_result,
        segmentation=segmentation_meta,
        preprocessing=preprocessing_meta,
        detection=detection_meta,
        taxonomy=taxonomy_meta,
        xai=xai_meta,
        environmental_models=None,
        recommendations=evidence_bundle.recommendations,
        rule_version=RULE_VERSION,
        warnings=evidence_bundle.warnings,
    )


@router.get("", response_model=SurveyListResponse)
def list_surveys(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    region: str | None = Query(default=None),
    status_filter: str | None = Query(default=None, alias="status"),
    owner_id: uuid.UUID | None = Query(default=None, alias="ownerId"),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
    current_user: User = Depends(get_current_user),
) -> SurveyListResponse:
    stmt = (
        select(Survey)
        .options(joinedload(Survey.upload), joinedload(Survey.analysis_result))
    )
    count_stmt = select(func.count(Survey.id))

    if current_user.role != "administrator":
        if owner_id is not None and owner_id != current_user.id:
            raise AppError(
                status_code=403,
                code="FORBIDDEN",
                message="Only administrators may filter surveys by another user.",
                field="ownerId",
            )
        stmt = stmt.where(Survey.owner_id == current_user.id)
        count_stmt = count_stmt.where(Survey.owner_id == current_user.id)
    elif owner_id is not None:
        stmt = stmt.where(Survey.owner_id == owner_id)
        count_stmt = count_stmt.where(Survey.owner_id == owner_id)

    if region is not None:
        if "\x00" in region:
            raise AppError(
                status_code=422,
                code="INVALID_REGION_FILTER",
                message="Region filter must not contain NUL bytes.",
                field="region",
            )
        if region.strip():
            r_clean = region.strip()
            stmt = stmt.where(Survey.region_id == r_clean)
            count_stmt = count_stmt.where(Survey.region_id == r_clean)
    if status_filter is not None:
        if "\x00" in status_filter:
            raise AppError(
                status_code=422,
                code="INVALID_STATUS_FILTER",
                message="Invalid survey status filter.",
                field="status",
            )
        if status_filter.strip():
            s_clean = status_filter.strip()
            if s_clean not in ("complete", "partial", "running", "failed"):
                raise AppError(
                    status_code=422,
                    code="INVALID_STATUS_FILTER",
                    message="Invalid survey status filter.",
                    field="status",
                )
            stmt = stmt.where(Survey.status == s_clean)
            count_stmt = count_stmt.where(Survey.status == s_clean)

    total = int(db.scalar(count_stmt) or 0)
    surveys = db.scalars(
        stmt.order_by(desc(Survey.created_at), desc(Survey.id))
        .offset(offset)
        .limit(limit)
    ).all()

    items = [
        _survey_to_record(
            db, survey=s, settings=settings, include_climate_rows=False
        )
        for s in surveys
    ]
    return SurveyListResponse(
        items=items,
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{survey_id}", response_model=SurveyRecord)
def get_survey(
    survey_id: uuid.UUID,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
    current_user: User = Depends(get_current_user),
) -> SurveyRecord:
    survey = db.scalar(
        select(Survey)
        .options(joinedload(Survey.upload), joinedload(Survey.analysis_result))
        .where(Survey.id == survey_id)
    )
    if survey is None:
        raise AppError(
            status_code=404,
            code="SURVEY_NOT_FOUND",
            message="Survey record not found.",
        )
    ensure_owner_or_admin(
        owner_id=survey.owner_id,
        current_user=current_user,
        detail="You do not have permission to access this survey.",
    )
    return _survey_to_record(
        db, survey=survey, settings=settings, include_climate_rows=True
    )


@router.get(
    "/{survey_id}/report.pdf",
    responses={
        200: {
            "content": {"application/pdf": {}},
            "description": "Immutable PDF report generated from saved survey evidence.",
        }
    },
)
async def export_survey_pdf(
    survey_id: uuid.UUID,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
    current_user: User = Depends(get_current_user),
) -> Response:
    if not settings.enable_report_export:
        raise AppError(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            code="REPORT_EXPORT_UNAVAILABLE",
            message="PDF report export (P1) is disabled.",
        )

    survey = db.scalar(
        select(Survey)
        .options(joinedload(Survey.upload), joinedload(Survey.analysis_result))
        .where(Survey.id == survey_id)
    )
    if survey is None:
        raise AppError(
            status_code=404,
            code="SURVEY_NOT_FOUND",
            message="Survey record not found.",
        )
    ensure_owner_or_admin(
        owner_id=survey.owner_id,
        current_user=current_user,
        detail="You do not have permission to export this survey report.",
    )

    record = _survey_to_record(
        db, survey=survey, settings=settings, include_climate_rows=False
    )

    preview_art = db.get(Artifact, survey.upload.artifact_id) if survey.upload else None
    crop_art = db.get(Artifact, survey.crop_artifact_id)
    preview_path = (
        resolve_artifact_path(settings.data_dir, preview_art.relative_path)
        if preview_art is not None
        else None
    )
    crop_path = (
        resolve_artifact_path(settings.data_dir, crop_art.relative_path)
        if crop_art is not None
        else None
    )
    xai_path = None
    if isinstance(record.xai, dict) and record.xai.get("artifactId"):
        try:
            xai_art = db.get(Artifact, uuid.UUID(str(record.xai["artifactId"])))
            if xai_art is not None:
                xai_path = resolve_artifact_path(settings.data_dir, xai_art.relative_path)
        except (ValueError, AppError):
            xai_path = None

    pdf_bytes = await run_in_threadpool(
        generate_survey_pdf,
        record,
        preview_path=preview_path,
        crop_path=crop_path,
        xai_path=xai_path,
    )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="reefguard-survey-{survey_id}.pdf"',
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "private, no-store",
        },
    )
