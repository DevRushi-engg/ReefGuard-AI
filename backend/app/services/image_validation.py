"""Streaming upload validation, EXIF stripping, and deterministic ROI cropping."""
from __future__ import annotations

import datetime as dt
import hashlib
from io import BytesIO
import math
from pathlib import Path
import uuid
import warnings

from fastapi import UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError
from sqlalchemy.orm import Session

from app.config import Settings
from app.exceptions import AppError
from app.models import Artifact, Upload
from app.schemas.surveys import RoiBox
from app.services.storage import create_artifact_record, resolve_artifact_path

CHUNK_SIZE = 64 * 1024
MIN_SIDE_PX = 64
ALLOWED_FORMATS = {"JPEG", "PNG"}


async def stream_upload_bytes(upload_file: UploadFile, max_bytes: int) -> bytes:
    """Read upload incrementally and reject > max_bytes before full buffering."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload_file.read(CHUNK_SIZE)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise AppError(
                status_code=413,
                code="UPLOAD_TOO_LARGE",
                message=f"Uploaded image exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MiB.",
                field="image",
            )
        chunks.append(chunk)
    if total == 0:
        raise AppError(
            status_code=400,
            code="EMPTY_UPLOAD",
            message="Uploaded image file is empty.",
            field="image",
        )
    return b"".join(chunks)


def decode_and_strip_image(raw_bytes: bytes, *, max_pixels: int) -> tuple[Image.Image, bytes]:
    """Validate JPEG/PNG, apply EXIF orientation, convert to RGB, and strip EXIF metadata."""
    Image.MAX_IMAGE_PIXELS = max_pixels
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(raw_bytes)) as im:
                if im.format not in ALLOWED_FORMATS or getattr(im, "n_frames", 1) != 1:
                    raise AppError(
                        status_code=415,
                        code="UNSUPPORTED_IMAGE_FORMAT",
                        message="Only single-frame JPEG and PNG images are supported.",
                        field="image",
                    )
                if im.width * im.height > max_pixels:
                    raise AppError(
                        status_code=413,
                        code="IMAGE_TOO_LARGE_PIXELS",
                        message=f"Image dimensions exceed {max_pixels:,} pixel limit.",
                        field="image",
                    )
                oriented = ImageOps.exif_transpose(im).convert("RGB")
    except AppError:
        raise
    except Image.DecompressionBombError as exc:
        raise AppError(
            status_code=413,
            code="IMAGE_TOO_LARGE_PIXELS",
            message=f"Image dimensions exceed {max_pixels:,} pixel limit.",
            field="image",
        ) from exc
    except Image.DecompressionBombWarning as exc:
        raise AppError(
            status_code=413,
            code="IMAGE_TOO_LARGE_PIXELS",
            message=f"Image dimensions exceed {max_pixels:,} pixel limit.",
            field="image",
        ) from exc
    except UnidentifiedImageError as exc:
        raise AppError(
            status_code=415,
            code="UNSUPPORTED_IMAGE_FORMAT",
            message="File is not a valid JPEG or PNG image.",
            field="image",
        ) from exc
    except (OSError, SyntaxError, EOFError, ValueError) as exc:
        raise AppError(
            status_code=400,
            code="CORRUPT_IMAGE",
            message="Uploaded image could not be decoded cleanly.",
            field="image",
        ) from exc

    if oriented.width < MIN_SIDE_PX or oriented.height < MIN_SIDE_PX:
        raise AppError(
            status_code=422,
            code="IMAGE_TOO_SMALL",
            message=f"Oriented image must be at least {MIN_SIDE_PX}x{MIN_SIDE_PX} pixels.",
            field="image",
        )

    out_buf = BytesIO()
    # Saving a clean RGB image to PNG omits all EXIF/GPS/device metadata.
    oriented.save(out_buf, format="PNG")
    return oriented, out_buf.getvalue()


def save_validated_upload(
    raw_bytes: bytes,
    *,
    db: Session,
    settings: Settings,
    owner_id: uuid.UUID,
) -> Upload:
    original_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    oriented, png_bytes = decode_and_strip_image(
        raw_bytes, max_pixels=settings.max_image_pixels
    )

    upload_id = uuid.uuid4()
    artifact_id = uuid.uuid4()
    rel_path = f"uploads/{upload_id}.png"

    now = dt.datetime.now(dt.timezone.utc)
    expires_at = now + dt.timedelta(hours=settings.upload_expiry_hours)

    artifact = create_artifact_record(
        db,
        data_dir=settings.data_dir,
        kind="upload_preview",
        relative_path=rel_path,
        content_type="image/png",
        data=png_bytes,
        artifact_id=artifact_id,
        owner_id=owner_id,
    )
    db.flush()

    upload = Upload(
        id=upload_id,
        owner_id=owner_id,
        artifact_id=artifact.id,
        original_sha256=original_sha256,
        width=oriented.width,
        height=oriented.height,
        created_at=now,
        expires_at=expires_at,
    )
    db.add(upload)
    db.commit()
    db.refresh(upload)
    return upload


def roi_to_pixel_box(roi: RoiBox, width: int, height: int) -> tuple[int, int, int, int]:
    """Deterministic normalized [0,1] ROI to pixel coordinates matching frontend preview."""
    x0 = max(0, math.floor(roi.x * width))
    y0 = max(0, math.floor(roi.y * height))
    x1 = min(width, math.ceil((roi.x + roi.w) * width))
    y1 = min(height, math.ceil((roi.y + roi.h) * height))

    if (x1 - x0) < MIN_SIDE_PX or (y1 - y0) < MIN_SIDE_PX:
        raise AppError(
            status_code=422,
            code="ROI_TOO_SMALL",
            message=(
                f"Selected crop region resolves to {x1 - x0}x{y1 - y0} pixels; "
                f"minimum required is {MIN_SIDE_PX}x{MIN_SIDE_PX} pixels."
            ),
            field="roi",
        )
    return x0, y0, x1, y1


def create_crop_artifact_from_upload(
    db: Session,
    *,
    upload: Upload,
    roi: RoiBox,
    survey_id: uuid.UUID,
    data_dir: Path,
    owner_id: uuid.UUID | None = None,
) -> tuple[Artifact, Image.Image]:
    if upload.artifact is None:
        raise AppError(
            status_code=404,
            code="UPLOAD_ARTIFACT_MISSING",
            message="Upload image artifact is missing.",
            field="uploadId",
        )
    preview_path = resolve_artifact_path(data_dir, upload.artifact.relative_path)
    if not preview_path.is_file():
        raise AppError(
            status_code=404,
            code="UPLOAD_ARTIFACT_MISSING",
            message="Upload image file is missing on disk.",
            field="uploadId",
        )

    with Image.open(preview_path) as im:
        rgb = im.convert("RGB")
        box = roi_to_pixel_box(roi, rgb.width, rgb.height)
        cropped = rgb.crop(box).convert("RGB")

    buf = BytesIO()
    cropped.save(buf, format="PNG")
    crop_bytes = buf.getvalue()

    crop_artifact = create_artifact_record(
        db,
        data_dir=data_dir,
        kind="survey_crop",
        relative_path=f"crops/{survey_id}.png",
        content_type="image/png",
        data=crop_bytes,
        owner_id=owner_id if owner_id is not None else upload.owner_id,
    )
    return crop_artifact, cropped
