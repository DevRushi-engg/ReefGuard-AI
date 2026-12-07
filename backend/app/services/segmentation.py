"""P1 SegFormer semantic segmentation service (S11 / T23)."""
from __future__ import annotations

from collections import deque
import datetime as dt
from io import BytesIO
import json
import logging
import math
from pathlib import Path
import re
import time
from typing import Any
import uuid

import numpy as np
from PIL import Image
from sqlalchemy.orm import Session

from app.config import Settings
from app.exceptions import AppError
from app.models import Upload
from app.schemas.segmentation import (
    PixelBox,
    RoiCandidate,
    SegmentationResponse,
    SemanticClassStat,
)
from app.services.image_validation import MIN_SIDE_PX
from app.services.storage import (
    atomic_write_bytes,
    create_artifact_record,
    resolve_artifact_path,
)
from app.services.vision import VisionClassifier

logger = logging.getLogger(__name__)

ALLOWLIST_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "coralscapes_hard_coral_allowlist.json"
)
REVISION_RE = re.compile(r"^[a-fA-F0-9]{40}$")
OCCUPANCY_THRESHOLD = 0.70
MAX_ROI_CANDIDATES = 5
BACKGROUND_CLASS_IDS = {0, 13, 14}


def _load_allowlist() -> dict[str, Any]:
    return json.loads(ALLOWLIST_PATH.read_text(encoding="utf-8"))


def _build_palette() -> list[int]:
    """Deterministic 256-entry RGB palette for lossless indexed PNG semantic masks."""
    palette = [0] * 768
    # Index 0: black
    for idx in range(1, 256):
        # Distinct readable colors via golden-ratio hue spacing
        r = (idx * 67 + 29) % 256
        g = (idx * 131 + 73) % 256
        b = (idx * 197 + 113) % 256
        palette[idx * 3 : idx * 3 + 3] = [r, g, b]
    return palette


_PALETTE_FLAT = _build_palette()


def _render_mask_png(mask: np.ndarray) -> bytes:
    """Save lossless indexed PNG ('P' mode) preserving exact class IDs 0..39."""
    clipped = np.clip(mask, 0, 255).astype(np.uint8)
    pil_mask = Image.fromarray(clipped, mode="P")
    pil_mask.putpalette(_PALETTE_FLAT)
    buf = BytesIO()
    pil_mask.save(buf, format="PNG")
    return buf.getvalue()


def _render_overlay_png(mask: np.ndarray, hard_coral_ids: set[int]) -> bytes:
    """Save translucent RGBA overlay highlighting hard coral vs non-coral substrate."""
    h, w = mask.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)

    is_hard = np.isin(mask, list(hard_coral_ids))
    is_bg = np.isin(mask, list(BACKGROUND_CLASS_IDS))
    is_other = (~is_hard) & (~is_bg)

    # Hard coral: ReefGuard teal (#087F83) with moderate translucency
    rgba[is_hard] = (8, 127, 131, 145)
    # Other non-coral foreground/substrate: muted amber-slate
    rgba[is_other] = (148, 163, 184, 70)
    # Background/dark/ignore remains fully transparent (alpha=0)

    pil_overlay = Image.fromarray(rgba, mode="RGBA")
    buf = BytesIO()
    pil_overlay.save(buf, format="PNG")
    return buf.getvalue()


def extract_connected_roi_candidates(
    hard_coral_mask: np.ndarray,
    *,
    max_candidates: int = MAX_ROI_CANDIDATES,
    occupancy_threshold: float = OCCUPANCY_THRESHOLD,
) -> list[RoiCandidate]:
    """Extract 8-connected hard-coral bounding boxes (>=64x64 px) without scipy."""
    h, w = hard_coral_mask.shape
    if h < MIN_SIDE_PX or w < MIN_SIDE_PX or not bool(hard_coral_mask.any()):
        return []

    # Downsample binary mask cleanly to <= 256 grid for fast pure-Python BFS
    grid_max = 256
    step = max(1, math.ceil(max(h, w) / grid_max))
    if step > 1:
        gh = math.ceil(h / step)
        gw = math.ceil(w / step)
        pad_h = gh * step - h
        pad_w = gw * step - w
        padded = np.pad(
            hard_coral_mask,
            ((0, pad_h), (0, pad_w)),
            mode="constant",
            constant_values=False,
        )
        grid = padded.reshape(gh, step, gw, step).any(axis=(1, 3))
    else:
        gh, gw = h, w
        grid = hard_coral_mask

    visited = np.zeros((gh, gw), dtype=bool)
    raw_boxes: list[tuple[int, int, int, int]] = []
    neighbors = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))

    ys, xs = np.nonzero(grid)
    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if visited[sy, sx]:
            continue
        visited[sy, sx] = True
        q: deque[tuple[int, int]] = deque([(sy, sx)])
        min_y = max_y = sy
        min_x = max_x = sx
        while q:
            cy, cx = q.popleft()
            if cy < min_y:
                min_y = cy
            if cy > max_y:
                max_y = cy
            if cx < min_x:
                min_x = cx
            if cx > max_x:
                max_x = cx
            for dy, dx in neighbors:
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < gh and 0 <= nx < gw and grid[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    q.append((ny, nx))

        x0 = min_x * step
        y0 = min_y * step
        x1 = min(w, (max_x + 1) * step)
        y1 = min(h, (max_y + 1) * step)
        if (x1 - x0) >= MIN_SIDE_PX and (y1 - y0) >= MIN_SIDE_PX:
            raw_boxes.append((x0, y0, x1, y1))

    scored: list[tuple[bool, int, float, RoiCandidate]] = []
    for x0, y0, x1, y1 in raw_boxes:
        patch = hard_coral_mask[y0:y1, x0:x1]
        coral_pixels = int(patch.sum())
        area = int((x1 - x0) * (y1 - y0))
        if coral_pixels == 0 or area == 0:
            continue
        occupancy = round(float(coral_pixels / area), 4)
        meets = occupancy >= occupancy_threshold
        cand = RoiCandidate(
            id="",
            x=round(x0 / w, 6),
            y=round(y0 / h, 6),
            w=round(min(1.0 - (x0 / w), (x1 - x0) / w), 6),
            h=round(min(1.0 - (y0 / h), (y1 - y0) / h), 6),
            pixel_box=PixelBox(x0=x0, y0=y0, x1=x1, y1=y1),
            occupancy=occupancy,
            meets_occupancy_threshold=meets,
            hard_coral_pixels=coral_pixels,
        )
        scored.append((meets, coral_pixels, occupancy, cand))

    scored.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    results: list[RoiCandidate] = []
    for idx, (_, _, _, cand) in enumerate(scored[:max_candidates], start=1):
        results.append(cand.model_copy(update={"id": f"roi-{idx}"}))
    return results


class SegmentationService:
    """Thread-safe SegFormer M3 service sharing the single vision inference lane."""

    def __init__(self, settings: Settings, vision: VisionClassifier) -> None:
        self._settings = settings
        self._vision = vision
        self._allowlist = _load_allowlist()
        self._hard_coral_ids: list[int] = [int(x) for x in self._allowlist["hardCoralIds"]]
        self._hard_coral_set: set[int] = set(self._hard_coral_ids)
        self._id2label: dict[int, str] = {
            int(k): str(v) for k, v in self._allowlist["id2label"].items()
        }
        self._allowlist_version: str = str(self._allowlist["version"])
        self._status: str = "disabled" if not settings.enable_segmentation else "unavailable"
        self._error_code: str | None = (
            "SEGMENTATION_DISABLED" if not settings.enable_segmentation else None
        )
        self._runtime_version: str | None = None
        self._device: str = settings.model_device
        self._processor: Any = None
        self._model: Any = None
        self._torch: Any = None

    @property
    def status(self) -> str:
        return self._status

    @property
    def error_code(self) -> str | None:
        return self._error_code

    @property
    def model_id(self) -> str:
        return self._settings.segmentation_model_id

    @property
    def revision(self) -> str:
        return self._settings.segmentation_model_revision

    @property
    def device(self) -> str:
        return self._device

    @property
    def max_dim(self) -> int:
        return self._settings.segmentation_max_dim

    @property
    def allowlist_version(self) -> str:
        return self._allowlist_version

    @property
    def runtime_version(self) -> str | None:
        return self._runtime_version

    @property
    def is_ready(self) -> bool:
        return (
            self._settings.enable_segmentation
            and self._status == "ready"
            and self._processor is not None
            and self._model is not None
        )

    def load(self) -> None:
        if not self._settings.enable_segmentation:
            self._status = "disabled"
            self._error_code = "SEGMENTATION_DISABLED"
            return

        if self._settings.skip_model_load:
            self._status = "unavailable"
            self._error_code = "SEGMENTATION_LOAD_SKIPPED"
            return

        revision = (self._settings.segmentation_model_revision or "").strip()
        if not REVISION_RE.fullmatch(revision):
            self._status = "unavailable"
            self._error_code = "SEGMENTATION_REVISION_UNCONFIGURED"
            return

        self._settings.export_hf_env()
        self._status = "loading"

        try:
            import torch
            import transformers
            from transformers import (
                SegformerForSemanticSegmentation,
                SegformerImageProcessor,
            )

            self._torch = torch
            self._runtime_version = (
                f"torch-{torch.__version__};transformers-{transformers.__version__}"
            )
            device = self._settings.model_device
            if device == "cuda" and not torch.cuda.is_available():
                device = "cpu"
            self._device = device

            opts: dict[str, Any] = {
                "revision": revision,
                "local_files_only": self._settings.model_offline,
                "trust_remote_code": False,
            }
            processor = SegformerImageProcessor.from_pretrained(self.model_id, **opts)
            model = (
                SegformerForSemanticSegmentation.from_pretrained(
                    self.model_id,
                    use_safetensors=True,
                    **opts,
                )
                .to(device)
                .eval()
            )

            raw_id2label = getattr(model.config, "id2label", None) or {}
            model_ids = {int(k) for k in raw_id2label.keys()}
            if not self._hard_coral_set.issubset(model_ids):
                self._status = "failed"
                self._error_code = "SEGMENTATION_CONFIG_INVALID"
                self._processor = None
                self._model = None
                return

            self._processor = processor
            self._model = model
            self._status = "ready"
            self._error_code = None
            logger.info("Loaded segmentation model %s@%s on %s", self.model_id, revision, device)
        except Exception as exc:
            self._processor = None
            self._model = None
            msg = str(exc).lower()
            if (
                "localentrynotfound" in type(exc).__name__.lower()
                or "offline" in msg
                or "local_files_only" in msg
                or "cannot find the requested files" in msg
            ):
                self._status = "unavailable"
                self._error_code = "SEGMENTATION_CACHE_MISSING"
            else:
                self._status = "failed"
                self._error_code = "SEGMENTATION_LOAD_FAILED"
            logger.exception("Non-fatal segmentation load failure (%s)", self._error_code)

    def _infer_mask_sync(self, rgb_image: Image.Image) -> tuple[np.ndarray, float]:
        torch = self._torch
        orig_w, orig_h = rgb_image.size
        resized = rgb_image
        if max(orig_w, orig_h) > self.max_dim:
            resized = rgb_image.copy()
            resized.thumbnail((self.max_dim, self.max_dim), Image.Resampling.BILINEAR)

        t0 = time.perf_counter()
        inputs = self._processor(images=resized, return_tensors="pt")
        with torch.inference_mode():
            outputs = self._model(
                **{k: v.to(self._device) for k, v in inputs.items()}
            )
            seg_tensor = self._processor.post_process_semantic_segmentation(
                outputs, target_sizes=[(orig_h, orig_w)]
            )[0].cpu()
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        mask = seg_tensor.numpy()
        if mask.shape != (orig_h, orig_w):
            raise AppError(
                status_code=500,
                code="SEGMENTATION_SHAPE_MISMATCH",
                message="Segmentation mask dimensions did not match oriented image.",
            )
        return mask, elapsed_ms

    async def segment_upload(
        self,
        db: Session,
        *,
        upload: Upload,
        owner_id: uuid.UUID | None = None,
    ) -> SegmentationResponse:
        if not self._settings.enable_segmentation:
            raise AppError(
                status_code=503,
                code="SEGMENTATION_UNAVAILABLE",
                message="Automatic coral segmentation (P1) is disabled.",
            )
        if not self.is_ready:
            raise AppError(
                status_code=503,
                code=self._error_code or "SEGMENTATION_UNAVAILABLE",
                message="Segmentation model is currently unavailable.",
            )
        if upload.artifact is None:
            raise AppError(
                status_code=404,
                code="UPLOAD_ARTIFACT_MISSING",
                message="Upload artifact is missing.",
            )
        preview_path = resolve_artifact_path(
            self._settings.data_dir, upload.artifact.relative_path
        )
        if not preview_path.is_file():
            raise AppError(
                status_code=404,
                code="UPLOAD_ARTIFACT_MISSING",
                message="Upload image file is missing on disk.",
            )

        with Image.open(preview_path) as im:
            rgb = im.convert("RGB")
        orig_w, orig_h = rgb.size

        mask, elapsed_ms = await self._vision.run_exclusive(
            lambda: self._infer_mask_sync(rgb)
        )

        hard_coral_mask = np.isin(mask, self._hard_coral_ids)
        total_pixels = int(orig_w * orig_h)
        hard_coral_pixels = int(hard_coral_mask.sum())
        visible_fraction = round(float(hard_coral_pixels / total_pixels), 6)

        unique_ids, counts = np.unique(mask, return_counts=True)
        class_counts: list[SemanticClassStat] = []
        for cid, cnt in sorted(
            zip(unique_ids.tolist(), counts.tolist()),
            key=lambda x: x[1],
            reverse=True,
        ):
            cid_int = int(cid)
            cnt_int = int(cnt)
            class_counts.append(
                SemanticClassStat(
                    class_id=cid_int,
                    label=self._id2label.get(cid_int, f"class_{cid_int}"),
                    is_hard_coral=cid_int in self._hard_coral_set,
                    pixel_count=cnt_int,
                    fraction=round(float(cnt_int / total_pixels), 6),
                )
            )

        roi_candidates = extract_connected_roi_candidates(hard_coral_mask)

        seg_id = uuid.uuid4()
        mask_bytes = _render_mask_png(mask)
        overlay_bytes = _render_overlay_png(mask, self._hard_coral_set)

        effective_owner = owner_id if owner_id is not None else upload.owner_id
        mask_artifact = create_artifact_record(
            db,
            data_dir=self._settings.data_dir,
            kind="seg_mask",
            relative_path=f"seg/{seg_id}_mask.png",
            content_type="image/png",
            data=mask_bytes,
            owner_id=effective_owner,
        )
        overlay_artifact = create_artifact_record(
            db,
            data_dir=self._settings.data_dir,
            kind="seg_overlay",
            relative_path=f"seg/{seg_id}_overlay.png",
            content_type="image/png",
            data=overlay_bytes,
            owner_id=effective_owner,
        )
        db.commit()

        warnings_list = [
            "visibleHardCoralFraction measures visible image pixels from SegFormer M3, not true benthic reef cover.",
            "Manual hard-coral ROI confirmation remains required before M1 health classification.",
        ]
        if max(orig_w, orig_h) > self.max_dim:
            warnings_list.append(
                f"Input resized to longest side <= {self.max_dim}px for bounded CPU memory inference, then upsampled to {orig_w}x{orig_h}."
            )
        if not roi_candidates:
            warnings_list.append(
                "No connected hard-coral region >= 64x64 px detected; select ROI manually."
            )

        response = SegmentationResponse(
            segmentation_id=seg_id,
            upload_id=upload.id,
            width=orig_w,
            height=orig_h,
            model_id=self.model_id,
            revision=self.revision,
            allowlist_version=self.allowlist_version,
            mask_url=f"/api/v1/artifacts/{mask_artifact.id}",
            overlay_url=f"/api/v1/artifacts/{overlay_artifact.id}",
            visible_hard_coral_fraction=visible_fraction,
            hard_coral_pixel_count=hard_coral_pixels,
            class_counts=class_counts,
            roi_candidates=roi_candidates,
            elapsed_ms=elapsed_ms,
            warnings=warnings_list,
        )

        # Persist verified server-computed metadata so POST /surveys can link segmentationId safely.
        meta_path = resolve_artifact_path(
            self._settings.data_dir, f"seg/{seg_id}.json"
        )
        atomic_write_bytes(
            meta_path,
            json.dumps(
                {
                    **response.model_dump(mode="json", by_alias=True),
                    "createdAt": dt.datetime.now(dt.timezone.utc).isoformat(),
                },
                indent=2,
            ).encode("utf-8"),
        )
        return response


def load_saved_segmentation_metadata(
    data_dir: Path, segmentation_id: uuid.UUID, upload_id: uuid.UUID
) -> dict[str, Any]:
    meta_path = resolve_artifact_path(data_dir, f"seg/{segmentation_id}.json")
    if not meta_path.is_file():
        raise AppError(
            status_code=404,
            code="SEGMENTATION_NOT_FOUND",
            message="Referenced segmentationId was not found.",
            field="segmentationId",
        )
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    if data.get("uploadId") != str(upload_id):
        raise AppError(
            status_code=422,
            code="SEGMENTATION_UPLOAD_MISMATCH",
            message="segmentationId does not belong to the specified uploadId.",
            field="segmentationId",
        )
    return data
