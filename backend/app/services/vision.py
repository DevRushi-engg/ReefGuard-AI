"""Singleton VisionClassifier service for M1 hard-coral bleaching classification."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import datetime as dt
import hashlib
import logging
from pathlib import Path
import re
import time
from typing import Any, Callable, TypeVar
import uuid

T = TypeVar("T")

from PIL import Image
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.config import Settings
from app.exceptions import AppError
from app.models import ModelVersion

logger = logging.getLogger(__name__)

EXPECTED_ID2LABEL = {0: "CORAL", 1: "CORAL_BL"}
DISPLAY_LABELS = {
    "CORAL": "Healthy hard coral",
    "CORAL_BL": "Bleached hard coral",
}
M1_LICENSE = "agpl-3.0"
PREPROCESSING_VERSION = "vit-rgb-224-v1"
REVISION_RE = re.compile(r"^[a-fA-F0-9]{40}$")


@dataclass(frozen=True)
class InferenceOutput:
    raw_label: str
    display_label: str
    scores: dict[str, float]
    review_required: bool
    threshold: float
    model_id: str
    revision: str
    device: str
    preprocessing_version: str
    runtime_version: str
    elapsed_ms: float
    warnings: list[str]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class VisionClassifier:
    """Thread-safe, single-worker local ViT classifier with non-fatal degraded startup."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._status: str = "unavailable"
        self._error_code: str | None = None
        self._runtime_version: str | None = None
        self._artifact_sha256: str | None = None
        self._model_version_id: uuid.UUID | None = None
        self._processor: Any = None
        self._model: Any = None
        self._torch: Any = None
        self._device: str = settings.model_device
        self._semaphore = asyncio.Semaphore(1)
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="reefguard-vision"
        )

    @property
    def status(self) -> str:
        return self._status

    @property
    def error_code(self) -> str | None:
        return self._error_code

    @property
    def model_id(self) -> str:
        return self._settings.health_model_id

    @property
    def revision(self) -> str:
        return self._settings.health_model_revision

    @property
    def device(self) -> str:
        return self._device

    @property
    def runtime_version(self) -> str | None:
        return self._runtime_version

    @property
    def artifact_sha256(self) -> str | None:
        return self._artifact_sha256

    @property
    def model_version_id(self) -> uuid.UUID | None:
        return self._model_version_id

    @property
    def is_ready(self) -> bool:
        return self._status == "ready" and self._model is not None and self._processor is not None

    def load(self) -> None:
        """Load M1 into memory once. Never raises; sets status='unavailable'|'failed' on error."""
        if self._settings.skip_model_load:
            self._status = "unavailable"
            self._error_code = "MODEL_LOAD_SKIPPED"
            return

        revision = (self._settings.health_model_revision or "").strip()
        if not REVISION_RE.fullmatch(revision):
            self._status = "unavailable"
            self._error_code = "MODEL_REVISION_UNCONFIGURED"
            logger.warning("Health model revision not configured as 40-char SHA.")
            return

        # Enforce HF_HOME / HF_HUB_OFFLINE BEFORE importing transformers/huggingface_hub.
        self._settings.export_hf_env()
        self._status = "loading"

        try:
            from huggingface_hub import try_to_load_from_cache
            import torch
            import transformers
            from transformers import AutoImageProcessor, AutoModelForImageClassification

            self._torch = torch
            self._runtime_version = (
                f"torch-{torch.__version__};transformers-{transformers.__version__}"
            )
            device = self._settings.model_device
            if device == "cuda" and not torch.cuda.is_available():
                logger.warning("CUDA requested but unavailable; falling back to cpu.")
                device = "cpu"
            self._device = device

            load_opts: dict[str, Any] = {
                "revision": revision,
                "local_files_only": self._settings.model_offline,
                "trust_remote_code": False,
            }
            processor = AutoImageProcessor.from_pretrained(self.model_id, **load_opts)
            model = (
                AutoModelForImageClassification.from_pretrained(
                    self.model_id,
                    use_safetensors=True,
                    attn_implementation="eager",
                    **load_opts,
                )
                .to(device)
                .eval()
            )

            raw_id2label = getattr(model.config, "id2label", None) or {}
            parsed_labels = {int(k): str(v) for k, v in raw_id2label.items()}
            if parsed_labels != EXPECTED_ID2LABEL:
                self._status = "failed"
                self._error_code = "MODEL_CONFIG_INVALID"
                self._processor = None
                self._model = None
                logger.error("Model id2label mismatch: %s", parsed_labels)
                return

            cached_weights = try_to_load_from_cache(
                repo_id=self.model_id,
                filename="model.safetensors",
                revision=revision,
            )
            if isinstance(cached_weights, str) and Path(cached_weights).is_file():
                self._artifact_sha256 = _sha256_file(Path(cached_weights))

            self._processor = processor
            self._model = model
            self._status = "ready"
            self._error_code = None
            logger.info(
                "Loaded model %s@%s on %s", self.model_id, revision, self._device
            )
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
                self._error_code = "MODEL_CACHE_MISSING"
            else:
                self._status = "failed"
                self._error_code = "MODEL_LOAD_FAILED"
            logger.exception("Non-fatal model load failure (%s)", self._error_code)

    def ensure_model_version_row(self, db: Session) -> uuid.UUID | None:
        if not self.is_ready or not self._runtime_version:
            return None
        existing = db.scalar(
            select(ModelVersion).where(
                ModelVersion.model_id == self.model_id,
                ModelVersion.revision == self.revision,
                ModelVersion.runtime_version == self._runtime_version,
            )
        )
        if existing is not None:
            if self._artifact_sha256 and existing.artifact_sha256 != self._artifact_sha256:
                existing.artifact_sha256 = self._artifact_sha256
                db.flush()
            self._model_version_id = existing.id
            return existing.id

        row = ModelVersion(
            id=uuid.uuid4(),
            model_id=self.model_id,
            revision=self.revision,
            artifact_sha256=self._artifact_sha256,
            runtime_version=self._runtime_version,
            label_mapping={str(k): v for k, v in EXPECTED_ID2LABEL.items()},
            license=M1_LICENSE,
            created_at=dt.datetime.now(dt.timezone.utc),
        )
        try:
            with db.begin_nested():
                db.add(row)
                db.flush()
        except IntegrityError:
            existing = db.scalar(
                select(ModelVersion).where(
                    ModelVersion.model_id == self.model_id,
                    ModelVersion.revision == self.revision,
                    ModelVersion.runtime_version == self._runtime_version,
                )
            )
            if existing is None:
                raise
            self._model_version_id = existing.id
            return existing.id

        self._model_version_id = row.id
        return row.id

    def _predict_sync(self, rgb_patch: Image.Image) -> InferenceOutput:
        if not self.is_ready:
            raise AppError(
                status_code=503,
                code=self._error_code or "MODEL_UNAVAILABLE",
                message="Health classifier model is not currently ready.",
            )
        torch = self._torch
        t0 = time.perf_counter()
        patch = rgb_patch.convert("RGB")
        inputs = self._processor(images=patch, return_tensors="pt")
        with torch.inference_mode():
            logits = self._model(
                **{k: v.to(self._device) for k, v in inputs.items()}
            ).logits
            probs = logits.softmax(dim=-1)[0].cpu()

        if probs.shape != (2,) or not torch.isfinite(probs).all():
            raise AppError(
                status_code=500,
                code="MODEL_INFERENCE_INVALID",
                message="Classifier returned invalid probability output.",
            )

        best_idx = int(probs.argmax())
        raw_label = EXPECTED_ID2LABEL[best_idx]
        scores = {
            EXPECTED_ID2LABEL[i]: round(float(probs[i]), 6) for i in EXPECTED_ID2LABEL
        }
        top_score = float(probs[best_idx])
        threshold = self._settings.health_model_threshold
        review_required = top_score < threshold
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        warnings_list: list[str] = [
            "Softmax scores are model confidence values on hard-coral patches, not calibrated ecological certainty."
        ]
        if review_required:
            warnings_list.append(
                f"Top score ({top_score:.3f}) is below the {threshold:.2f} review threshold; manual expert review required."
            )

        return InferenceOutput(
            raw_label=raw_label,
            display_label=DISPLAY_LABELS[raw_label],
            scores=scores,
            review_required=review_required,
            threshold=threshold,
            model_id=self.model_id,
            revision=self.revision,
            device=self._device,
            preprocessing_version=PREPROCESSING_VERSION,
            runtime_version=self._runtime_version or "unknown",
            elapsed_ms=elapsed_ms,
            warnings=warnings_list,
        )

    async def run_exclusive(self, fn: Callable[[], T]) -> T:
        """Run a CPU/GPU inference callable on the shared single-worker lane."""
        try:
            await asyncio.wait_for(self._semaphore.acquire(), timeout=0.01)
        except asyncio.TimeoutError as exc:
            raise AppError(
                status_code=429,
                code="INFERENCE_BUSY",
                message="Inference worker is currently busy; please retry shortly.",
            ) from exc

        try:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(self._executor, fn)
        finally:
            self._semaphore.release()

    async def predict(self, rgb_patch: Image.Image) -> InferenceOutput:
        if not self.is_ready:
            raise AppError(
                status_code=503,
                code=self._error_code or "MODEL_UNAVAILABLE",
                message="Health classifier model is currently unavailable.",
            )
        return await self.run_exclusive(lambda: self._predict_sync(rgb_patch))

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False)
