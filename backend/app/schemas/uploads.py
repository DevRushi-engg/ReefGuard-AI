"""Upload response schemas."""
from __future__ import annotations

import datetime as dt
import uuid

from app.schemas.common import CamelModel


class UploadResponse(CamelModel):
    upload_id: uuid.UUID
    width: int
    height: int
    content_type: str
    original_sha256: str
    preview_url: str
    expires_at: dt.datetime
