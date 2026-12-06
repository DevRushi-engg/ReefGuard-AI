"""P1 external NOAA CRW 4-Month Coral Bleaching Outlook adapter (S13 / T25)."""
from __future__ import annotations

import datetime as dt
from email.utils import parsedate_to_datetime
import hashlib
import json
import logging
from pathlib import Path
import re
import time
import urllib.error
import urllib.request
from urllib.parse import urlparse

from app.config import Settings
from app.schemas.outlook import OutlookResponse
from app.services.storage import atomic_write_bytes

logger = logging.getLogger(__name__)

OUTLOOK_PAGE_URL = "https://coralreefwatch.noaa.gov/satellite/bleachingoutlook_cfs/index_all.php"
OUTLOOK_IMAGE_URL = "https://coralreefwatch.noaa.gov/satellite/bleachingoutlook_cfs/current_image/090pct/cur_web_cfsv2_outlook-4mon_v5_090pct_45ns.gif"
OUTLOOK_PRODUCT_NAME = (
    "NOAA Coral Reef Watch 4-Month Coral Bleaching Outlook (CFSv2 v5, 90% probabilistic)"
)
OUTLOOK_RESOLUTION = "0.5 degree"
OUTLOOK_DISCLAIMER = (
    "External NOAA CFSv2 v5 experimental outlook; not a local ReefGuard LSTM forecast."
)

ALLOWLISTED_OUTLOOK_HOSTS = {"coralreefwatch.noaa.gov", "www.coralreefwatch.noaa.gov"}
MAX_OUTLOOK_BYTES = 2 * 1024 * 1024
OUTLOOK_TIMEOUT_SECONDS = 15
OUTLOOK_MAX_RETRIES = 2


def _validate_outlook_url(url: str) -> None:
    parsed = urlparse(url)
    if (
        parsed.scheme != "https"
        or parsed.hostname not in ALLOWLISTED_OUTLOOK_HOSTS
        or parsed.username
        or parsed.password
        or parsed.port not in (None, 443)
    ):
        raise ValueError("Disallowed NOAA outlook URL")


class _OutlookRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _validate_outlook_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _fetch_url_bounded(url: str) -> tuple[bytes, str | None]:
    _validate_outlook_url(url)
    opener = urllib.request.build_opener(_OutlookRedirectHandler())
    last_exc: Exception | None = None

    for attempt in range(OUTLOOK_MAX_RETRIES + 1):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "ReefGuard-AI/0.1"}
            )
            with opener.open(req, timeout=OUTLOOK_TIMEOUT_SECONDS) as resp:
                _validate_outlook_url(resp.geturl())
                last_mod = resp.headers.get("Last-Modified")
                raw = resp.read(MAX_OUTLOOK_BYTES + 1)
            if len(raw) > MAX_OUTLOOK_BYTES:
                raise ValueError("Outlook response exceeded 2 MiB limit")
            return raw, last_mod
        except urllib.error.HTTPError as exc:
            if 400 <= exc.code < 500:
                raise RuntimeError(f"Outlook upstream HTTP {exc.code}") from exc
            last_exc = exc
        except ValueError:
            raise
        except Exception as exc:
            last_exc = exc

        if attempt < OUTLOOK_MAX_RETRIES:
            time.sleep(0.5 * (2**attempt))

    raise RuntimeError("NOAA outlook fetch failed after retries") from last_exc


def _parse_http_last_modified(header_val: str | None) -> str | None:
    if not header_val:
        return None
    try:
        parsed = parsedate_to_datetime(header_val.strip())
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=dt.timezone.utc)
        return parsed.astimezone(dt.timezone.utc).isoformat()
    except Exception:
        return None


def _extract_valid_period(html_text: str) -> str | None:
    """Extract explicit 4-month outlook target window only if clearly present in upstream HTML."""
    # Look for explicit patterns such as "Dec 2026 - Mar 2027" or "December 2026 - March 2027"
    match = re.search(
        r"\b((?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
        r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
        r"\s+20\d{2}\s*(?:-|–|to)\s*"
        r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
        r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
        r"\s+20\d{2})\b",
        html_text,
        re.IGNORECASE,
    )
    if match:
        return re.sub(r"\s+", " ", match.group(1)).strip()
    return None


def _cache_file_path(data_dir: Path) -> Path:
    return data_dir / "outlook" / "latest.json"


def read_cached_outlook(settings: Settings) -> OutlookResponse:
    """Strictly cache-read-only; never makes outbound network requests."""
    cache_path = _cache_file_path(settings.data_dir)
    if not cache_path.is_file():
        return OutlookResponse(
            status="unavailable",
            source_url=OUTLOOK_IMAGE_URL,
            product_page_url=OUTLOOK_PAGE_URL,
            product_name=OUTLOOK_PRODUCT_NAME,
            resolution=OUTLOOK_RESOLUTION,
            issued_at=None,
            valid_period=None,
            fetched_at=None,
            raw_sha256=None,
            disclaimer=OUTLOOK_DISCLAIMER,
            warnings=[
                "No cached NOAA 4-month outlook metadata available. Use Refresh when online."
            ],
        )

    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        cached = OutlookResponse.model_validate(raw)
        cached.status = "cached"
        return cached
    except Exception:
        return OutlookResponse(
            status="unavailable",
            source_url=OUTLOOK_IMAGE_URL,
            product_page_url=OUTLOOK_PAGE_URL,
            product_name=OUTLOOK_PRODUCT_NAME,
            resolution=OUTLOOK_RESOLUTION,
            issued_at=None,
            valid_period=None,
            fetched_at=None,
            raw_sha256=None,
            disclaimer=OUTLOOK_DISCLAIMER,
            warnings=["Cached NOAA 4-month outlook file could not be parsed."],
        )


def refresh_outlook(settings: Settings) -> OutlookResponse:
    """Fetch official NOAA CRW 4-month outlook page & 90% GIF metadata atomically."""
    try:
        page_bytes, page_last_mod = _fetch_url_bounded(OUTLOOK_PAGE_URL)
        gif_bytes, gif_last_mod = _fetch_url_bounded(OUTLOOK_IMAGE_URL)

        html_text = page_bytes.decode("utf-8", errors="replace")
        if "Coral Bleaching" not in html_text and "bleaching" not in html_text.lower():
            raise ValueError("Unexpected HTML content from NOAA outlook page")

        issued_at = _parse_http_last_modified(gif_last_mod) or _parse_http_last_modified(
            page_last_mod
        )
        valid_period = _extract_valid_period(html_text)
        fetched_at = dt.datetime.now(dt.timezone.utc).isoformat()
        raw_sha256 = hashlib.sha256(gif_bytes).hexdigest()

        warnings_list: list[str] = []
        if valid_period is None:
            warnings_list.append(
                "Target 4-month window is rendered inside the official NOAA outlook map banner; see productPageUrl for weekly text notes."
            )

        result = OutlookResponse(
            status="live",
            source_url=OUTLOOK_IMAGE_URL,
            product_page_url=OUTLOOK_PAGE_URL,
            product_name=OUTLOOK_PRODUCT_NAME,
            resolution=OUTLOOK_RESOLUTION,
            issued_at=issued_at,
            valid_period=valid_period,
            fetched_at=fetched_at,
            raw_sha256=raw_sha256,
            disclaimer=OUTLOOK_DISCLAIMER,
            warnings=warnings_list,
        )

        cache_path = _cache_file_path(settings.data_dir)
        atomic_write_bytes(
            cache_path,
            json.dumps(result.model_dump(mode="json", by_alias=True), indent=2).encode(
                "utf-8"
            ),
        )
        return result
    except Exception as exc:
        logger.warning("NOAA 4-month outlook refresh failed: %s", type(exc).__name__)
        cached = read_cached_outlook(settings)
        if cached.status == "cached":
            cached.warnings.append(
                "Live NOAA 4-month outlook refresh failed; returning previously cached metadata."
            )
            return cached
        cached.warnings.append("Live NOAA 4-month outlook refresh failed.")
        return cached
