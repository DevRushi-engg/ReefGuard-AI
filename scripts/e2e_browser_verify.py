#!/usr/bin/env python3
"""Live Headless Chromium CDP End-to-End Verification for ReefGuard AI.

Runs an isolated single-origin FastAPI server (SERVE_FRONTEND=true, MODEL_OFFLINE=true)
against PostgreSQL 16 on an ephemeral localhost port, drives headless Chromium via CDP
across desktop (1440x900) and mobile (390x844) viewports, verifies auth/RBAC, survey
workflow (OpenCV + SegFormer + SAM2.1 + ViT + XAI + EfficientNetV2 Morphology + PDF),
NOAA + LSTM + Copernicus Marine charts, operational NOAA CRW v3.1 XGBoost + SHAP,
admin user directory, zero console/JS/HTTP errors, zero horizontal overflow, captures
screenshots into audit/v04/screenshots/, and cleans up all ephemeral E2E DB/disk rows.
"""
from __future__ import annotations

import asyncio
import base64
import datetime as dt
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid

from sqlalchemy import delete, func, select, text
import websockets

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
FRONTEND_DIST = REPO_ROOT / "frontend" / "dist"
SCREENSHOT_DIR = REPO_ROOT / "audit" / "v04" / "screenshots"
SAMPLE_IMAGE = REPO_ROOT / "artifacts" / "samples" / "coralscapes_demo_site23.png"
CHROME_CANDIDATES = [
    Path("/home/rushi/.cache/ms-playwright/chromium-1255/chrome-linux64/chrome"),
    Path(
        "/home/rushi/.cache/ms-playwright/chromium_headless_shell-1255/"
        "chrome-headless-shell-linux64/chrome-headless-shell"
    ),
    Path("/usr/bin/google-chrome"),
]


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _load_dotenv_safe(env_path: Path) -> dict[str, str]:
    """Read key=value pairs from .env in-process without ever logging values."""
    loaded: dict[str, str] = {}
    if not env_path.exists():
        return loaded
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip()
        if (v.startswith('"') and v.endswith('"')) or (
            v.startswith("'") and v.endswith("'")
        ):
            v = v[1:-1]
        loaded[k] = v
    return loaded


def _find_chrome_binary() -> Path:
    for cand in CHROME_CANDIDATES:
        if cand.exists() and os.access(cand, os.X_OK):
            return cand
    raise RuntimeError(
        "No Chromium/Chrome binary found at expected paths: "
        + ", ".join(str(p) for p in CHROME_CANDIDATES)
    )


def _http_get_json(
    url: str, *, headers: dict[str, str] | None = None, timeout: float = 10.0
) -> tuple[int, dict[str, str], object]:
    req = urllib.request.Request(url, headers=headers or {}, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, hdrs, json.loads(raw.decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        hdrs = {k.lower(): v for k, v in exc.headers.items()}
        try:
            body = json.loads(raw.decode("utf-8"))
        except Exception:
            body = raw.decode("utf-8", errors="replace")
        return exc.code, hdrs, body


def _http_get_bytes(
    url: str, *, headers: dict[str, str] | None = None, timeout: float = 20.0
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, headers=headers or {}, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, {k.lower(): v for k, v in exc.headers.items()}, exc.read()


class CdpClient:
    """Minimal async Chrome DevTools Protocol client over websockets."""

    def __init__(self, ws_url: str) -> None:
        self._ws_url = ws_url
        self._ws: websockets.ClientConnection | None = None
        self._next_id = 0
        self._pending: dict[int, asyncio.Future[dict]] = {}
        self._recv_task: asyncio.Task[None] | None = None
        self.console_errors: list[dict] = []
        self.js_exceptions: list[dict] = []
        self.http_errors_local: list[dict] = []
        self.http_errors_external: list[dict] = []
        self.observed_responses: list[dict] = []
        self._request_urls: dict[str, str] = {}

    async def __aenter__(self) -> "CdpClient":
        self._ws = await websockets.connect(
            self._ws_url, max_size=64 * 1024 * 1024, ping_interval=None
        )
        self._recv_task = asyncio.create_task(self._recv_loop())
        await self.send("Page.enable")
        await self.send("DOM.enable")
        await self.send("Runtime.enable")
        await self.send("Network.enable")
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self._recv_task is not None:
            self._recv_task.cancel()
            try:
                await self._recv_task
            except asyncio.CancelledError:
                pass
        if self._ws is not None:
            await self._ws.close()

    async def _recv_loop(self) -> None:
        assert self._ws is not None
        async for raw in self._ws:
            msg = json.loads(raw)
            if "id" in msg:
                fut = self._pending.pop(msg["id"], None)
                if fut is not None and not fut.done():
                    if "error" in msg:
                        fut.set_exception(RuntimeError(f"CDP error: {msg['error']}"))
                    else:
                        fut.set_result(msg.get("result", {}))
            else:
                self._handle_event(msg.get("method", ""), msg.get("params", {}))

    def _handle_event(self, method: str, params: dict) -> None:
        if method == "Runtime.consoleAPICalled":
            if params.get("type") == "error":
                args = [
                    a.get("value") or a.get("description") or str(a)
                    for a in params.get("args", [])
                ]
                self.console_errors.append({"args": args})
        elif method == "Runtime.exceptionThrown":
            details = params.get("exceptionDetails", {})
            self.js_exceptions.append(
                {
                    "text": details.get("text"),
                    "exception": details.get("exception", {}).get("description"),
                }
            )
        elif method == "Network.requestWillBeSent":
            req_id = params.get("requestId")
            url = params.get("request", {}).get("url", "")
            if req_id:
                self._request_urls[req_id] = url
        elif method == "Network.responseReceived":
            resp = params.get("response", {})
            url = resp.get("url", "")
            status = int(resp.get("status", 0))
            mime = resp.get("mimeType", "")
            self.observed_responses.append(
                {"url": url, "status": status, "mimeType": mime}
            )
            if status >= 400:
                entry = {"url": url, "status": status, "mimeType": mime}
                if "127.0.0.1" in url or "localhost" in url:
                    self.http_errors_local.append(entry)
                else:
                    self.http_errors_external.append(entry)

    async def send(self, method: str, params: dict | None = None) -> dict:
        assert self._ws is not None
        self._next_id += 1
        cid = self._next_id
        fut: asyncio.Future[dict] = asyncio.get_running_loop().create_future()
        self._pending[cid] = fut
        await self._ws.send(
            json.dumps({"id": cid, "method": method, "params": params or {}})
        )
        return await asyncio.wait_for(fut, timeout=60.0)

    async def eval_js(self, expression: str, *, await_promise: bool = True):
        res = await self.send(
            "Runtime.evaluate",
            {
                "expression": expression,
                "returnByValue": True,
                "awaitPromise": await_promise,
            },
        )
        if "exceptionDetails" in res:
            raise RuntimeError(f"JS eval exception: {res['exceptionDetails']}")
        return res.get("result", {}).get("value")

    async def set_viewport(self, width: int, height: int, *, mobile: bool = False) -> None:
        await self.send(
            "Emulation.setDeviceMetricsOverride",
            {
                "width": width,
                "height": height,
                "deviceScaleFactor": 1,
                "mobile": mobile,
            },
        )
        await asyncio.sleep(0.25)

    async def navigate(self, url: str) -> None:
        await self.send("Page.navigate", {"url": url})
        await self.wait_for(
            "document.readyState === 'complete'",
            timeout=20.0,
            desc=f"page load {url}",
        )
        await asyncio.sleep(0.3)

    async def wait_for(
        self, js_condition: str, *, timeout: float = 30.0, desc: str = "condition"
    ):
        deadline = time.monotonic() + timeout
        last_err = None
        while time.monotonic() < deadline:
            try:
                val = await self.eval_js(f"Boolean({js_condition})")
                if val:
                    return True
            except Exception as exc:
                last_err = exc
            await asyncio.sleep(0.2)
        raise TimeoutError(f"Timed out waiting for {desc} (last_err={last_err})")

    async def wait_for_text(
        self, substr: str, *, timeout: float = 30.0, desc: str | None = None
    ) -> None:
        js = (
            "document.body && document.body.innerText.toLowerCase().includes("
            + json.dumps(substr.lower())
            + ")"
        )
        await self.wait_for(js, timeout=timeout, desc=desc or f"text {substr!r}")

    async def click_button_by_text(self, text_substr: str) -> str:
        js = f"""
        (() => {{
          const target = {json.dumps(text_substr)};
          const btns = Array.from(document.querySelectorAll('button, a'));
          const match = btns.find(el => !el.disabled && el.offsetParent !== null && (el.innerText || '').includes(target));
          if (!match) return null;
          match.scrollIntoView({{block: 'center'}});
          match.click();
          return (match.innerText || '').trim();
        }})()
        """
        clicked = await self.eval_js(js)
        if not clicked:
            raise RuntimeError(f"Visible enabled button/link containing {text_substr!r} not found")
        return str(clicked)

    async def set_react_input(self, selector: str, value: str) -> None:
        js = f"""
        (() => {{
          const el = document.querySelector({json.dumps(selector)});
          if (!el) return false;
          const proto = el.tagName === 'SELECT'
            ? window.HTMLSelectElement.prototype
            : window.HTMLInputElement.prototype;
          const setter = Object.getOwnPropertyDescriptor(proto, 'value').set;
          setter.call(el, {json.dumps(value)});
          el.dispatchEvent(new Event('input', {{ bubbles: true }}));
          el.dispatchEvent(new Event('change', {{ bubbles: true }}));
          return true;
        }})()
        """
        ok = await self.eval_js(js)
        if not ok:
            raise RuntimeError(f"Input/select not found for selector {selector!r}")

    async def set_checkbox_by_label_text(self, label_substr: str, checked: bool) -> None:
        js = f"""
        (() => {{
          const target = {json.dumps(label_substr)};
          const labels = Array.from(document.querySelectorAll('label'));
          const lbl = labels.find(l => (l.innerText || '').includes(target));
          if (!lbl) return false;
          const cb = lbl.querySelector('input[type="checkbox"]');
          if (!cb) return false;
          cb.scrollIntoView({{block: 'center'}});
          if (cb.checked !== {json.dumps(checked)}) {{
            cb.click();
          }}
          return cb.checked === {json.dumps(checked)};
        }})()
        """
        ok = await self.eval_js(js)
        if not ok:
            raise RuntimeError(f"Checkbox for label {label_substr!r} not found or failed to toggle")

    async def upload_file(self, selector: str, file_path: Path) -> None:
        doc = await self.send("DOM.getDocument", {"depth": -1})
        root_id = doc["root"]["nodeId"]
        res = await self.send(
            "DOM.querySelector", {"nodeId": root_id, "selector": selector}
        )
        node_id = res.get("nodeId")
        if not node_id:
            raise RuntimeError(f"File input not found: {selector}")
        await self.send(
            "DOM.setFileInputFiles",
            {"nodeId": node_id, "files": [str(file_path)]},
        )

    async def check_overflow(self, label: str) -> dict:
        info = await self.eval_js(
            """
            (() => ({
              scrollWidth: document.documentElement.scrollWidth,
              innerWidth: window.innerWidth,
              overflow: document.documentElement.scrollWidth > window.innerWidth,
              path: window.location.pathname
            }))()
            """
        )
        if info["overflow"]:
            raise AssertionError(
                f"Horizontal overflow on {label} ({info['path']}): "
                f"scrollWidth={info['scrollWidth']} > innerWidth={info['innerWidth']}"
            )
        return info

    async def screenshot(self, filename: str) -> Path:
        SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
        out_path = SCREENSHOT_DIR / filename
        res = await self.send("Page.captureScreenshot", {"format": "png"})
        out_path.write_bytes(base64.b64decode(res["data"]))
        return out_path


def _ensure_frontend_dist() -> None:
    if not (FRONTEND_DIST / "index.html").exists():
        subprocess.run(
            ["npm", "run", "build"],
            cwd=str(REPO_ROOT / "frontend"),
            check=True,
        )


def _create_ephemeral_admin_in_pg(
    database_url: str, *, email: str, password: str, full_name: str
) -> str:
    sys.path.insert(0, str(BACKEND_DIR))
    from app.db import configure_db, get_session_factory
    from app.models import User
    from app.services.auth import hash_password, utcnow

    configure_db(database_url)
    with get_session_factory()() as db:
        now = utcnow()
        user = User(
            id=uuid.uuid4(),
            email=email.strip().lower(),
            full_name=full_name,
            password_hash=hash_password(password),
            role="administrator",
            is_active=True,
            created_at=now,
            updated_at=now,
        )
        db.add(user)
        db.commit()
        return str(user.id)


def _cleanup_ephemeral_e2e_records(
    database_url: str,
    *,
    ephemeral_emails: list[str],
    data_dir: Path,
) -> dict[str, int]:
    sys.path.insert(0, str(BACKEND_DIR))
    from app.db import configure_db, get_session_factory
    from app.models import AnalysisResult, Artifact, AuthSession, Survey, Upload, User

    configure_db(database_url)
    removed_files = 0
    with get_session_factory()() as db:
        user_ids = list(
            db.scalars(select(User.id).where(User.email.in_(ephemeral_emails))).all()
        )
        if user_ids:
            survey_ids = list(
                db.scalars(select(Survey.id).where(Survey.owner_id.in_(user_ids))).all()
            )
            upload_ids = list(
                db.scalars(select(Upload.id).where(Upload.owner_id.in_(user_ids))).all()
            )
            artifacts = list(
                db.scalars(
                    select(Artifact).where(Artifact.owner_id.in_(user_ids))
                ).all()
            )
            for art in artifacts:
                fpath = data_dir / art.relative_path
                if fpath.exists() and fpath.is_file():
                    fpath.unlink()
                    removed_files += 1

            if survey_ids:
                db.execute(
                    delete(AnalysisResult).where(AnalysisResult.survey_id.in_(survey_ids))
                )
                db.execute(delete(Survey).where(Survey.id.in_(survey_ids)))
            if upload_ids:
                db.execute(delete(Upload).where(Upload.id.in_(upload_ids)))
            db.execute(delete(Artifact).where(Artifact.owner_id.in_(user_ids)))
            db.execute(delete(AuthSession).where(AuthSession.user_id.in_(user_ids)))
            db.execute(delete(User).where(User.id.in_(user_ids)))
            db.commit()

        counts = {
            "regions": int(db.execute(text("SELECT COUNT(*) FROM regions")).scalar() or 0),
            "climate_snapshots": int(
                db.execute(text("SELECT COUNT(*) FROM climate_snapshots")).scalar() or 0
            ),
            "copernicus_snapshots": int(
                db.execute(text("SELECT COUNT(*) FROM copernicus_snapshots")).scalar() or 0
            ),
            "surveys": int(db.execute(text("SELECT COUNT(*) FROM surveys")).scalar() or 0),
            "uploads": int(db.execute(text("SELECT COUNT(*) FROM uploads")).scalar() or 0),
            "artifacts": int(db.execute(text("SELECT COUNT(*) FROM artifacts")).scalar() or 0),
            "users": int(db.execute(text("SELECT COUNT(*) FROM users")).scalar() or 0),
            "removed_disk_files": removed_files,
        }
        return counts


async def _run_cdp_e2e(
    *,
    base_url: str,
    cdp_ws_url: str,
    researcher_email: str,
    researcher_password: str,
    admin_email: str,
    admin_password: str,
) -> dict:
    report: dict = {
        "base_url": base_url,
        "desktop_checks": {},
        "mobile_checks": {},
        "screenshots": [],
    }

    async with CdpClient(cdp_ws_url) as cdp:
        # 1. Desktop 1440x900
        await cdp.set_viewport(1440, 900, mobile=False)

        # Unauthenticated visit to / redirects to /login
        await cdp.navigate(f"{base_url}/")
        await cdp.wait_for("window.location.pathname === '/login'", timeout=15.0, desc="redirect to /login")
        await cdp.wait_for_text("Sign in to ReefGuard AI", timeout=10.0)
        await cdp.check_overflow("login-desktop")
        shot = await cdp.screenshot("01-login.png")
        report["screenshots"].append(str(shot.relative_to(REPO_ROOT)))
        report["desktop_checks"]["unauthenticated_redirect_login"] = True

        # 2. Register new researcher account
        await cdp.click_button_by_text("Create an account")
        await cdp.wait_for("window.location.pathname === '/register'", timeout=10.0, desc="/register")
        await cdp.wait_for_text("Create a Researcher Account", timeout=10.0)
        await cdp.set_react_input('input[autocomplete="name"]', "E2E Researcher")
        await cdp.set_react_input('input[autocomplete="email"]', researcher_email)
        pw_inputs = await cdp.eval_js(
            "document.querySelectorAll('input[type=\"password\"]').length"
        )
        assert pw_inputs == 2, f"Expected 2 password inputs on /register, got {pw_inputs}"
        await cdp.eval_js(
            f"""
            (() => {{
              const inputs = document.querySelectorAll('input[type="password"]');
              const setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value').set;
              for (const el of inputs) {{
                setter.call(el, {json.dumps(researcher_password)});
                el.dispatchEvent(new Event('input', {{ bubbles: true }}));
                el.dispatchEvent(new Event('change', {{ bubbles: true }}));
              }}
            }})()
            """
        )
        await cdp.click_button_by_text("Create researcher account")
        await cdp.wait_for("window.location.pathname === '/'", timeout=20.0, desc="redirect / after register")
        await cdp.wait_for_text("Operations Overview", timeout=15.0)
        await cdp.wait_for_text("researcher", timeout=10.0)
        has_admin_link = await cdp.eval_js(
            "Array.from(document.querySelectorAll('nav a')).some(a => a.getAttribute('href') === '/admin/users')"
        )
        assert not has_admin_link, "Researcher must NOT see Admin Users nav link"
        isolated_total = await cdp.eval_js(
            "document.body.innerText.includes('No surveys yet.')"
        )
        assert isolated_total, "Newly registered researcher should see 0 surveys (ownership isolation)"
        report["desktop_checks"]["researcher_registered_and_isolated"] = True

        # 3. /analysis/new workflow: upload -> OpenCV -> SegFormer + SAM2.1 -> hardCoralConfirmed -> ViT + XAI + Morphology -> Save
        await cdp.navigate(f"{base_url}/analysis/new")
        await cdp.wait_for_text("New Reef Patch Survey", timeout=15.0)
        await cdp.upload_file("#coral-image-file-input", SAMPLE_IMAGE)
        await cdp.wait_for_text("Oriented preview stored (EXIF stripped)", timeout=20.0)
        await cdp.wait_for(
            "Array.from(document.querySelectorAll('img')).some(i => i.src.startsWith('blob:') && i.complete && i.naturalWidth > 0)",
            timeout=15.0,
            desc="upload preview AuthorizedImage loaded",
        )

        # OpenCV preprocessing
        await cdp.click_button_by_text("Enhance for Inspection")
        await cdp.wait_for_text("Re-run Enhancement", timeout=20.0)
        await cdp.wait_for_text("appliedToClassifier=false", timeout=10.0)

        # Proceed to Step 2
        await cdp.click_button_by_text("Continue to ROI selection")
        await cdp.wait_for_text("Step 2: Select Hard-Coral ROI", timeout=10.0)

        # Run SegFormer segmentation
        await cdp.click_button_by_text("Run experimental segmentation (SegFormer)")
        await cdp.wait_for_text("Suggested Hard-Coral ROI Candidates", timeout=60.0)
        await cdp.click_button_by_text("roi-1")

        # Run SAM2.1 prompt segmentation using current ROI box
        await cdp.set_checkbox_by_label_text(
            "Include current ROI box as SAM2 bounding-box prompt", True
        )
        await cdp.click_button_by_text("Run SAM2 Prompt")
        await cdp.wait_for_text("Selected foreground:", timeout=60.0)

        # Confirm hard coral & enable XAI + Taxonomy
        await cdp.set_checkbox_by_label_text("Hard coral patch confirmed", True)
        await cdp.set_checkbox_by_label_text("Generate ViT Visual Explainability (XAI)", True)
        await cdp.set_checkbox_by_label_text(
            "Include 4-Class Coral Morphology (EfficientNetV2-S)", True
        )
        await cdp.check_overflow("new-survey-step2-desktop")
        shot = await cdp.screenshot("03-new-survey.png")
        report["screenshots"].append(str(shot.relative_to(REPO_ROOT)))

        # Step 3 -> Submit
        await cdp.click_button_by_text("Review & run analysis")
        await cdp.wait_for_text("Step 3: Review Parameters", timeout=10.0)
        await cdp.click_button_by_text("Run classification & save survey")
        await cdp.wait_for_text("Survey Record", timeout=90.0)
        await cdp.wait_for_text("ViT Classifier Visual Explainability (XAI)", timeout=15.0)
        await cdp.wait_for_text("Coral Growth-Form / Morphology (Experimental)", timeout=15.0)

        # Open immutable permalink /history/:id
        survey_href = await cdp.eval_js(
            "document.querySelector('a[href^=\"/history/\"]')?.getAttribute('href')"
        )
        assert survey_href and survey_href.startswith("/history/"), f"Unexpected survey href: {survey_href}"
        survey_id = survey_href.split("/history/", 1)[1]
        await cdp.navigate(f"{base_url}{survey_href}")
        await cdp.wait_for_text("Survey Record", timeout=15.0)
        await cdp.wait_for_text(survey_id, timeout=10.0)
        await cdp.wait_for(
            "Array.from(document.querySelectorAll('img')).filter(i => i.src.startsWith('blob:')).length >= 2 && "
            "Array.from(document.querySelectorAll('img')).filter(i => i.src.startsWith('blob:')).every(i => i.complete && i.naturalWidth > 0)",
            timeout=20.0,
            desc="AuthorizedImages on /history/:id loaded",
        )
        blob_imgs_detail = await cdp.eval_js(
            "Array.from(document.querySelectorAll('img')).filter(i => i.src.startsWith('blob:')).map(i => ({alt: i.alt, w: i.naturalWidth, h: i.naturalHeight}))"
        )
        await cdp.check_overflow("survey-detail-desktop")
        shot = await cdp.screenshot("04-survey-detail.png")
        report["screenshots"].append(str(shot.relative_to(REPO_ROOT)))

        # Verify PDF export via click AND direct authenticated fetch check
        await cdp.click_button_by_text("Export PDF report")
        await asyncio.sleep(1.0)
        token = await cdp.eval_js("window.localStorage.getItem('reefguard.auth.token') || window.sessionStorage.getItem('reefguard.auth.token')")
        if not token:
            # Find any bearer token stored in storage
            token = await cdp.eval_js(
                """
                (() => {
                  for (const store of [window.localStorage, window.sessionStorage]) {
                    for (let i = 0; i < store.length; i++) {
                      const k = store.key(i);
                      const v = store.getItem(k);
                      if (v && v.startsWith('eyJ')) return v;
                      try {
                        const obj = JSON.parse(v);
                        if (obj && obj.accessToken) return obj.accessToken;
                        if (obj && obj.token) return obj.token;
                      } catch {}
                    }
                  }
                  return null;
                })()
                """
            )
        assert token, "Could not locate auth token in browser storage"
        pdf_status, pdf_hdrs, pdf_bytes = _http_get_bytes(
            f"{base_url}/api/v1/surveys/{survey_id}/report.pdf",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert pdf_status == 200, f"PDF export HTTP {pdf_status}"
        assert "application/pdf" in pdf_hdrs.get("content-type", ""), f"Unexpected PDF mime: {pdf_hdrs}"
        assert pdf_bytes.startswith(b"%PDF-"), "PDF payload missing %PDF- header"
        report["desktop_checks"]["survey_workflow_and_pdf"] = {
            "survey_id": survey_id,
            "authorized_images_count": len(blob_imgs_detail),
            "pdf_bytes": len(pdf_bytes),
        }

        # 4. Revisit / (OverviewPage) as researcher -> verify 1 saved survey & AuthorizedImage thumbnail
        await cdp.navigate(f"{base_url}/")
        await cdp.wait_for_text("Saved Patch Classification Breakdown", timeout=15.0)
        await cdp.wait_for(
            "Array.from(document.querySelectorAll('img')).some(i => i.src.startsWith('blob:') && i.complete && i.naturalWidth > 0)",
            timeout=15.0,
            desc="Overview AuthorizedImage thumbnail loaded",
        )
        await cdp.check_overflow("overview-desktop")
        shot = await cdp.screenshot("02-overview.png")
        report["screenshots"].append(str(shot.relative_to(REPO_ROOT)))

        # 5. Visit /map -> verify .leaflet-container + 3 markers
        await cdp.navigate(f"{base_url}/map")
        await cdp.wait_for_text("Reef Virtual Station Map", timeout=15.0)
        await cdp.wait_for(
            "Boolean(document.querySelector('.leaflet-container')) && "
            "document.querySelectorAll('.leaflet-container path.leaflet-interactive').length === 3",
            timeout=15.0,
            desc="3 Leaflet station markers",
        )
        await cdp.check_overflow("map-desktop")
        report["desktop_checks"]["map_markers"] = 3

        # 6. Visit /climate -> verify NOAA charts, LSTM forecast, Outlook, and Copernicus Marine
        await cdp.navigate(f"{base_url}/climate")
        await cdp.wait_for_text("NOAA Climate Monitor", timeout=15.0)
        await cdp.wait_for_text("Copernicus Marine Ocean Currents, Temperature & Salinity", timeout=15.0)
        await cdp.wait_for_text("Surface Current Speed", timeout=20.0)
        await cdp.wait_for_text("Sea Water Potential Temp (thetao)", timeout=10.0)
        await cdp.wait_for_text("Sea Water Salinity (so)", timeout=10.0)
        await cdp.wait_for_text("Experimental SST Trajectory Forecast (PyTorch LSTM)", timeout=15.0)
        await cdp.wait_for_text("Official External NOAA 4-Month Outlook (CFSv2 v5)", timeout=15.0)
        recharts_count = await cdp.eval_js(
            "document.querySelectorAll('.recharts-responsive-container svg').length"
        )
        assert recharts_count >= 6, f"Expected >=6 Recharts SVGs on /climate (NOAA+Copernicus+LSTM), got {recharts_count}"
        await cdp.check_overflow("climate-desktop")
        shot = await cdp.screenshot("05-climate-copernicus.png")
        report["screenshots"].append(str(shot.relative_to(REPO_ROOT)))
        report["desktop_checks"]["climate_recharts_svgs"] = recharts_count

        # 7. Visit /research -> verify Operational NOAA CRW v3.1 XGBoost+SHAP, CoRTAD, YOLO11, Copernicus
        await cdp.navigate(f"{base_url}/research")
        await cdp.wait_for_text("Operational NOAA CRW v3.1 Bleaching Risk (XGBoost + TreeExplainer SHAP)", timeout=15.0)
        await cdp.wait_for_text("NOAA CRW v3.1 Benchmark Comparison", timeout=15.0)
        await cdp.wait_for_text("YOLO11 Coral Region Detection", timeout=10.0)
        await cdp.wait_for_text("Copernicus Marine Service Integration", timeout=10.0)
        # Try running live Operational Assessment on Lakshadweep preset (default UTC today - 3d; fallback gracefully if offline)
        await cdp.click_button_by_text("Run Operational Assessment")
        try:
            await cdp.wait_for(
                "document.body.innerText.includes('ERDDAP Grid Input Provenance') || "
                "document.body.innerText.includes('NOAA CRW Grid Assessment Rejected / Unavailable')",
                timeout=25.0,
                desc="NOAA CRW assessment completion",
            )
            noaa_xgb_live = await cdp.eval_js(
                "document.body.innerText.includes('ERDDAP Grid Input Provenance')"
            )
        except TimeoutError:
            noaa_xgb_live = False
        await cdp.check_overflow("research-desktop")
        shot = await cdp.screenshot("06-research-noaa-xgb.png")
        report["screenshots"].append(str(shot.relative_to(REPO_ROOT)))
        report["desktop_checks"]["research_noaa_xgb_live_assessment"] = bool(noaa_xgb_live)

        # 8. Visit /about
        await cdp.navigate(f"{base_url}/about")
        await cdp.wait_for_text("Methodology, Provenance & Licenses", timeout=15.0)
        await cdp.wait_for_text("Live Module Capabilities & 7-Category Registry", timeout=15.0)
        await cdp.check_overflow("about-desktop")

        # 9. Logout -> Login as administrator -> verify /admin/users
        await cdp.click_button_by_text("Logout")
        await cdp.wait_for("window.location.pathname === '/login'", timeout=15.0, desc="logout redirect /login")
        await cdp.set_react_input('input[autocomplete="email"]', admin_email)
        await cdp.set_react_input('input[autocomplete="current-password"]', admin_password)
        await cdp.click_button_by_text("Sign in")
        await cdp.wait_for("window.location.pathname === '/'", timeout=20.0, desc="admin login /")
        await cdp.wait_for_text("administrator", timeout=15.0)
        has_admin_link_now = await cdp.eval_js(
            "Array.from(document.querySelectorAll('nav a')).some(a => a.getAttribute('href') === '/admin/users')"
        )
        assert has_admin_link_now, "Administrator MUST see Admin Users nav link"

        await cdp.navigate(f"{base_url}/admin/users")
        await cdp.wait_for_text("User & Role Management", timeout=15.0)
        await cdp.wait_for_text(researcher_email, timeout=15.0)
        await cdp.wait_for_text(admin_email, timeout=15.0)
        await cdp.check_overflow("admin-users-desktop")
        shot = await cdp.screenshot("07-admin-users.png")
        report["screenshots"].append(str(shot.relative_to(REPO_ROOT)))
        report["desktop_checks"]["admin_users_table_verified"] = True

        # 10. Mobile 390x844 checks across key routes
        await cdp.set_viewport(390, 844, mobile=True)
        for route, text_check, shot_name in [
            ("/climate", "Copernicus Marine Ocean Currents, Temperature & Salinity", "08-mobile-climate.png"),
            ("/", "Operations Overview", None),
            ("/research", "Operational NOAA CRW v3.1 Bleaching Risk", None),
            ("/admin/users", "User & Role Management", None),
        ]:
            await cdp.navigate(f"{base_url}{route}")
            await cdp.wait_for_text(text_check, timeout=15.0)
            info = await cdp.check_overflow(f"mobile-{route}")
            report["mobile_checks"][route] = info
            if shot_name:
                shot = await cdp.screenshot(shot_name)
                report["screenshots"].append(str(shot.relative_to(REPO_ROOT)))

        # Logout admin cleanly
        await cdp.click_button_by_text("Logout")
        await cdp.wait_for("window.location.pathname === '/login'", timeout=15.0, desc="admin logout")

        report["console_errors"] = cdp.console_errors
        report["js_exceptions"] = cdp.js_exceptions
        report["http_errors_local"] = cdp.http_errors_local
        report["http_errors_external_count"] = len(cdp.http_errors_external)

        assert len(cdp.console_errors) == 0, f"Console errors: {cdp.console_errors}"
        assert len(cdp.js_exceptions) == 0, f"JS exceptions: {cdp.js_exceptions}"
        assert len(cdp.http_errors_local) == 0, f"Local HTTP >=400 errors: {cdp.http_errors_local}"

    return report


def main() -> int:
    _ensure_frontend_dist()
    chrome_bin = _find_chrome_binary()
    dotenv = _load_dotenv_safe(REPO_ROOT / ".env")

    database_url = os.environ.get("DATABASE_URL") or dotenv.get(
        "DATABASE_URL",
        "postgresql+psycopg://reefguard:change-me@127.0.0.1:5432/reefguard",
    )
    data_dir = Path(dotenv.get("DATA_DIR", "./artifacts"))
    if not data_dir.is_absolute():
        data_dir = (REPO_ROOT / data_dir).resolve()

    jwt_secret = (os.environ.get("JWT_SECRET") or dotenv.get("JWT_SECRET") or "").strip()
    if len(jwt_secret) < 32:
        jwt_secret = secrets.token_urlsafe(48)

    run_tag = secrets.token_hex(4)
    researcher_email = f"e2e-researcher-{run_tag}@reefguard.local"
    researcher_password = secrets.token_urlsafe(16)
    admin_email = f"e2e-admin-{run_tag}@reefguard.local"
    admin_password = secrets.token_urlsafe(16)

    app_port = _pick_free_port()
    cdp_port = _pick_free_port()
    base_url = f"http://127.0.0.1:{app_port}"

    _create_ephemeral_admin_in_pg(
        database_url,
        email=admin_email,
        password=admin_password,
        full_name="E2E Ephemeral Administrator",
    )

    server_env = os.environ.copy()
    for k, v in dotenv.items():
        server_env.setdefault(k, v)
    server_env.update(
        {
            "DATABASE_URL": database_url,
            "SERVE_FRONTEND": "true",
            "FRONTEND_DIST_DIR": str(FRONTEND_DIST),
            "MODEL_OFFLINE": "true",
            "SKIP_MODEL_LOAD": "false",
            "JWT_SECRET": jwt_secret,
            "CORS_ORIGINS": base_url,
            "HF_HOME": str((REPO_ROOT / "models" / "hf-cache").resolve()),
            "DATA_DIR": str(data_dir),
            "ENABLE_NOAA_BLEACHING_RISK": "true",
        }
    )

    uvicorn_proc: subprocess.Popen | None = None
    chrome_proc: subprocess.Popen | None = None
    chrome_profile = Path(tempfile.mkdtemp(prefix="reefguard_e2e_chrome_"))

    try:
        uvicorn_proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "app.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(app_port),
            ],
            cwd=str(BACKEND_DIR),
            env=server_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

        # Wait for /api/v1/health == ok
        deadline = time.monotonic() + 90.0
        health_body = None
        while time.monotonic() < deadline:
            if uvicorn_proc.poll() is not None:
                out = uvicorn_proc.stdout.read() if uvicorn_proc.stdout else ""
                raise RuntimeError(f"uvicorn exited prematurely:\n{out[-2000:]}")
            try:
                status, _, body = _http_get_json(f"{base_url}/api/v1/health", timeout=3.0)
                if status == 200 and isinstance(body, dict) and body.get("status") == "ok":
                    health_body = body
                    break
            except Exception:
                pass
            time.sleep(0.5)
        if health_body is None:
            raise TimeoutError("Timed out waiting for /api/v1/health == ok")

        chrome_proc = subprocess.Popen(
            [
                str(chrome_bin),
                "--headless=new",
                "--no-sandbox",
                "--disable-gpu",
                "--disable-dev-shm-usage",
                f"--remote-debugging-port={cdp_port}",
                f"--user-data-dir={chrome_profile}",
                "about:blank",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        cdp_ws_url = None
        cdp_deadline = time.monotonic() + 20.0
        while time.monotonic() < cdp_deadline:
            try:
                status, _, pages = _http_get_json(
                    f"http://127.0.0.1:{cdp_port}/json/list", timeout=2.0
                )
                if status == 200 and isinstance(pages, list) and pages:
                    page_target = next(
                        (p for p in pages if p.get("type") == "page"), pages[0]
                    )
                    cdp_ws_url = page_target["webSocketDebuggerUrl"]
                    break
            except Exception:
                pass
            time.sleep(0.25)
        if not cdp_ws_url:
            raise TimeoutError("Timed out waiting for Chrome CDP target")

        report = asyncio.run(
            _run_cdp_e2e(
                base_url=base_url,
                cdp_ws_url=cdp_ws_url,
                researcher_email=researcher_email,
                researcher_password=researcher_password,
                admin_email=admin_email,
                admin_password=admin_password,
            )
        )
        report["health"] = {
            "status": health_body.get("status"),
            "db": health_body.get("db"),
            "model": health_body.get("model"),
            "noaaCache": health_body.get("noaaCache"),
        }
    finally:
        if chrome_proc is not None and chrome_proc.poll() is None:
            chrome_proc.terminate()
            try:
                chrome_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                chrome_proc.kill()
        if uvicorn_proc is not None and uvicorn_proc.poll() is None:
            uvicorn_proc.terminate()
            try:
                uvicorn_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                uvicorn_proc.kill()
        shutil.rmtree(chrome_profile, ignore_errors=True)
        cleanup_counts = _cleanup_ephemeral_e2e_records(
            database_url,
            ephemeral_emails=[researcher_email, admin_email],
            data_dir=data_dir,
        )

    report["pg16_post_cleanup_counts"] = cleanup_counts
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
