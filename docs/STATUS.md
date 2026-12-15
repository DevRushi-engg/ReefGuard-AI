# Implementation status ledger
Updated 2026-12-05 (Phase 5 Release verification & final Gate 1/Gate 2 acceptance completed on target machine at `2026-12-05T16:11Z`).

| Gate | Status | Evidence / owner |
|---|---|---|
| Model license decision | **applied (Option A — AGPL-3.0)** | Root `LICENSE` (AGPL-3.0) + `NOTICE` (§3 updated for active P1 `M3`/`D2`/`S13`, `D1` reference-only); `M1` pinned SHA `678da240bd46d5a00d5d0f26cd5e4e129685ca71`. |
| Environment inventory | **passed** | `scripts/bootstrap_env.sh`, `backend/requirements.txt`, `.venv/bin/python -m pip check` (0 broken), `tests/test_noaa_station.py` (7/7 OK). |
| Health POC | **passed** (T05/T06/T08 baseline) | `artifacts/health.json`, `artifacts/health-offline.json`, `artifacts/samples/manifest.csv`, `artifacts/health-{online,offline}.time.txt`. |
| NOAA live/cache POC | **passed** (T09/T11 baseline) | `artifacts/noaa/{lakshadweep,gulf_of_kutch,gulf_of_mannar}.{json,snapshot.json}` + raw `.txt` snapshots. |
| Segmentation POC | **passed (timeboxed feasibility)** | `artifacts/segmentation/{result.json,semantic-mask.png,overlay.png,hard-coral-mask.png}`, `artifacts/segment.time.txt`. Peak RSS ~5.57 GiB at 2048×1024 (`do_resize: false`). |
| API + DB | **passed** (Phase 2 & Gate 2) | `compose.yaml` (`postgres:16-alpine`), `alembic upgrade head` (`0001_initial_schema`, 8 tables + 3 regions), `backend/tests/` (**26/26 passed**, `50.51s`), `docs/openapi.json` (12 paths), live PG + uvicorn + M1 + NOAA + restart persistence (`220e8d42-b260-4280-bbb5-fd6fcf871a78`) + `scripts/backup_restore.sh` (`42` SHA-256 entries) verified. |
| Frontend end-to-end | **passed** (Phase 3 & Gate 2) | `frontend/` (`React 18 + Vite 6 + TypeScript + Tailwind CSS + Leaflet + Recharts`); `npx tsc --noEmit` (0 errors), `npm test` (**8 files, 20/20 passed**, `3.62s`), `npm run build` (`6.69s`) OK; `100,000`-step `clampRoiBox()` grid sweep (`0` overflows); live Chromium E2E across all 6 routes (`1440×900`, `390×844`) with 0 console/API errors & 0 overflow. |
| P0 acceptance | **passed** (Phase 4A & Phase 5) | `T01`–`T22` all passed on target machine (see Acceptance Matrix below). |
| P1 feature decision | **passed (S11, S12, S13 end-to-end)** | **S11** (M3 SegFormer `POST /uploads/{id}/segment`, `ENABLE_SEGMENTATION=true`, `1024px` cap, `coralscapes-hard-coral-v1`), **S12** (ReportLab PDF `GET /surveys/{id}/report.pdf`), **S13** (`GET /outlook`, `POST /outlook/refresh`) implemented & verified (`T23`–`T25` passed). **S14** (`T26` Auth) & **S15** (`T27` XAI) deferred to Semester II. |
| Handover and guide signoff | **ready for stakeholder/guide signoff** | `README.md`, `docs/DEPLOY.md`, `docs/PROVENANCE.md` (deduplicated), `LICENSE`, `NOTICE` (§3 updated), `.gitignore` (`.agents/` excluded) finalized; `T21` secrecy & `T22` license audits clean; offline startup + backup/restore verified. |

## Phase 1 Execution Log (2026-12-05 UTC)

### 1. Repo & Hygiene Check
- Verified `.gitignore` excludes `.venv/`, `.env`, `.env.*` (`!.env.example`), `artifacts/`, `models/`, `datasets/`, `uploads/`, `cache/`, `reports/`, `*.pt`, `*.pth`, `*.onnx`, `*.safetensors`, `*.sqlite3`, `references/original-project-documents/`.
- Initialized Git repository (`git init`) and created baseline commit `560d93b` (`27` starter files; `references/` and `.agents/` excluded). Verified via `git status --short --ignored` and `git ls-files`.

### 2. Target Machine & Python `.venv`
- **Host:** Linux `6.2.0-39-generic` x86_64, 12th Gen Intel Core i5-12500H (16 logical CPUs), 15 GiB RAM (8.9 GiB available), 101 GiB disk free, no GPU (`MODEL_DEVICE=cpu`), Python `3.11.4`, Node `v22.14.0`, npm `10.9.2`, Docker `25.0.2`, Git `2.46.2`.
- **Commands (exit 0):**
  - `bash scripts/bootstrap_env.sh` (creates `.venv`, installs `torch==2.15.0+cpu`, `torchvision==0.29.2+cpu`, `-r experiments/requirements-vision.txt`, runs `python -m pip check` -> `No broken requirements found.`, freezes `artifacts/pip-freeze.txt`, runs `python -m unittest discover -s tests -v` -> `Ran 7 tests in 0.000s OK`).

### 3. Upstream Model & Licensing Inspection
- **M1:** `NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1` | SHA `678da240bd46d5a00d5d0f26cd5e4e129685ca71` | `agpl-3.0` | `model.safetensors` (`343,223,968` B, SHA-256 `a0f055483ce001e14a031812e841e256cad5dac40dd1a21b7872d4b7cdc8d433`) | `id2label={"0":"CORAL","1":"CORAL_BL"}`.
- **M2:** `NMFS-OSI/yolo11n-cls-noaa-esd-coral-bleaching` | SHA `56a5d866f49def36c12f2f0b8af9b7af63968de0` | `agpl-3.0` | `.pt`/`.onnx` only (no safetensors); fallback unnecessary since M1 warm latency is <0.2s.
- **M3:** `EPFL-ECEO/segformer-b2-finetuned-coralscapes-1024-1024` | SHA `c4bf10da31d01e6d628da7febec9dc52f8c708e4` | `apache-2.0` | `model.safetensors` (`109,560,912` B, SHA-256 `853d082141c43113cafe81b90aeb9c730a6f3f7c017293efb628f5e3a7ddebe4`). **Note:** `config.json` `id2label` contains numeric strings `0..39` and stale ImageNet `label2id`; authoritative class names live in `EPFL-ECEO/coralscapes/id2label.json` (SHA `ce6fa7f56460e1a8f683e4d73b2858145cf70020`).
- **M4 & HF Permissive Search:** `ArniGoyal/Coral-Reef-Health-Monitoring` (MIT code only; unvetted `.pth` pickle weights, 3-class taxonomy) and `prithivMLmods/Coral-Health` (Apache-2.0 SigLIP2 weights trained on uncurated `odbl` `aneeshd27/Corals-Classification` zip dataset) lack scientific/provenance validation and are rejected. See `docs/PROVENANCE.md` §2–3.

### 4. NOAA Live & Offline POC
- **Commands (all exit 0):**
  - `python3 experiments/noaa_station.py --region lakshadweep --days 90 --out artifacts/noaa`
  - `python3 experiments/noaa_station.py --region gulf_of_kutch --days 90 --out artifacts/noaa`
  - `python3 experiments/noaa_station.py --region gulf_of_mannar --days 90 --out artifacts/noaa`
  - `python3 experiments/noaa_station.py --region lakshadweep --days 30 --out artifacts/noaa --offline`
- **Observations:** All 3 files have 15,334 lines / 15,312 daily rows (`1985-01-01` to `2026-12-03`). Latest observation date `2026-12-03` (`delayed: false`):
  - `lakshadweep` (`10.325, 72.875`), SHA-256 `dbed6d982c1fa42b6e50929743d81c0c279221b740c20df4b4c2bbeaa8375d36`: `sst_c=30.35`, `anomaly_c=1.96`, `hotspot_c=0.43`, `dhw_c_weeks=0.0`, `alert_code=1` (Bleaching Watch); offline re-read returned `status="cached"`, 30 rows.
  - `gulf_of_kutch` (`22.225, 69.575`), SHA-256 `448d7288e7ee03f65fbffbffb9681a369a367895c6ec733f62e980bff52b0f9d`: `sst_c=26.56`, `anomaly_c=0.856`, `hotspot_c=0.0`, `dhw_c_weeks=0.0`, `alert_code=0` (No Stress). Historical scan confirmed codes `0..6` matching NOAA CRW v3.1 (Dec 2023) 0–7 alert scale.
  - `gulf_of_mannar` (`8.85, 78.975`), SHA-256 `774b2019ba8091c3f804116d7182ba4038f07bbe0c4eba8e9f4919084d27ac1c`: `sst_c=28.84`, `anomaly_c=1.086`, `hotspot_c=0.0`, `dhw_c_weeks=0.0`, `alert_code=0` (No Stress).
  - Headers record `First Valid DHW Date: 1985 25 03` and `First Valid BAA Date: 1985 31 03` (`YYYY DD MM`); zero sentinel values (`<= -99` / `>= 999`) found in current rows.

### 5. Health Classifier Functional Smoke Test (M1 on 20 D1 Test Patches)
- **Dataset:** `NMFS-OSI/NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset` (SHA `8175d66ef0346795ace415b8b3950ee612ae1463`, Public Domain, Hawaiian Archipelago 2014–2019). Deterministically sampled 10 `CORAL` + 10 `CORAL_BL` test-split patches (`artifacts/samples/manifest.csv`).
- **Commands (exit 0):**
  - Online: `HF_HOME="$PWD/models/hf-cache" /usr/bin/time -v .venv/bin/python experiments/health_smoke.py --revision 678da240bd46d5a00d5d0f26cd5e4e129685ca71 ... --out artifacts/health.json`
  - Offline: `HF_HOME="$PWD/models/hf-cache" /usr/bin/time -v .venv/bin/python experiments/health_smoke.py --revision 678da240bd46d5a00d5d0f26cd5e4e129685ca71 ... --out artifacts/health-offline.json --offline`
- **Measured Performance & Determinism:**
  - Online load (incl. download): `87,205.78 ms`, Peak RSS `765,328 KiB` (~747 MiB).
  - Offline cached load: `52.85 ms`, Peak RSS `739,540 KiB` (~722 MiB).
  - Offline inference latency: first image `561.53 ms`, warm mean (images 2–20) `191.17 ms` (steady state `135.91–151.65 ms`; well `< 30s` -> synchronous `201` POST `/api/v1/surveys` recommended).
  - Repeat-run consistency (T08): max absolute score delta `0.0`; max `|sum(scores)-1.0|` = `8.94e-08`.
- **Functional Smoke Test Outcomes (20-patch deterministic subset; NOT validated generalization accuracy):**
  - Confusion matrix: `CORAL`->`CORAL`: `10`, `CORAL`->`CORAL_BL`: `0`; `CORAL_BL`->`CORAL_BL`: `8`, `CORAL_BL`->`CORAL`: `2` (`MAI-B4005_2019_01_20316` at `0.533` CORAL, `MAI-B4036_2019_05_27786` at `0.688` CORAL).
  - Sample accuracy `0.90` (18/20); `CORAL` recall `1.00` (10/10); `CORAL_BL` recall `0.80` (8/10); `reviewRequired` (`<0.70`) flagged `4/20` (catching both misclassifications).

### 6. Optional Segmentation Smoke Test (M3)
- **Command (exit 0):** `HF_HOME="$PWD/models/hf-cache" /usr/bin/time -v .venv/bin/python experiments/segment_smoke.py --revision c4bf10da31d01e6d628da7febec9dc52f8c708e4 --image artifacts/samples/coralscapes_demo_site23.png --out artifacts/segmentation --hard-coral-id 4 --hard-coral-id 6 --hard-coral-id 16 --hard-coral-id 17 --hard-coral-id 19 --hard-coral-id 22 --hard-coral-id 25 --hard-coral-id 27 --hard-coral-id 28 --hard-coral-id 31 --hard-coral-id 33 --hard-coral-id 34 --hard-coral-id 36`
- **Measured Metrics (`2048×1024` input):** `loadMs=30,403.84 ms`, `elapsedMs=15,219.07 ms` (15.22s), Peak RSS **`5,844,220 KiB` (~5.57 GiB)**, `visibleHardCoralFraction=0.0898`. Note high RAM due to `do_resize: false` in M3 preprocessor.

## Phase 2 Execution Log (2026-12-05 UTC)

### 1. Licensing, Environment & Database Migration
- Added root `LICENSE` (GNU AGPL-3.0) and `NOTICE` (NOAA PIFSC ESD ViT M1, NOAA CRW Virtual Stations, and Corresponding Source offer). Updated `.env.example` with pinned `HEALTH_MODEL_REVISION=678da240bd46d5a00d5d0f26cd5e4e129685ca71` and P0 settings.
- Added `compose.yaml` (`postgres:16-alpine`, `pgdata` named volume, `pg_isready` healthcheck, `127.0.0.1:5432:5432`).
- Installed `backend/requirements.txt` into `.venv` and verified `.venv/bin/python -m pip check` -> `No broken requirements found.` (exit 0).
- Ran `docker compose up -d db` and `cd backend && ../.venv/bin/alembic upgrade head` (exit 0) -> created all 8 schema tables (`regions`, `artifacts`, `climate_snapshots`, `climate_rows`, `uploads`, `model_versions`, `surveys`, `analysis_results`) and seeded the 3 allowlisted regions (`lakshadweep`, `gulf_of_kutch`, `gulf_of_mannar`).

### 2. Backend Tests & OpenAPI Export
- Exported `docs/openapi.json` via `.venv/bin/python scripts/export_openapi.py` (exit 0; 10 paths under `/api/v1`, `camelCase` envelopes, `ClimateRow` `snake_case` metric fields, `{error: {code, message, field, requestId}}`).
- `.venv/bin/python -m unittest discover -s tests -v`: **7/7 passed** (exit 0).
- `cd backend && ../.venv/bin/pytest -v`: **10/10 passed** in `4.92s` (exit 0), covering degraded non-fatal startup, EXIF orientation + stripping, upload bounds (`413`/`415`/`422`), ROI pixel math, P1 `503` stubs, NOAA `First Valid DHW/BAA Date` (`YYYY DD MM`) + sentinel-to-`null` + `as_of` boundaries + `0..7` alert labels, real offline M1 inference on D1 samples, idempotency replay (`200`) / conflict (`409`), and pinned climate snapshot immutability.

### 3. Live PostgreSQL + Uvicorn + NOAA + Restart Persistence & Backup/Restore Smoke
- Started `uvicorn app.main:app --host 127.0.0.1 --port 8000` with `MODEL_OFFLINE=true` against PostgreSQL 16:
  - `GET /api/v1/health`: `200 OK`, `status="ok"`, `db.status="ok"`, `model.status="ready"`, `noaaCache.regionsCached=3`.
  - Live `POST /api/v1/regions/{lakshadweep,gulf_of_kutch,gulf_of_mannar}/refresh`: all 3 succeeded (`observationDate="2026-12-03"`, `status="live"`, `Bleaching Watch` / `No Stress`).
  - Uploaded real D1 `CORAL_BL` sample (`POST /api/v1/uploads` -> `201`) and created survey (`POST /api/v1/surveys` -> `201`, `id=f18f036a-b199-4dd2-9d96-b50005de733c`, `status="complete"`, `pairingStatus="unpaired"`, `CORAL_BL: 0.797629`).
  - Restarted both `uvicorn` and `docker compose restart db`, then verified `GET /api/v1/surveys/f18f036a-b199-4dd2-9d96-b50005de733c` returned identical ID, scores, elapsedMs, climate snapshot hash, and `GET /api/v1/artifacts/...` returned `200` with `X-Content-Type-Options: nosniff`.
  - Verified `./scripts/backup_restore.sh backup` and `restore` with SHA-256 verification and `45,936` climate rows restored (exit 0).

## Phase 3 Execution Log (2026-12-05 UTC)

### 1. Frontend Stack & Design Tokens
- Scaffolded `frontend/` (`package.json`, `package-lock.json`, `tsconfig.json`, `vite.config.ts`, `tailwind.config.ts`, `postcss.config.js`, `index.html`, `src/**`) with pinned dependencies (`react@18.3.1`, `react-router-dom@7.1.5`, `lucide-react@0.475.0`, `leaflet@1.9.4`, `recharts@2.15.1`).
- Configured exact `docs/07` marine operations-console tokens (`#F4F7FA`, `#FFFFFF`, `#DCE5EB`, `#102D43`, `#087F83`/`#05686D`, `#172D3B`/`#526879`, `#16734B`, `#A65B13`, `#AD3737`, `#64748B`), `tabular-nums`, `prefers-reduced-motion`, WCAG AA focus rings, and Vite dev proxy `/api` -> `http://127.0.0.1:8000` (with optional `VITE_API_BASE_URL` support).

### 2. Typed API Client, Routes & P0 Guardrails
- Implemented strict OpenAPI-aligned TypeScript client (`src/types/api.ts`, `src/lib/api.ts`) with `AbortController` cancellation, `ErrorEnvelope` parsing (`requestId` + retry button), and `Idempotency-Key` management.
- Built all P0 routes: `/` (`OverviewPage`), `/analysis/new` (`NewSurveyPage` 4-step upload, interactive normalized ROI cropper + server-aligned `floor`/`ceil` canvas preview, `hardCoralConfirmed` gate, real stage status, results & caveats), `/map` (`MapPage` Leaflet map + OSM attribution + accessible station table fallback), `/climate` (`ClimatePage` 30/90/365d SST/Anomaly/DHW charts with `connectNulls={false}`, verified `0..7` alert legend, manual refresh, and external-only NOAA 4-Month Outlook link), `/history` + `/history/:id` (paginated immutable records), and `/about` (prominent AGPL-3.0 Corresponding Source notice, M1 model card/limitations, NOAA 5 km virtual station caveats, no implied NOAA endorsement).

### 3. Typecheck, Unit/Component Tests, Production Build & Live Browser Verification
- `cd frontend && npx tsc --noEmit`: passed (exit 0).
- `cd frontend && npm test` (Vitest + React Testing Library): **5 files, 10/10 tests passed** (exit 0), covering `roiToPixelBox` parity (`src/lib/roi.test.ts`), `parseApiError` (`src/lib/api.test.ts`), `SingleMetricChart` null-gap preservation (`src/components/ClimateCharts.test.tsx`), `NewSurveyPage` hard-coral & model-readiness gates (`src/pages/NewSurveyPage.test.tsx`), and `OverviewPage` empty vs populated classification breakdown (`src/pages/OverviewPage.test.tsx`).
- `cd frontend && npm run build`: passed (`dist/` built in 2.61s, exit 0).
- Live Chromium headless verification against running `uvicorn` (`MODEL_OFFLINE=true`, PostgreSQL 16) + Vite dev server: verified all routes at `1440×900`, `1024×768`, and `390×844` (including mobile drawer) with zero horizontal overflow, zero console errors, zero 4xx/5xx API errors, and full E2E D1 `CORAL` upload -> ROI crop -> `POST /api/v1/surveys` (`Healthy hard coral`, `0.9738` softmax) -> immutable `/history/:id` permalink.
- **Remaining limitations / deferred P1:** P1 features (SegFormer mask UI, PDF export button, external forecast chart, auth routes) remain intentionally omitted until Phase 4 P0 acceptance signoff.

## Phase 4A Execution Log (2026-12-05 UTC)

### 1. Production Static SPA Serving (`SERVE_FRONTEND`)
- Added `SERVE_FRONTEND` (`false` default) and `FRONTEND_DIST_DIR` (`./frontend/dist`) to `backend/app/config.py` and `.env.example`.
- Added SPA static file & catch-all fallback in `backend/app/main.py` when `SERVE_FRONTEND=true`, preserving `/api/*` JSON `ErrorEnvelope` 404s and `/health`, with `resolve().is_relative_to(dist_dir)` path traversal protection.
- Added `scripts/start_local.sh` (starts `db`, waits for `pg_isready`, runs `alembic upgrade head`, builds `frontend/dist` if missing, launches `uvicorn` on `127.0.0.1:8000` with `SERVE_FRONTEND=true`).
- Re-exported `docs/openapi.json` (10 `/api/v1` paths unchanged) and ran `cd backend && ../.venv/bin/pytest -v` -> **19/19 passed** (`17.06s`, exit 0), including `tests/test_spa_serving.py` and `tests/test_p0_acceptance_blackbox.py`.

### 2. Live P0 Verification Against `frontend/dist/` + PostgreSQL 16 + Restart Persistence
- Built production frontend (`cd frontend && npm run build`, exit 0) and served via `SERVE_FRONTEND=true MODEL_OFFLINE=true ../.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000`.
- Verified with headless Google Chrome (`playwright-core`):
  - All routes (`/`, `/analysis/new`, `/map`, `/climate`, `/history`, `/about`) loaded cleanly from `frontend/dist/` with zero console errors, zero unexpected HTTP >=400 responses, and zero horizontal overflow at `1440×900` and `390×844`.
  - Real D1 `CORAL` upload -> ROI confirmation -> M1 classification (`POST /api/v1/surveys`) created survey `184e67a9-847e-4b94-b501-cdc9b3f74879`.
  - Restarted both `uvicorn` and PostgreSQL (`docker compose restart db`), then loaded `http://127.0.0.1:8000/history/184e67a9-847e-4b94-b501-cdc9b3f74879` directly (SPA deep-link fallback + DB persistence): identical ID, scores, and loaded crop/preview `<img>` (`naturalWidth > 0`) verified.
  - Verified `/map` Leaflet container + all 3 allowlisted station rows (`Lakshadweep, India`, `Gulf of Kutch, India`, `Gulf of Mannar`) and `/climate` Recharts SVG + future `as_of=2099-01-01` inline error banner with `requestId`.

### 3. Empirical P1 Feasibility Probes (Read-Only)
- **S11 (M3 SegFormer alongside M1, offline `models/hf-cache`):**
  - Baseline Python+Torch RSS `344.55 MiB` -> after M1 load (`39.5 ms`): `357.18 MiB` -> after M3 load (`42.0 ms`): `367.93 MiB`.
  - Resized `artifacts/samples/coralscapes_demo_site23.png` (`2048×1024`):
    - At `512×256`: `1,379.6 ms` (~1.38s), peak RSS `925.15 MiB`.
    - At `1024×512`: **`3,288.4 ms` (~3.29s)**, peak RSS **`2,016.05 MiB`** (`/usr/bin/time -v` max RSS `2,064,440 KiB`, ~1.97 GiB; <2.5 GiB delta, <20s).
- **S13 (Official NOAA 4-Month Outlook HTTP Probe):**
  - `https://coralreefwatch.noaa.gov/product/outlook/` -> **HTTP 404**; `https://coralreefwatch.noaa.gov/product/vs/gauges/` -> **HTTP 404**.
  - `https://coralreefwatch.noaa.gov/satellite/bleachingoutlook_cfs/index_all.php` -> **HTTP 200** (`Last-Modified: None`, HTML linking weekly CFSv2 v5 Outlook GIF maps e.g. `current_image/090pct/cur_web_cfsv2_outlook-4mon_v5_090pct_45ns.gif` with `HEAD` `200`, `Last-Modified: Tue, 01 Dec 2026 15:04:10 GMT`, `9,230 B`, plus FTP NetCDF directory `ftp://ftp.star.nesdis.noaa.gov/pub/sod/mecb/crw/data/outlook/v5/nc/v1/outlook`).

## Phase 4B-Backend Execution Log (2026-12-05 UTC)

### 1. S11 / T23 — SegFormer Semantic Segmentation (`POST /api/v1/uploads/{id}/segment`)
- Added versioned allowlist `backend/app/data/coralscapes_hard_coral_allowlist.json` (`coralscapes-hard-coral-v1`, 13 reviewed Scleractinian classes from `EPFL-ECEO/coralscapes/id2label.json` SHA `ce6fa7f56460e1a8f683e4d73b2858145cf70020`, explicit exclusion rationale for dead coral/hydrocoral/algae/rubble/fauna).
- Added `ENABLE_SEGMENTATION=true`, `SEGMENTATION_MAX_DIM=1024`, `ENABLE_REPORT_EXPORT=true` to `backend/app/config.py` and `.env.example`.
- Implemented `backend/app/services/segmentation.py` sharing `VisionClassifier.run_exclusive` single-worker semaphore; resizes longest side `<= 1024px` for CPU inference, upsamples to `(H, W)`, saves lossless palette PNG (`kind='seg_mask'`) and translucent RGBA PNG (`kind='seg_overlay'`), extracts connected-component ROI candidates (`>= 64×64` px) with occupancy, and allows `POST /api/v1/surveys` to link verified server `segmentationId` metadata while still cropping strictly from the EXIF-stripped RGB upload.
- Updated `GET /api/v1/health` with optional `segmentation` status.

### 2. S12 / T24 — PDF Report Export (`GET /api/v1/surveys/{id}/report.pdf`)
- Pinned `reportlab>=4.2,<5` (`reportlab==4.5.1`) in `backend/requirements.txt`; `.venv/bin/python -m pip check` passed (0 broken).
- Implemented `backend/app/services/pdf_report.py` generating immutable PDFs strictly from saved `SurveyRecord` + `upload_preview`/`survey_crop` artifacts (no inference rerun, `xml.sax.saxutils.escape` on all dynamic text, AGPL-3.0 + NOAA caveats).

### 3. S13 / T25 — External NOAA 4-Month Outlook (`GET /api/v1/outlook`, `POST /api/v1/outlook/refresh`)
- Implemented `backend/app/services/outlook.py` + `backend/app/api/outlook.py` caching verified metadata at `DATA_DIR/outlook/latest.json` (`live | cached | unavailable`), strict `coralreefwatch.noaa.gov` HTTPS allowlist, `GET` strictly cache-read-only.

### 4. OpenAPI, Pytest & Live PostgreSQL Smoke
- Exported `docs/openapi.json` (`12` paths under `/api/v1`).
- `cd backend && ../.venv/bin/pytest -v`: **21/21 passed** (`25.69s`, exit 0), including `tests/test_p1_features.py` (real offline M3 segmentation, PDF export, outlook cache/refresh) and all P0 tests.
- Live PostgreSQL + Uvicorn (`MODEL_OFFLINE=true`):
  - `POST /api/v1/outlook/refresh`: `live`, `issuedAt=2026-12-01T15:04:10+00:00`, `rawSha256=9d62e8a557d19ebc1c1ee7c684fccb2d13c83080b49278ce40c1a00212a300a0`.
  - `POST /api/v1/uploads/{id}/segment` (`2048×1024` `coralscapes_demo_site23.png`): `4325.25 ms`, `visibleHardCoralFraction=0.112507`, `5` ROI candidates.
  - `POST /api/v1/surveys` (`segmentation_assisted`) -> `GET /api/v1/surveys/{id}/report.pdf`: `200 OK`, `application/pdf`, `1,133,338` bytes (`%PDF-1.4`), `X-Content-Type-Options: nosniff`.

## Phase 4B-Frontend Execution Log (2026-12-05 UTC)

### 1. S11 / S12 / S13 Frontend Integration
- **API & Types (`src/types/api.ts`, `src/lib/api.ts`):** Added `SegmentationHealth`, `SegmentationResponse`, `RoiCandidate`, `OutlookResponse`, `segmentUpload`, `getOutlook`, `refreshOutlook`, and `downloadSurveyReportPdf` (with `ErrorEnvelope` `requestId` handling).
- **S11 / T23 (`NewSurveyPage.tsx`, `RoiCropEditor.tsx`, `SurveyResultView.tsx`):** Added optional `"Run experimental segmentation (SegFormer)"` control in Step 2 (gated by `health.segmentation.status === 'ready'`), busy indicator, original vs overlay preview toggle, `visibleHardCoralFraction` labelled `"Visible image pixel fraction (not reef-wide coverage)"`, Coralscapes allowlist legend, clickable ROI candidate chips (`roiMethod = 'segmentation_assisted'`) with manual override fallback and mandatory `hardCoralConfirmed` gate, plus Step 4 / `/history/:id` segmentation summary.
- **S12 / T24 (`SurveyResultView.tsx`):** Added `"Export PDF report"` button on Step 4 and `/history/:id` with loading state and inline `ErrorAlert`.
- **S13 / T25 (`ClimatePage.tsx`, `AboutPage.tsx`):** Added `"Official External NOAA 4-Month Outlook (CFSv2 v5)"` card (`GET /api/v1/outlook` + `"Refresh outlook"` `POST /api/v1/outlook/refresh`) with explicit non-LSTM external provenance disclaimer; updated `/about` with M3 SegFormer + 13-class Coralscapes allowlist provenance and Semester II deferral note for S14/S15.

### 2. Typecheck, Tests, Production Build & Live Chromium Verification
- `cd frontend && npx tsc --noEmit`: passed (exit 0).
- `cd frontend && npm test`: **7 files, 13/13 tests passed** (exit 0), adding unit/component coverage for S11 SegFormer workflow (`NewSurveyPage.test.tsx`), S12 PDF error/summary (`SurveyResultView.test.tsx`), and S13 NOAA outlook card (`ClimatePage.test.tsx`).
- `cd frontend && npm run build`: passed (`dist/` built in 2.77s, exit 0).
- Live Chromium headless verification against `SERVE_FRONTEND=true MODEL_OFFLINE=true ENABLE_SEGMENTATION=true ENABLE_REPORT_EXPORT=true uvicorn` (`http://127.0.0.1:8000`):
  - `/analysis/new`: uploaded `coralscapes_demo_site23.png` (`2048×1024`), ran SegFormer (`11.25%` visible pixel fraction, overlay toggle, `roi-1` candidate selection), confirmed hard coral, and saved `segmentation_assisted` survey `115e24ba-6d4c-471f-a4e4-929455e11957`.
  - `/history/115e24ba-6d4c-471f-a4e4-929455e11957`: `"Export PDF report"` returned `200 OK` `application/pdf` (`reefguard-survey-115e24ba.pdf`, `1,132,748` bytes, `%PDF-`).
  - `/climate` & `/about`: verified live/cached NOAA 4-Month Outlook card and M3 provenance; verified `1440×900` & `390×844` across all 6 routes with zero console errors, zero unexpected HTTP ≥400 responses, and zero horizontal overflow.

## Phase 5 Handover & Final Acceptance Verification (2026-12-05T16:11Z)

### 1. Final Gate 1 & Gate 2 Tree Verification Commands (All Exit 0)
- **Secrecy & Git Hygiene (`T21`) & Provenance (`T22`):** `git ls-files | grep -E '\.(env|pt|pth|onnx|safetensors|sqlite3)$|references/original-project-documents|\.agents/'` -> **0 sensitive files tracked**; `.gitignore` explicitly excludes `.agents/`; `NOTICE` §3 updated for active P1 `M3`/`D2`/`S13` (`D1` smoke-test/reference only); `docs/PROVENANCE.md` deduplicated for S13 Outlook.
- **Automated Test Suites & Build on Final Tree:**
  - `.venv/bin/python -m unittest discover -s tests -v`: **7/7 passed** (exit 0).
  - `(cd backend && ../.venv/bin/pytest -v)`: **26/26 passed** (exit 0, `50.51s`), including `test_adversarial_regressions.py` (`\x00` NUL byte rejection across schema/headers/filters/regions) and `test_milestone_repairs.py` (immutable `climate_evidence`, `ensure_model_version_row` savepoint/flush, PDF `0.0 ms` formatting).
  - `(cd frontend && npx tsc --noEmit && npm test && npm run build)`: `tsc --noEmit` (**0 errors**), **8 files / 20/20 Vitest tests passed** (exit 0, `3.62s`), `npm run build` (`dist/` built in `6.69s`).
  - `100,000`-step `clampRoiBox()` grid sweep: **`0` overflows** (`x + w <= 1.0`, `y + h <= 1.0`).
- **Live Single-Origin Full-Stack E2E, PDF Export & Restart Persistence (`SERVE_FRONTEND=true MODEL_OFFLINE=true ENABLE_SEGMENTATION=true ENABLE_REPORT_EXPORT=true`):**
  - `GET /api/v1/health`: `200 OK`, `status="ok"`, `db.status="ok"`, `model.status="ready"`, `segmentation.status="ready"`, `noaaCache.regionsCached=3`.
  - `GET /api/v1/regions`: all 3 allowlisted stations `status="cached"`, `latestObservationDate="2026-12-03"`.
  - `GET /api/v1/outlook`: `status="cached"`, `issuedAt="2026-12-01T15:04:10+00:00"`, `rawSha256="9d62e8a557d19ebc..."`.
  - `GET /`: `200 OK` (`text/html`, `<title>ReefGuard AI — Marine Decision-Support Console</title>`).
  - Chromium E2E across all 6 routes (`/`, `/analysis/new`, `/map`, `/climate`, `/history`, `/about`) at `1440×900` & `390×844` + live survey `220e8d42-b260-4280-bbb5-fd6fcf871a78` + PDF export + PostgreSQL restart persistence verified cleanly.
- **Backup Verification (`./scripts/backup_restore.sh backup`):** `db.sql: OK`, `artifacts.tar.gz: OK` (`42` SHA-256 entries across `uploads/`, `crops/`, `noaa/`, `seg/`, `outlook/`).

### 2. Release Acceptance Matrix (`T01`–`T27`, Target Machine `2026-12-05`)

| Test ID | Priority | Status | Timestamp (UTC) | Evidence / Command / Observed Result |
|---|---|---|---|---|
| **T01 startup** | P0 | **passed** | 2026-12-05T09:53Z | `docker compose up -d db`, `alembic upgrade head`, `uvicorn app.main:app` (`SERVE_FRONTEND=true`, `MODEL_OFFLINE=true`); `/api/v1/health` `200 OK` (`db ok`, `model ready`, `segmentation ready`); `test_t01_t20_startup_degraded_missing_or_corrupt_model_cache` passed. |
| **T02 valid upload** | P0 | **passed** | 2026-12-05T09:53Z | `test_t02_valid_upload_exif_orientation_and_gps_stripping` & `test_valid_jpeg_exif_orientation_and_strip` passed (`160×100` EXIF Orientation=6 -> `100×160` PNG, GPS/EXIF stripped, SHA-256 recorded). |
| **T03 invalid upload** | P0 | **passed** | 2026-12-05T09:53Z | `test_t03_invalid_upload_rejection_and_artifact_safety` & `test_invalid_uploads_rejected_with_error_envelope` passed (`415` fake `.jpg`/APNG, `400` corrupt PNG, `413` >10 MiB / >16 MP, `422` <64px, traversal ignored). |
| **T04 ROI** | P0 | **passed** | 2026-12-05T09:53Z | `test_t04_normalized_roi_bounds_and_pixel_parity` & frontend `src/lib/roi.test.ts` (3/3) passed (`floor`/`ceil` parity + `422` on negative/zero/OOB/`<64×64`). |
| **T05 model loading** | P0 | **passed** | 2026-12-05T09:53Z | Pinned M1 SHA `678da240bd46d5a00d5d0f26cd5e4e129685ca71`, `model.safetensors`, `trust_remote_code=False`, `id2label` checked (`test_t05_t06_t07_t08...` passed). |
| **T06 real inference** | P0 | **passed** | 2026-12-05T09:53Z | Real D1 `CORAL` & `CORAL_BL` patches classified via `/api/v1/surveys`; finite scores summing to ~1.0 (`|sum-1| <= 8.94e-8`), `artifacts/health-offline.json`, `test_t05_t06_t07_t08...` & `test_real_m1_survey_flow...` passed. |
| **T07 review** | P0 | **passed** | 2026-12-05T09:53Z | `<0.70` threshold triggers `reviewRequired=true`; `hardCoralConfirmed=false` rejected `422`; frontend `NewSurveyPage.test.tsx` & backend `test_t05_t06_t07_t08...` passed. |
| **T08 repeat** | P0 | **passed** | 2026-12-05T09:53Z | Repeat inference determinism: max delta `0.0`, warm CPU mean `191.17 ms` (`135–152 ms` steady state), `artifacts/health-offline.json`, `test_t05_t06_t07_t08...` passed. |
| **T09 NOAA live** | P0 | **passed** | 2026-12-05T09:23Z | Live `POST /api/v1/regions/{lakshadweep,gulf_of_kutch,gulf_of_mannar}/refresh` returned `200`, `15,312` rows (`1985-01-01`..`2026-12-03`), verified coords & `rawSha256`. |
| **T10 schema drift** | P0 | **passed** | 2026-12-05T09:53Z | `tests/test_noaa_station.py` (7/7), `backend/tests/test_climate_service.py` (4/4), `test_t10_t11_t12_t13...` passed (schema drift fails closed, sentinels->`null`, prior cache retained). |
| **T11 NOAA offline** | P0 | **passed** | 2026-12-05T09:53Z | Offline `GET /api/v1/regions` & `GET /api/v1/regions/{id}/climate` return `cached` / `cached_stale` (`>6h`) with unchanged observation date (`2026-12-03`). |
| **T12 NOAA no cache** | P0 | **passed** | 2026-12-05T09:53Z | Fresh uncached DB returns `status="unavailable"`, `latest: null`, `rows: []` (`test_t10_t11_t12_t13...` & `test_regions_seeded_with_unavailable_status` passed). |
| **T13 date logic** | P0 | **passed** | 2026-12-05T09:53Z | Historical `as_of` stops at `<= as_of` without future leakage; `as_of > today_utc` rejected `422 FUTURE_DATE_NOT_ALLOWED`; verified in `pytest` & Playwright `/climate`. |
| **T14 provenance** | P0 | **passed** | 2026-12-05T09:53Z | Unknown `imageOrigin` remains `pairingStatus="unpaired"` even if `pairingConfirmed=true`; known+confirmed=`"paired"` (`test_t14_t15_t16...` passed). |
| **T15 persistence** | P0 | **passed** | 2026-12-05T09:53Z | Verified across `uvicorn` + `docker compose restart db` (`184e67a9-847e-4b94-b501-cdc9b3f74879`, `115e24ba-6d4c-471f-a4e4-929455e11957`) + `test_t14_t15_t16...`; pinned snapshot immutable. |
| **T16 partial** | P0 | **passed** | 2026-12-05T09:53Z | Uncached region + valid M1 classification saves `status="partial"`, `pairingStatus="climate_unavailable"`, `climate.status="unavailable"` (`test_t14_t15_t16...` passed). |
| **T17 map** | P0 | **passed** | 2026-12-05T09:38Z | Playwright `/map` verified `.leaflet-container`, all 3 NOAA header coordinates, OSM attribution, and accessible station table fallback. |
| **T18 charts** | P0 | **passed** | 2026-12-05T09:53Z | Frontend `ClimateCharts.test.tsx` (`connectNulls={false}` & accessible table preserving `null` gaps) + Playwright `/climate` SVG rendering verified. |
| **T19 responsive** | P0 | **passed** | 2026-12-05T09:50Z | Headless Chromium verified `1440×900`, `1024×768`, and `390×844` (with mobile drawer) across all 6 routes with zero horizontal overflow and zero console errors. |
| **T20 errors** | P0 | **passed** | 2026-12-05T09:53Z | `{error: {code, message, field, requestId}}` verified across `400`/`404`/`409`/`413`/`415`/`422`/`503`, `api.test.ts`, and Playwright `/climate` `as_of=2099-01-01`. |
| **T21 secrecy** | P0 | **passed** | 2026-12-05T09:53Z | `git ls-files` & `git status --short`: 0 secrets, `.env`, weights, raw uploads, datasets, `.agents/`, or `references/original-project-documents/` tracked. |
| **T22 source review** | P0 | **passed** | 2026-12-05T09:53Z | `LICENSE` (AGPL-3.0), `NOTICE`, `docs/PROVENANCE.md`, `README.md`, and `/about` route document pinned revisions, licenses, and AGPL-3.0 Section 13 offer. |
| **T23 segmentation** | P1 | **passed** | 2026-12-05T09:53Z | `test_s11_segmentation_and_s12_pdf_export_end_to_end`, `NewSurveyPage.test.tsx`, and live Chromium E2E (`coralscapes_demo_site23.png`, `11.25%` visible pixel fraction, `coralscapes-hard-coral-v1`). |
| **T24 PDF** | P1 | **passed** | 2026-12-05T09:53Z | `test_s11_segmentation_and_s12_pdf_export_end_to_end`, `SurveyResultView.test.tsx`, and live `/history/115e24ba...` PDF download (`1,132,748` B `%PDF-1.4`, no rerun). |
| **T25 outlook** | P1 | **passed** | 2026-12-05T09:53Z | `test_s13_outlook_offline_cache_refresh_and_fail_closed`, `ClimatePage.test.tsx`, and live `/api/v1/outlook/refresh` (`issuedAt=2026-12-01T15:04:10+00:00`, external CFSv2 v5 disclaimer). |
| **T26 auth** | P1 | **deferred** | — | Deferred to Semester II; prototype binds strictly to `127.0.0.1` for single-user local execution. |
| **T27 XAI** | P1 | **deferred** | — | Deferred to Semester II; no decorative heatmaps or unvalidated Grad-CAM included. |

## Decisions and deviations
- 2026-12-05 (Phase 1): Confirmed `M1` (`NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1`, SHA `678da240bd46d5a00d5d0f26cd5e4e129685ca71`) meets runtime/memory/determinism criteria (`~0.14–0.19s` warm, `~722 MiB` RSS) and supports synchronous `201` `POST /api/v1/surveys`. Awaiting stakeholder Gate 1 confirmation of AGPL-3.0 compliance (full source + AGPL-3.0 notices/UI offer) before Phase 2.
- 2026-12-05 (Phase 2): Applied Phase 1 Gate Option A (AGPL-3.0 root `LICENSE` + `NOTICE`) and synchronous `201` `POST /api/v1/surveys` under `asyncio.Semaphore(1)` + 1-worker `ThreadPoolExecutor` (`429` if busy).
- 2026-12-05 (Phase 1): Documented `NOAA CRW v3.1` 0–7 alert code mapping (`0..6` observed in `gulf_of_kutch.txt`) and `First Valid DHW/BAA Date` (`YYYY DD MM`) header convention for Phase 2 backend parser.
- 2026-12-05 (Phase 1): Identified M3 `config.json` `id2label` limitation (`0..39` integers only) and `5.57 GiB` peak RSS at `2048×1024`; if S11 is included in P1, backend must use pinned `EPFL-ECEO/coralscapes/id2label.json` + input dimension cap (`<=1024px`) / on-demand memory guard.

## Contributors and acknowledgement
- Record actual contributions and permitted third-party source/model reuse. Do not invent training, results, dates or contribution history.
- Third-party resources documented in `docs/PROVENANCE.md` (NOAA PIFSC ESD ViT M1 & Dataset D1, NOAA Coral Reef Watch Virtual Stations, EPFL ECEO Coralscapes / SegFormer M3).

## Independent Final Engineering Audit (2026-12-06 v0.2.1-semester1 Release Finalization)
- **Result:** **PASS** (0 release-blocking bugs found). Full deliverables saved in `audit/` and `handover/`:
  - `audit/FINAL-AUDIT.md`, `audit/ACCEPTANCE-MATRIX.md`, `audit/TEST-RESULTS.md`, `audit/KNOWN-LIMITATIONS.md`
  - `audit/MODEL-EVALUATION.json` & `audit/MODEL-EVALUATION.md` (`18/20` = `0.9000` sample accuracy; `CORAL` P `0.8333` / R `1.0000` / F1 `0.9091`; `CORAL_BL` P `1.0000` / R `0.8000` / F1 `0.8889`; Macro F1 `0.8990`; latency `min 136.92 ms`, `median 159.86 ms`, `P95 731.07 ms`, `max 860.70 ms`; real non-coral crops `0.7649` water / `0.8055` rubble -> `CORAL` without review flag, proving `hardCoralConfirmed=true` is mandatory)
  - `audit/sample-report.pdf` (`899,704` bytes from genuine `evidence-v2` survey `d4a06557-966f-428d-a18a-ff7b1da64bc6` using licensed `Wide Reef Transect Scene`, `provenance="unknown"`)
  - `audit/screenshots/01-dashboard.png` .. `11-mobile-history.png` (headless `google-chrome` CDP with explicit stage assertions, `MAP_MARKER_COUNT=3`, `OUTLOOK_IMG` `naturalWidth=450`, `0` console/JS/HTTP errors, `MOBILE_OVERFLOW=false`)
  - `handover/` (`START-HERE.md`, `DEMO-GUIDE.md`, `PROJECT-EXPLANATION.md`, `SEMESTER-1-VS-SEMESTER-2.md`, `VIVA-QUESTIONS.md`, `TROUBLESHOOTING.md`, `RELEASE-NOTES.md`, `CONTRIBUTIONS.md`)
- **Final Regression Verification:**
  - `.venv/bin/python -m pip check` (`0` broken), `.venv/bin/python -m unittest discover -s tests -v` (`8/8` pass), `(cd backend && ../.venv/bin/pytest -v)` (`31/31` pass), `(cd frontend && npx tsc --noEmit && npm test && npm run build)` (`0` TS errors, `20/20` Vitest pass, `dist/` built), OpenAPI parity (`MATCH: True`, `12` paths), isolated DB backup/restore (`11` surveys, `45,936` climate rows).

## Impeccable Frontend Audit & Refinement (2026-12-07 on `github-main`)
- **Baseline Impeccable Audit Health Score:** **`10/20`** (`2/4` across Accessibility, Performance, Theming, Responsive Design, Implementation Integrity; `1,016.42 kB` single JS chunk with Vite size warning).
- **Post-Fix Impeccable Audit Health Score:** **`17/20`** (**Good**):
  - **Accessibility (`4/4`):** Added `Escape`-key mobile drawer close, `>= 44×44` mobile header touch targets, `24×24` ROI resize handle, keyboard arrow-key ROI nudging (`tabIndex={0}` + `Shift+Arrow`), accessible slider label, and non-destructive `prefers-reduced-motion` (`transition-duration: 120ms`).
  - **Performance (`4/4`):** Implemented route-level `React.lazy` + `Suspense` code splitting in `frontend/src/App.tsx`, cutting the main entry JS chunk from **`1,016.42 kB`** down to **`226.02 kB`** (`70.58 kB` gzipped) with **zero Vite chunk-size warnings**.
  - **Theming (`3/4`):** Centralized CSS custom properties (`--rg-bg`, `--rg-surface`, `--rg-ink`, `--rg-muted`, `--rg-border`, `--rg-accent`, `--rg-accent-hover`, `--rg-sidebar`, `--rg-sidebar-ink`) and browser-surface styling (`::selection`, `caret-color`, `scrollbar-color`, `text-underline-offset`) in `frontend/src/index.css`.
  - **Responsive Design (`3/4`):** Added `touch-action: none` (`touch-none`), `onLostPointerCapture`, and window `blur` drag cleanup in `RoiCropEditor.tsx`, responsive header wrapping in `Layout.tsx`, and `min-h-[44px]` auth form controls in `LoginPage.tsx` and `RegisterPage.tsx`.
  - **Implementation Integrity (`3/4`):** Removed duplicate border+shadow elevation on `DetectionOverlayPanel.tsx`, `Sam2PromptPanel.tsx`, `LoginPage.tsx`, and `RegisterPage.tsx` while preserving all `evidence-v2`, `hardCoralConfirmed`, and gated-model disclosures.
- **Verification:** `tsc --noEmit` (`0` errors), `vitest` (`43/43` pass), `vite build` (`2.62s`, `0` warnings), `impeccable detect --json --changed` (`[]`), and `backend/tests/test_spa_serving.py` (`1/1` pass).

## Survey report readability update (2026-12-10)
- Updated `backend/app/services/pdf_report.py` so every newly exported PDF begins with a plain-language summary of the image result, regional NOAA context, whether the two sources can be compared, and suggested follow-up. Model scores are called scores rather than probabilities; image masks and NOAA regional indicators are explained in everyday terms. Technical provenance remains in the detailed record and page footer.
- Rendered a separate three-page example from saved survey `d8deb4d9-f320-4fbd-b246-7203b6ea3f83`, including its stored images and attribution map: `/home/rushi/Downloads/reefguard-survey-d8deb4d9-explained.pdf`. Original PDF and persisted survey were left unchanged; no inference was rerun.
- Visual inspection confirmed summary/detail page flow and source footer. Automated tests were not run for this copy change.

## Client Windows GitHub setup guide (2026-12-10)
- Added standalone `CLIENT-WINDOWS-SETUP.md` for a clean GitHub checkout on Windows, including the v0.4.0 YOLO model bundle, SHA-256 verification, local configuration, dependency installation, database setup, launch, and live detector readiness checks.
- Documented limits for first-run Hugging Face downloads, empty NOAA cache, optional Copernicus credentials, and generated `artifacts/` required by some research/evaluation panels.
- The setup was not run on a clean Windows computer; this guide is an install path, not a verified Windows acceptance result.
