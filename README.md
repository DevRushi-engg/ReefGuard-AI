# ReefGuard AI — Semester I Marine Decision-Support Prototype

**Version:** `0.1.0` · **License:** GNU Affero General Public License v3.0 (`LICENSE`, see `NOTICE`)  
**Scope:** Reproducible local single-user modular monolith (`FastAPI + PostgreSQL 16 + React/Vite/TypeScript`) combining local binary hard-coral patch classification (`M1` ViT), optional P1 semantic segmentation (`M3` SegFormer), and regional NOAA Coral Reef Watch (CRW) virtual station environmental indicators.

> **Experimental Academic Prototype Disclaimer:** ReefGuard AI is an educational Semester I decision-support prototype, **not** an official NOAA / U.S. Department of Commerce product and **not** a validated ecological diagnosis service.

---

## 1. Prerequisites & Clean-Checkout Setup

Verified on Linux `6.2.0-39-generic` (`x86_64`), Python `3.11.4`, Node `v22.14.0` (`npm 10.9.2`), Docker `25.0.2` (Docker Compose), CPU-only (`12th Gen Intel Core i5-12500H`, 15 GiB RAM).

### 1.1 Environment & Dependencies
```bash
# 1. Copy environment template (never commit .env)
cp .env.example .env

# 2. Bootstrap Python 3.11 .venv with CPU PyTorch + vision packages
bash scripts/bootstrap_env.sh

# 3. Install backend API, DB, and PDF dependencies
.venv/bin/python -m pip install -r backend/requirements.txt
.venv/bin/python -m pip check

# 4. Build frontend production bundle
cd frontend
npm ci
npx tsc --noEmit
npm test
npm run build
cd ..
```

### 1.2 Database, Migrations & Local Production Startup
```bash
# Start PostgreSQL 16 (bound to 127.0.0.1:5432, named volume pgdata)
docker compose up -d db

# Apply schema migrations & seed the 3 allowlisted NOAA regions
(cd backend && ../.venv/bin/alembic upgrade head)

# Single-command local startup (starts DB, migrates, serves frontend/dist/ via FastAPI on 127.0.0.1:8000)
./scripts/start_local.sh
```
For split-port development, run `(cd backend && ../.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000)` and `(cd frontend && npm run dev)` (`http://localhost:5173` proxies `/api` to `127.0.0.1:8000`).

See [`docs/DEPLOY.md`](docs/DEPLOY.md) for offline startup, NOAA cache management, and backup/restore runbooks.

---

## 2. Offline Mode, NOAA Cache & Backup/Restore

- **Offline Model Execution:** Once Hugging Face weights are cached under `HF_HOME=./models/hf-cache`, set `MODEL_OFFLINE=true` (`HF_HUB_OFFLINE=1` is exported automatically by `backend/app/config.py` before importing `transformers`/`huggingface_hub`).
- **NOAA Cache Behavior:**
  - `GET /api/v1/regions/{id}/climate` and `GET /api/v1/outlook` are **strictly cache-read-only** and never trigger outbound HTTP requests.
  - `POST /api/v1/regions/{id}/refresh` and `POST /api/v1/outlook/refresh` fetch allowlisted `coralreefwatch.noaa.gov` HTTPS endpoints (6-hour TTL for `cached` vs `cached_stale`; `delayed=true` if latest observation age > 3 days). If network fails, prior verified snapshots remain intact; if no snapshot exists, status is `unavailable` with `null` observations.
- **Backup & Restore (PostgreSQL + Artifacts):**
  - Never run `docker compose down -v` in handover or production, as `-v` deletes the `pgdata` volume.
  - Backup: `./scripts/backup_restore.sh backup [backup_dir]`
  - Restore: `./scripts/backup_restore.sh restore <backup_dir>`

---

## 3. Verified Model, Dataset & Environmental Manifest

| Asset | Identifier / Source | Pinned SHA / Version | Weight / Artifact SHA-256 | License |
|---|---|---|---|---|
| **M1** Health Classifier | [`NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1`](https://huggingface.co/NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1) | `678da240bd46d5a00d5d0f26cd5e4e129685ca71` | `model.safetensors`: `a0f055483ce001e14a031812e841e256cad5dac40dd1a21b7872d4b7cdc8d433` | `AGPL-3.0` |
| **M3** Segmentation (P1) | [`EPFL-ECEO/segformer-b2-finetuned-coralscapes-1024-1024`](https://huggingface.co/EPFL-ECEO/segformer-b2-finetuned-coralscapes-1024-1024) | `c4bf10da31d01e6d628da7febec9dc52f8c708e4` | `model.safetensors`: `853d082141c43113cafe81b90aeb9c730a6f3f7c017293efb628f5e3a7ddebe4` | `Apache-2.0` |
| **D1** Smoke Patches | [`NMFS-OSI/NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset`](https://huggingface.co/datasets/NMFS-OSI/NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset) | `8175d66ef0346795ace415b8b3950ee612ae1463` | 20 deterministic `test/` patches (`artifacts/samples/manifest.csv`) | Public Domain (`NOAA Open Data`) |
| **D2** Coralscapes Taxonomy | [`EPFL-ECEO/coralscapes`](https://huggingface.co/datasets/EPFL-ECEO/coralscapes) (`id2label.json`) | `ce6fa7f56460e1a8f683e4d73b2858145cf70020` | Allowlist: `backend/app/data/coralscapes_hard_coral_allowlist.json` (`coralscapes-hard-coral-v1`) | `Apache-2.0` |
| **NOAA CRW Virtual Stations** | `lakshadweep`, `gulf_of_kutch`, `gulf_of_mannar` (`.txt`) | CRW v3.1 (`noaa-crw-v1`) | Snapshot SHAs recorded in `docs/PROVENANCE.md` §5 | U.S. Gov / NOAA Open Data |
| **NOAA 4-Month Outlook** | [`coralreefwatch.noaa.gov/.../index_all.php`](https://coralreefwatch.noaa.gov/satellite/bleachingoutlook_cfs/index_all.php) (90% CFSv2 GIF) | CFSv2 v5 (`0.5°`) | `9d62e8a557d19ebc1c1ee7c684fccb2d13c83080b49278ce40c1a00212a300a0` (2026-12-01) | U.S. Gov / NOAA Open Data |

### AGPL-3.0 Section 13 Compliance Notice
Because **M1** (`NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1`) is distributed under **AGPL-3.0**, this application is distributed under **GNU AGPL-3.0** (`LICENSE`) with full third-party attribution and disclaimers in `NOTICE` and `/about`. Any network deployment allowing remote users to interact with M1 inference must provide prominent access to the full Corresponding Source under AGPL-3.0 Section 13.

---

## 4. Implemented Scope vs Deferred Work & Scientific Limitations

### Implemented in Semester I Prototype
- **Core P0 Workflow:** EXIF-oriented & EXIF-stripped JPEG/PNG upload (`<= 10 MiB`, `<= 16 MP`), deterministic normalized `[0,1]` ROI cropping (`>= 64×64` px) with mandatory `hardCoralConfirmed` user confirmation, synchronous local M1 ViT inference (`~0.14–0.19s` warm CPU), `evidence-v1` rule-based synthesis, idempotent PostgreSQL persistence (`Idempotency-Key`), pinned historical NOAA snapshots (`climate_snapshot_id` + `as_of`), interactive Leaflet virtual station map + accessible table fallback, Recharts climate monitor (`30/90/365` days, null gaps preserved, CRW v3.1 `0–7` alert legend), and paginated immutable survey history.
- **Included P1 Modules:**
  - **S11 / T23:** SegFormer (`M3`) semantic segmentation (`POST /api/v1/uploads/{id}/segment`, `SEGMENTATION_MAX_DIM=1024`, ~`3.3–4.3s` CPU, ~`1.97 GiB` peak RSS) with reviewed 13-class Scleractinian allowlist, lossless palette mask + translucent RGBA overlay, `visibleHardCoralFraction`, and connected-component ROI candidates.
  - **S12 / T24:** ReportLab PDF export (`GET /api/v1/surveys/{id}/report.pdf`) rendered strictly from saved immutable survey records.
  - **S13 / T25:** External NOAA CRW 4-Month CFSv2 v5 Outlook cache/refresh (`GET /api/v1/outlook`, `POST /api/v1/outlook/refresh`).

### Deferred to Semester II
- **S14 / T26:** Multi-user authentication, RBAC, and server-side ownership isolation (single-user `127.0.0.1` binding only in Semester I).
- **S15 / T27:** Transformer-compatible XAI attention attribution.
- Fine-tuned coral detection (`YOLO11`), promptable segmentation (`SAM2`), genus/species taxonomy, 4-class disease/dead coral classification, and custom regional LSTM/XGBoost forecasting.

### Truthfulness & Scientific Limitations
- **Not Validated Generalization Accuracy:** The Phase 1 20-patch D1 smoke test (`18/20`, `CORAL` recall `10/10`, `CORAL_BL` recall `8/10`) is a functional sanity check only; M1 was trained primarily on Hawaiian Archipelago surveys (2014–2019), and transfer to Indian reefs is unvalidated. **Do not** cite the historical academic proposal's `"87%"` claim as a verified result.
- **Closed-Set Hard-Coral Assumption:** M1 classifies `CORAL` vs `CORAL_BL` only and cannot reliably reject fish, sand, algae, or dead coral if the user falsely confirms an ROI. Softmax probabilities are **not** calibrated ecological certainty (`< 0.70` triggers `reviewRequired=true`).
- **Regional Satellite Indicators:** NOAA Virtual Stations represent 5 km satellite polygon metrics, not in-situ colony loggers. Unknown `imageOrigin` remains `unpaired`; no fused reef health score is computed.

---

## 5. 5-Minute Department Review Demo Script

1. **System Readiness & Provenance (`/about`, `/api/v1/health`):** Point out local CPU inference (`M1` ViT + `M3` SegFormer), AGPL-3.0 Corresponding Source notice, and pinned SHAs.
2. **Reef Station Map (`/map`):** Click **Lakshadweep**, **Gulf of Kutch**, and **Gulf of Mannar** markers; verify exact NOAA header coordinates and the accessible station table fallback.
3. **Climate Monitor (`/climate`):** Show 90-day SST, anomaly, and DHW charts (gaps preserved, CRW v3.1 `0–7` alert scale), test an `as_of` date filter, and highlight the separately attributed **External NOAA 4-Month Outlook (CFSv2 v5)** card.
4. **End-to-End Coral Survey (`/analysis/new`):**
   - Upload a real hard-coral patch or scene (e.g., from local `artifacts/samples/`).
   - Optionally run **SegFormer experimental segmentation** to inspect the translucent overlay, `visibleHardCoralFraction`, and ROI candidates, or draw a manual ROI.
   - Explicitly check **Hard coral patch confirmed**, leave `imageOrigin` as `unknown` (demonstrating `unpaired` provenance separation), and run classification.
   - Review separate visual softmax scores (`reviewRequired` threshold `0.70`), NOAA regional context, `evidence-v1` statements, and click **Export PDF report**.
5. **Persistence & Restart (`/history/:id`):** Refresh the browser or restart the local backend/DB (`./scripts/start_local.sh`) and reopen `/history/:id` to demonstrate identical saved scores, crop image, and pinned NOAA snapshot.

---

## 6. Contributors & Assistance Disclosure

- **Original Academic Proposal:** Preserved locally in `references/original-project-documents/` (excluded from Git to protect student personal contact information).
- **Starter Pack & Engineering Contract:** ReefGuard AI Semester I specification (`docs/01`–`09`, `AGENTS.md`, `experiments/`).
- **Engineering Implementation & Verification:** Built and verified locally on 2026-12-05 using FastAPI, SQLAlchemy 2, Alembic, PostgreSQL 16, React/Vite/TypeScript, Tailwind CSS, Leaflet, Recharts, ReportLab, and Hugging Face Transformers (`PyTorch` CPU) with coding-agent assistance; actual team contributor names and guide signoff should be recorded by the academic team prior to submission.
- **Third-Party Resources:** NOAA PIFSC ESD (`M1`, `D1`), NOAA Coral Reef Watch (`v3.1` Virtual Stations & `CFSv2 v5` Outlook), and EPFL ECEO Coralscapes (`M3`, `D2`).
