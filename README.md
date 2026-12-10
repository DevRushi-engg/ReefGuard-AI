# ReefGuard AI — Marine Coral Reef Decision-Support System

**Version:** `0.4.0` · **License:** GNU Affero General Public License v3.0 (`LICENSE`, see `NOTICE`)  
**Stack:** `FastAPI + PostgreSQL 16 + React / Vite / TypeScript`

> **Experimental Academic Prototype Disclaimer:** ReefGuard AI is an experimental marine decision-support prototype, **not** an official NOAA / U.S. Department of Commerce product and **not** a validated ecological diagnosis service.

---

## 1. Overview & Architecture

ReefGuard AI is a modular monolith combining underwater coral image analysis, explainable AI (XAI), regional satellite & oceanographic monitoring for Indian reef virtual stations (**Lakshadweep**, **Gulf of Kutch**, and **Gulf of Mannar**), and multi-user role-based access control.

- **Backend:** FastAPI, SQLAlchemy 2, Alembic (`0001`–`0004`), PostgreSQL 16, PyTorch (CPU), Hugging Face Transformers, OpenCV, XGBoost, SHAP, ONNX Runtime, Copernicus Marine Toolbox, Argon2id (`pwdlib`/`argon2-cffi`), and ReportLab.
- **Frontend:** React, TypeScript, Vite (route-level `React.lazy` code splitting), Tailwind CSS, Leaflet (interactive station map), and Recharts (climate, Copernicus, and forecast charts).
- **Security & Provenance:** Argon2id authentication, JWT sessions, `researcher` & `administrator` RBAC, login rate limiting, per-user survey/upload/PDF ownership isolation, immutable `evidence-v2` records, and stripped EXIF derivatives.

---

## 2. Implemented Models & Pipelines

| Model / Pipeline | Role | Status | Verified Metrics & Notes |
|---|---|---|---|
| **YOLO11s Coral Detector** (`yolo11s-coral-reefguard-v03`) | Automated `hard_coral` bounding-box detection (ONNX) → prompts SAM2.1 | **Live Integrated** | Fine-tuned on Tesla T4 GPU using dive-site-disjoint `EPFL-ECEO/coralscapes` (`27/3/5` sites) + `LibreYOLO/coral-lwptl` (`imgsz=960`, 45 epochs): held-out test **`mAP50 = 0.4627`**, **`Recall = 0.4528`**, **`Precision = 0.5172`**, **`mAP50–95 = 0.2936`** (passed `>=0.45` gate). |
| **NOAA ViT Bleaching Classifier** | Binary hard-coral patch classification (`CORAL` vs `CORAL_BL`) | **Live Integrated** | `NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1` (`AGPL-3.0`); `reviewRequired` threshold `< 0.70`; requires explicit `hardCoralConfirmed` user gate. |
| **SegFormer-B2 Coral Segmentation** | Semantic coral segmentation & ROI candidate generation | **Live Integrated** | `EPFL-ECEO/segformer-b2-finetuned-coralscapes-1024-1024` (`Apache-2.0`); 13-class Scleractinian allowlist. |
| **SAM2.1 Hiera Tiny** | Interactive point & YOLO11-box promptable segmentation | **Live Integrated** | `facebook/sam2.1-hiera-tiny` (`Apache-2.0`, `safetensors`); ~`1.2s` warm CPU inference. |
| **OpenCV Underwater Preprocessing** | Color-cast correction (`gray_world`, `shades_of_gray`) & LAB CLAHE | **Live Integrated** | Visual inspection only (`appliedToClassifier=false`); original RGB is always preserved for ViT classification. |
| **ViT Attention Rollout XAI** | `14×14` gradient-weighted visual attribution heatmap | **Live Integrated** | Class-conditional attribution (`~446 ms` mean CPU) overlaid on confirmed coral ROIs. |
| **EfficientNetV2-S Coral Morphology** | 4-class coral morphology classification | **Live Integrated** | Custom-trained on dive-site-disjoint `EPFL-ECEO/coralscapes` (`27/3/5` sites): Test Acc `0.7599`, Macro F1 `0.6586` (`55%` review threshold). |
| **PyTorch LSTM SST Forecaster** | 7-, 14-, and 30-day regional SST trajectory forecasting | **Live Integrated** | Custom 2-layer LSTM trained on 3 NOAA CRW Virtual Stations (`15,312`–`15,313` daily rows, 60-day purge gaps); mean MAE `0.3737°C` (beats persistence `0.6058°C`). |
| **NOAA-Compatible XGBoost + SHAP** (`reefguard-xgb-noaa-crw-v31`) | Operational gridded NOAA CRW v3.1 bleaching risk & `TreeExplainer` SHAP | **Live Integrated** | Trained on `5,987` `BCO-DMO 773466` events matched to NOAA CRW v3.1 5 km ERDDAP grids: 5-fold CV **`ROC-AUC = 0.8949`**, site-disjoint holdout **`0.8929`** (beats Logistic `0.8372` & Majority `0.5000`), `>=2016` **`0.8100`**. |
| **Copernicus Marine** | `GLOBAL_ANALYSISFORECAST_PHY_001_024` ocean currents (`uo`/`vo`), temp (`thetao`), salinity (`so`) | **Live Integrated** | Official Copernicus Marine Toolbox NetCDF/xarray parsing, PostgreSQL caching, and `/climate` charts (requires user credentials in `.env`). |
| **Historical BCO-DMO CoRTAD XGBoost + SHAP** | Retrospective bleaching benchmark with benthic fields | **Research-Only** | `17,368` `BCO-DMO 773466 v2` events (site-holdout `ROC-AUC = 0.8968`, `>=2016` `0.8294`). Preserved on `/research` as a historical benchmark. |

---

## 3. Environmental Context, Auth & Reporting

- **NOAA CRW Virtual Stations:** Cache-first ingestion of `lakshadweep`, `gulf_of_kutch`, and `gulf_of_mannar` daily satellite SST, SST anomaly, HotSpot, Degree Heating Weeks (DHW), and Bleaching Alert Area (BAA `0–7` scale).
- **NOAA 4-Month Outlook:** External CFSv2 v5 (`0.5°`) bleaching outlook cache and refresh (`GET /api/v1/outlook`, `POST /api/v1/outlook/refresh`).
- **Temporal & Geographical Pairing (`evidence-v2`):** Separates survey origin from environmental region selection; never implies contemporaneous evidence for mismatched dates or distant locations.
- **Authentication & Access Control:** Argon2id password hashing, JWT sessions, open `researcher` self-registration (`/register`), bootstrapped `administrator` role (`/admin/users`), login rate limiting, and per-user ownership isolation across surveys, uploads, artifacts, and PDF exports.
- **PDF Report Export:** ReportLab PDF generation (`GET /api/v1/surveys/{id}/report.pdf`) rendered strictly from saved immutable survey records.

---

## 4. Next-Stage Implementation (Future Work)

- **Regional Indian Reef Validation:** Collect and evaluate labeled hard-coral health, detection, and morphology imagery from Indian reef sites to validate domain transfer beyond Hawaiian and Red Sea datasets.
- **Optional EXIF Suggestion Flow:** Pre-fill Step 1B coordinates/date from in-memory EXIF `GPSInfo` when present (requiring explicit user confirmation while still stripping stored EXIF).
- **Cloud Deployment & Hardening:** Configure HTTPS reverse proxy, managed PostgreSQL backups, and production secret rotation for multi-researcher deployment.

---

## 5. Prerequisites & Quick Start

For a GitHub-based installation on a client Windows computer, follow the [Client Windows Setup Guide](CLIENT-WINDOWS-SETUP.md). It includes the separate v0.4.0 model release download and a YOLO readiness check; a source clone by itself does not contain model weights.

Verified on Linux (`x86_64`), Python `3.11.4`, Node `v22.14.0` (`npm 10.9.2`), Docker `25.0.2` (PostgreSQL 16).

```bash
# 1. Copy environment template (never commit .env)
cp .env.example .env

# 2. Bootstrap Python 3.11 .venv with CPU PyTorch + vision packages
bash scripts/bootstrap_env.sh

# 3. Install backend dependencies
.venv/bin/python -m pip install -r backend/requirements.txt
.venv/bin/python -m pip check

# 4. Build frontend production bundle
cd frontend
npm ci
npx tsc --noEmit
npm test
npm run build
cd ..

# 5. Start PostgreSQL 16 & run Alembic migrations
docker compose up -d db
(cd backend && ../.venv/bin/alembic upgrade head)

# 6. Start the full application on http://127.0.0.1:8000
./scripts/start_local.sh
```

For split-port development, run `(cd backend && ../.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000)` and `(cd frontend && npm run dev)`.

---

## 6. Offline Mode, Capabilities & Backup/Restore

- **Offline Model Execution:** Once Hugging Face weights are cached under `HF_HOME=./models/hf-cache`, set `MODEL_OFFLINE=true`.
- **Runtime Capability Discovery:** `GET /api/v1/capabilities` reports live readiness for every model and pipeline.
- **Copernicus Marine & YOLO11 ONNX:** Set `COPERNICUSMARINE_SERVICE_USERNAME` / `COPERNICUSMARINE_SERVICE_PASSWORD` + `ENABLE_COPERNICUS=true`, and `ENABLE_CORAL_DETECTION=true` + `DETECTOR_WEIGHTS_PATH` in `.env` (external GPU training notebook provided in `experiments/v03/yolo11_coral_colab.ipynb`).
- **Backup & Restore:**
  - Backup: `./scripts/backup_restore.sh backup [backup_dir]`
  - Restore: `./scripts/backup_restore.sh restore <backup_dir>`
  - Never run `docker compose down -v` in production, as `-v` deletes the `pgdata` volume.

---

## 7. Verified Model & Dataset Manifest

| Asset | Identifier / Source | Pinned Revision | License |
|---|---|---|---|
| **NOAA ViT Classifier** | [`NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1`](https://huggingface.co/NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1) | `678da240bd46d5a00d5d0f26cd5e4e129685ca71` | `AGPL-3.0` |
| **SegFormer-B2** | [`EPFL-ECEO/segformer-b2-finetuned-coralscapes-1024-1024`](https://huggingface.co/EPFL-ECEO/segformer-b2-finetuned-coralscapes-1024-1024) | `c4bf10da31d01e6d628da7febec9dc52f8c708e4` | `Apache-2.0` |
| **SAM2.1 Hiera Tiny** | [`facebook/sam2.1-hiera-tiny`](https://huggingface.co/facebook/sam2.1-hiera-tiny) | `de431c4043854a71d8101e17995dfe596bf101a5` | `Apache-2.0` |
| **Coralscapes Dataset** | [`EPFL-ECEO/coralscapes`](https://huggingface.co/datasets/EPFL-ECEO/coralscapes) | `ce6fa7f56460e1a8f683e4d73b2858145cf70020` | `Apache-2.0` |
| **NOAA Bleaching Dataset** | [`NMFS-OSI/NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset`](https://huggingface.co/datasets/NMFS-OSI/NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset) | `8175d66ef0346795ace415b8b3950ee612ae1463` | Public Domain (`NOAA Open Data`) |
| **BCO-DMO 773466 v2** | Global Coral Bleaching Database | `v2` | `CC-BY-4.0` |

### AGPL-3.0 Section 13 Notice
Because the NOAA ViT classifier is distributed under **AGPL-3.0**, this application is distributed under **GNU AGPL-3.0** (`LICENSE`) with full third-party attribution in `NOTICE` and `/about`.

---

## 8. Running Tests

```bash
# Root unit & metric tests (8/8)
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m pytest tests -v

# Backend API, model, Copernicus, and auth tests (114/114)
(cd backend && ../.venv/bin/pytest -v)

# Frontend TypeScript, Vitest (43/43), and production build
(cd frontend && npx tsc --noEmit && npm test && npm run build)
```
