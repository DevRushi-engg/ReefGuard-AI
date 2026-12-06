# ReefGuard AI — Marine Coral Reef Decision-Support System

**Version:** `0.3.0` · **License:** GNU Affero General Public License v3.0 (`LICENSE`, see `NOTICE`)  
**Stack:** `FastAPI + PostgreSQL 16 + React / Vite / TypeScript`

> **Experimental Academic Prototype Disclaimer:** ReefGuard AI is an experimental marine decision-support prototype, **not** an official NOAA / U.S. Department of Commerce product and **not** a validated ecological diagnosis service.

---

## 1. Overview & Architecture

ReefGuard AI is a modular monolith combining underwater coral image analysis, explainable AI (XAI), and regional satellite environmental monitoring for Indian reef virtual stations (**Lakshadweep**, **Gulf of Kutch**, and **Gulf of Mannar**).

- **Backend:** FastAPI, SQLAlchemy 2, Alembic, PostgreSQL 16, PyTorch (CPU), Hugging Face Transformers, OpenCV, XGBoost, SHAP, ONNX Runtime, and ReportLab.
- **Frontend:** React, TypeScript, Vite, Tailwind CSS, Leaflet (interactive station map), and Recharts (climate & forecast charts).
- **Evidence & Provenance:** Every saved survey stores immutable `evidence-v2` records with independent geographical and temporal pairing checks, pinned NOAA climate snapshots, and stripped EXIF derivatives.

---

## 2. Implemented Models & Pipelines

| Model / Pipeline | Role | Status | Verified Metrics & Notes |
|---|---|---|---|
| **NOAA ViT Bleaching Classifier** | Binary hard-coral patch classification (`CORAL` vs `CORAL_BL`) | **Live Integrated** | `NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1` (`AGPL-3.0`); `reviewRequired` threshold `< 0.70`; requires explicit `hardCoralConfirmed` user gate. |
| **SegFormer-B2 Coral Segmentation** | Semantic coral segmentation & ROI candidate generation | **Live Integrated** | `EPFL-ECEO/segformer-b2-finetuned-coralscapes-1024-1024` (`Apache-2.0`); 13-class Scleractinian allowlist. |
| **SAM2.1 Hiera Tiny** | Interactive point & bounding-box promptable segmentation | **Live Integrated** | `facebook/sam2.1-hiera-tiny` (`Apache-2.0`, `safetensors`); ~`1.2s` warm CPU inference. |
| **OpenCV Underwater Preprocessing** | Color-cast correction (`gray_world`, `shades_of_gray`) & LAB CLAHE | **Live Integrated** | Visual inspection only (`appliedToClassifier=false`); original RGB is always preserved for ViT classification. |
| **ViT Attention Rollout XAI** | `14×14` gradient-weighted visual attribution heatmap | **Live Integrated** | Class-conditional attribution (`~446 ms` mean CPU) overlaid on confirmed coral ROIs. |
| **EfficientNetV2-S Coral Morphology** | 4-class coral morphology classification | **Live Integrated** | Custom-trained on dive-site-disjoint `EPFL-ECEO/coralscapes` (`27/3/5` sites): Test Acc `0.7599`, Macro F1 `0.6586`. |
| **PyTorch LSTM SST Forecaster** | 7-, 14-, and 30-day regional SST trajectory forecasting | **Live Integrated** | Custom 2-layer LSTM trained on 3 NOAA CRW Virtual Stations (`15,312`–`15,313` daily rows); mean MAE `0.3737°C` (beats persistence `0.6058°C`). |
| **XGBoost + TreeExplainer SHAP** | Retrospective bleaching risk modeling & feature attribution | **Research-Only** | Trained on BCO-DMO 773466 (`17,368` site-date events): site-holdout ROC-AUC `0.8968`, site-disjoint `>=2016` ROC-AUC `0.8294`. Exposed on `/research`; excluded from live Indian stations due to missing benthic predictors. |
| **YOLO11n Coral Detector** | Automated coral bounding-box detection (ONNX) | **Gated Off** | Trained on sequence-disjoint `LibreYOLO/coral-lwptl`: scored `mAP50=0.3914`, `Recall=0.3879` (below the `0.45` deployment gate; `enable_coral_detection=False`). |
| **Copernicus Marine** | `GLOBAL_ANALYSISFORECAST_PHY_001_024` oceanographic ingestion | **Blocked** | `enable_copernicus=False` (`CREDENTIALS_REQUIRED` — no Copernicus account credentials configured). |

---

## 3. Environmental Context & Reporting

- **NOAA CRW Virtual Stations:** Cache-first ingestion of `lakshadweep`, `gulf_of_kutch`, and `gulf_of_mannar` daily satellite SST, SST anomaly, HotSpot, Degree Heating Weeks (DHW), and Bleaching Alert Area (BAA `0–7` scale).
- **NOAA 4-Month Outlook:** External CFSv2 v5 (`0.5°`) bleaching outlook cache and refresh (`GET /api/v1/outlook`, `POST /api/v1/outlook/refresh`).
- **Temporal & Geographical Pairing (`evidence-v2`):** Separates survey origin from environmental region selection; never implies contemporaneous evidence for mismatched dates or distant locations.
- **PDF Report Export:** ReportLab PDF generation (`GET /api/v1/surveys/{id}/report.pdf`) rendered strictly from saved immutable survey records.

---

## 4. Next-Stage Implementation (Future Work)

- **Multi-User Authentication & RBAC:** Add user accounts, role-based access control, and server-side survey ownership isolation (currently bound to local single-user `127.0.0.1`).
- **Coral Detection Improvement:** Expand dive-site-disjoint training data and tune `YOLO11` detection to exceed the `0.45` mAP50 gate before enabling live automated bounding-box detection.
- **Copernicus Marine Integration:** Provision Copernicus Marine credentials to enable live biogeochemical and physical oceanographic data alongside NOAA CRW.
- **Regional Indian Reef Validation:** Collect and evaluate labeled hard-coral and morphology imagery from Indian reef sites to validate domain transfer beyond Hawaiian/global datasets.

---

## 5. Prerequisites & Quick Start

Verified on Linux (`x86_64`), Python `3.11.4`, Node `v22.14.0` (`npm 10.9.2`), Docker `25.0.2` (PostgreSQL 16), CPU-only.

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
# Root unit & metric tests
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m pytest tests -v

# Backend API, model, and integration tests
(cd backend && ../.venv/bin/pytest -v)

# Frontend TypeScript, Vitest, and production build
(cd frontend && npx tsc --noEmit && npm test && npm run build)
```
