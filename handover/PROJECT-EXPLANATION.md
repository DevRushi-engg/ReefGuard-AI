# ReefGuard AI — Project Architecture Explained Simply

ReefGuard AI is a **local single-user modular monolith** designed to help marine researchers inspect hard-coral patch photos alongside regional NOAA satellite ocean-heat indicators without fabricating ecological conclusions.

## High-Level Architecture
1. **Frontend (`frontend/`, React 18 + TypeScript + Vite + Tailwind):**
   - Single-page application served directly by FastAPI (`SERVE_FRONTEND=true`) on `http://127.0.0.1:8000`.
   - Uses Leaflet for the 3-station GIS map and Recharts for NOAA time-series charts.
2. **Backend (`backend/`, FastAPI + SQLAlchemy 2 + Alembic):**
   - **Image Pipeline (`image_validation.py`):** Validates magic bytes, normalizes EXIF orientation, strips all EXIF/GPS metadata, and crops the user-confirmed normalized `[0,1]` ROI (`>= 64×64` px).
   - **Vision Classifier (`vision.py`):** Loads pinned `NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1` (`model.safetensors`, `trust_remote_code=False`) on CPU (`~160 ms` median latency) under a single-worker semaphore. Outputs `CORAL` vs `CORAL_BL` softmax scores and flags `< 0.70` as `reviewRequired`.
   - **Optional P1 Segmentation (`segmentation.py`):** Loads pinned `EPFL-ECEO/segformer-b2-finetuned-coralscapes-1024-1024` (`1024px` cap) with a reviewed 13-class Scleractinian allowlist (`coralscapes-hard-coral-v1`) to generate overlays and ROI candidates.
   - **NOAA Climate & Outlook (`climate.py`, `outlook.py`):** Parses official `coralreefwatch.noaa.gov` daily `.txt` feeds (`First Valid DHW/BAA Date`, sentinel-to-`null`, 0–7 alert scale) and caches them in PostgreSQL. `GET` routes are strictly cache-read-only; `POST /refresh` fetches live updates.
   - **Evidence Rules (`evidence.py`, `evidence-v2`):** Keeps visual scores and satellite indicators strictly separate. Checks geographical distance (`<= 150 km` Haversine) and temporal window (`<= 7 days`) before allowing `paired` status.
   - **PDF Export (`pdf_report.py`):** Uses ReportLab to render immutable PDFs from saved database records without rerunning inference.
3. **Database (`PostgreSQL 16` via `compose.yaml`):**
   - Stores 8 tables (`regions`, `artifacts`, `climate_snapshots`, `climate_rows`, `uploads`, `model_versions`, `surveys`, `analysis_results`) in the `pgdata` Docker volume.
