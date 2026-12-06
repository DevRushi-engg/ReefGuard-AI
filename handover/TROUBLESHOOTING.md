# ReefGuard AI — Troubleshooting Guide

- **Port `8000` already in use:**  
  Check with `ss -tlnp | grep 8000` and stop the existing `uvicorn` process before running `./scripts/start_local.sh`.
- **PostgreSQL container not running or connection refused:**  
  Run `docker compose up -d db` and verify `docker compose ps` shows `(healthy)`. Run `(cd backend && ../.venv/bin/alembic upgrade head)` if tables are missing.
- **Model unavailable / offline failure:**  
  Ensure weights are cached under `./models/hf-cache` (`HF_HOME=./models/hf-cache`) and set `MODEL_OFFLINE=true`. If cache is missing on a fresh machine, run once with internet access and `MODEL_OFFLINE=false`.
- **High RAM during SegFormer segmentation (`M3`):**  
  Keep `SEGMENTATION_MAX_DIM=1024` (~`1.97 GiB` peak RSS). On low-RAM machines (< 8 GiB), set `ENABLE_SEGMENTATION=false` in `.env` and use manual ROI cropping.
- **NOAA live refresh fails / offline:**  
  `GET /api/v1/regions/{id}/climate` and `GET /api/v1/outlook` never make outbound calls and safely return `cached` / `cached_stale` / `unavailable`. Only `POST /refresh` requires internet access to `coralreefwatch.noaa.gov`.
- **Map tiles blank when offline:**  
  OpenStreetMap tiles require internet. Station markers, coordinates, and the accessible station table below the map remain fully functional offline.
