# ReefGuard AI — Deployment, Offline Operation & Recovery Guide

**Version:** 0.1.0 · **Updated:** 2026-12-05 (Phase 5 Handover)

This guide covers clean-checkout setup, local single-user production serving, offline operation, and backup/restore for the Semester I ReefGuard AI modular monolith.

---

## 1. Clean-Checkout Setup

### Prerequisites
- Linux (`x86_64` verified; CPU-only baseline, 15 GiB RAM host verified)
- Python `3.11+` (`venv`, `pip`)
- Node.js `22 LTS` + `npm 10+`
- Docker + Docker Compose v2

### Installation Steps
```bash
# 1. Create .venv and install CPU PyTorch + vision packages
bash scripts/bootstrap_env.sh

# 2. Install backend API, DB, and ReportLab dependencies
.venv/bin/python -m pip install -r backend/requirements.txt
.venv/bin/python -m pip check

# 3. Configure local environment
cp .env.example .env

# 4. Start PostgreSQL 16 (bound to 127.0.0.1:5432, named volume pgdata)
docker compose up -d db
docker compose ps

# 5. Apply Alembic migrations (creates 8 tables and seeds 3 allowlisted regions)
(cd backend && ../.venv/bin/alembic upgrade head)

# 6. Build frontend production bundle
(cd frontend && npm ci && npm run build)
```

---

## 2. Running the Application

### Option A — Single-Origin Local Production Serving (Recommended for Demos)
```bash
./scripts/start_local.sh
```
`scripts/start_local.sh` ensures PostgreSQL is running and healthy, applies `alembic upgrade head`, builds `frontend/dist/` if missing, and launches FastAPI (`SERVE_FRONTEND=true`) at **`http://127.0.0.1:8000`**.

### Option B — Development Mode (Two Terminals)
```bash
# Terminal 1: Backend API
(cd backend && ../.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000)

# Terminal 2: Vite Dev Server (proxies /api -> http://127.0.0.1:8000)
(cd frontend && npm run dev)
```

### Key `.env` Variables
| Variable | Default / Pinned Value | Purpose |
|---|---|---|
| `DATABASE_URL` | `postgresql+psycopg://reefguard:change-me@127.0.0.1:5432/reefguard` | PostgreSQL 16 DSN |
| `DATA_DIR` | `./artifacts` | Persistent uploads, crops, NOAA raw snapshots, segmentation masks, outlook cache |
| `HF_HOME` | `./models/hf-cache` | Local Hugging Face cache resolved relative to repo root |
| `MODEL_DEVICE` | `cpu` | Inference device (`cpu` baseline) |
| `HEALTH_MODEL_ID` | `NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1` | M1 classifier ID (`agpl-3.0`) |
| `HEALTH_MODEL_REVISION` | `678da240bd46d5a00d5d0f26cd5e4e129685ca71` | Pinned 40-char M1 commit SHA |
| `ENABLE_SEGMENTATION` | `true` | Enables P1 S11 (`POST /api/v1/uploads/{id}/segment`) |
| `SEGMENTATION_MODEL_REVISION` | `c4bf10da31d01e6d628da7febec9dc52f8c708e4` | Pinned 40-char M3 commit SHA (`apache-2.0`) |
| `SEGMENTATION_MAX_DIM` | `1024` | Bounds SegFormer inference input longest side to keep peak RSS ~2 GiB |
| `ENABLE_REPORT_EXPORT` | `true` | Enables P1 S12 (`GET /api/v1/surveys/{id}/report.pdf`) |
| `MODEL_OFFLINE` | `false` (`true` for offline demos) | Exports `HF_HUB_OFFLINE=1` before importing Transformers |
| `SERVE_FRONTEND` | `false` (`true` in `start_local.sh`) | Serves `frontend/dist/` SPA and static assets from FastAPI |

---

## 3. Offline Demo Preparation & Verification

1. **Pre-cache Models (while online):** Start the backend once with `MODEL_OFFLINE=false` (or run `experiments/health_smoke.py` and `experiments/segment_smoke.py`) so M1 and M3 `model.safetensors` are stored under `HF_HOME` (`./models/hf-cache`).
2. **Pre-cache NOAA Data (while online):**
   ```bash
   for r in lakshadweep gulf_of_kutch gulf_of_mannar; do
     curl -fsS -X POST "http://127.0.0.1:8000/api/v1/regions/${r}/refresh" >/dev/null
   done
   curl -fsS -X POST "http://127.0.0.1:8000/api/v1/outlook/refresh" >/dev/null
   ```
3. **Run Offline:** Set `MODEL_OFFLINE=true` and `SERVE_FRONTEND=true`, then start via `./scripts/start_local.sh`. Verify:
   - `GET /api/v1/health` reports `status: "ok"`, `db.status: "ok"`, `model.status: "ready"`, `segmentation.status: "ready"`, `noaaCache.regionsCached: 3`.
   - `GET /api/v1/regions` reports `status: "cached"` (`"cached_stale"` after 6 hours).
   - Note: Leaflet basemap tiles require external network access; when offline, `/map` continues to render the verified accessible station table fallback.

---

## 4. Backup, Restore & Lifecycle Safety

- **IMPORTANT:** Do **not** run `docker compose down -v` on an active demo environment; `-v` deletes the `pgdata` volume containing saved surveys and NOAA snapshots. Use `docker compose stop` or `docker compose down` (without `-v`).
- **Create a Verified Backup:**
  ```bash
  ./scripts/backup_restore.sh backup
  # Writes artifacts/backups/<UTC_TIMESTAMP>/{db.sql,artifacts.tar.gz,artifacts.sha256,backup.sha256}
  ```
- **Restore from Backup:**
  ```bash
  ./scripts/backup_restore.sh restore artifacts/backups/<UTC_TIMESTAMP>
  ```
  The restore script verifies SHA-256 checksums (`backup.sha256`), restores PostgreSQL via `psql -v ON_ERROR_STOP=1`, extracts runtime artifacts, and verifies per-file checksums (`artifacts.sha256`).

---

## 5. Security & Secrecy Boundaries

- **Single-User Local Binding:** Backend binds strictly to `127.0.0.1:8000` (`compose.yaml` binds PostgreSQL strictly to `127.0.0.1:5432`). Do not expose unauthenticated upload routes on a public network without enabling authentication (Semester II S14) and restricting `CORS_ORIGINS`.
- **Git & Release Hygiene (`T21`):** Never commit `.env`, model weights (`models/`), raw uploads/caches (`artifacts/`), SQLite test DBs (`*.sqlite3`), or `references/original-project-documents/` (contains private student records).
- **OpenAPI Contract Regeneration:** Whenever API schemas change, regenerate `docs/openapi.json`:
  ```bash
  .venv/bin/python scripts/export_openapi.py
  ```
