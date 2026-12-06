# ReefGuard AI — Start & Shutdown Guide (`v0.2.1-semester1`)

## Prerequisites
- **OS:** Linux x86_64 (verified on Ubuntu Linux `6.2.0-39-generic`, CPU-only, 15 GiB RAM).
- **Tools:** Python `3.11+`, Node.js `22+` (`npm`), Docker + Docker Compose.
- *Note:* All commands below were verified on the target development machine. Clean-checkout verification on a separate fresh student laptop remains outstanding.

## 1. Quick Start (Already Set Up on Target Machine)
From the repository root:
```bash
./scripts/start_local.sh
```
This script:
1. Loads `.env` (or `.env.example`).
2. Starts PostgreSQL 16 (`docker compose up -d db`) and waits for `pg_isready`.
3. Runs Alembic migrations (`alembic upgrade head`).
4. Builds `frontend/dist/` if missing.
5. Starts FastAPI + the React UI on **`http://127.0.0.1:8000`** (`SERVE_FRONTEND=true`).

### Offline Startup (After Models & NOAA Are Cached)
```bash
MODEL_OFFLINE=true ./scripts/start_local.sh
```

## 2. Clean-Checkout Setup (New Machine)
```bash
cp .env.example .env
bash scripts/bootstrap_env.sh
.venv/bin/python -m pip install -r backend/requirements.txt
cd frontend && npm ci && npm run build && cd ..
./scripts/start_local.sh
```

## 3. Safe Shutdown
- Press `Ctrl+C` in the terminal running `uvicorn`.
- Stop PostgreSQL without deleting data:
  ```bash
  docker compose stop db
  ```
- **NEVER run `docker compose down -v`** — the `-v` flag deletes the `pgdata` volume containing your saved surveys and cached NOAA data.
