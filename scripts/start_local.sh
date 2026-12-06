#!/usr/bin/env bash
set -euo pipefail

# Start local single-user ReefGuard AI (PostgreSQL + migrations + built frontend + FastAPI).
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [ -f ".env" ]; then
  set -a
  # shellcheck disable=SC1091
  source ".env"
  set +a
elif [ -f ".env.example" ]; then
  set -a
  # shellcheck disable=SC1091
  source ".env.example"
  set +a
fi

if [ ! -d ".venv" ]; then
  echo "Missing .venv. Run ./scripts/bootstrap_env.sh and install backend/requirements.txt first." >&2
  exit 1
fi

echo "[start_local] Starting PostgreSQL container..."
docker compose up -d db

echo "[start_local] Waiting for PostgreSQL readiness..."
POSTGRES_USER="${POSTGRES_USER:-reefguard}"
POSTGRES_DB="${POSTGRES_DB:-reefguard}"
PG_READY=0
for _ in $(seq 1 30); do
  if docker compose exec -T db pg_isready -U "$POSTGRES_USER" -d "$POSTGRES_DB" >/dev/null 2>&1; then
    PG_READY=1
    break
  fi
  sleep 1
done
if [ "$PG_READY" -ne 1 ]; then
  echo "[start_local] ERROR: PostgreSQL did not become ready within 30 seconds." >&2
  exit 1
fi

echo "[start_local] Running Alembic migrations..."
(cd backend && ../.venv/bin/alembic upgrade head)

if [ ! -f "frontend/dist/index.html" ]; then
  echo "[start_local] Building frontend production bundle..."
  if [ ! -d "frontend/node_modules" ]; then
    (cd frontend && npm ci)
  fi
  (cd frontend && npm run build)
fi

export SERVE_FRONTEND=true
echo "[start_local] Starting ReefGuard AI on http://127.0.0.1:8000 (SERVE_FRONTEND=true)..."
cd backend
exec ../.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
