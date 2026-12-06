#!/usr/bin/env bash
set -euo pipefail

# Backup and restore PostgreSQL (via docker compose db) + local artifact files.
# Usage:
#   ./scripts/backup_restore.sh backup [backup_dir]
#   ./scripts/backup_restore.sh restore <backup_dir>

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [ -f ".env" ]; then
  set -a
  # shellcheck disable=SC1091
  source ".env"
  set +a
fi

POSTGRES_DB="${POSTGRES_DB:-reefguard}"
POSTGRES_USER="${POSTGRES_USER:-reefguard}"
DATA_DIR_CFG="${DATA_DIR:-./artifacts}"
if [[ "$DATA_DIR_CFG" = /* ]]; then
  DATA_DIR_ABS="$DATA_DIR_CFG"
else
  DATA_DIR_ABS="$ROOT_DIR/${DATA_DIR_CFG#./}"
fi

CMD="${1:-}"
case "$CMD" in
  backup)
    STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
    OUT_DIR="${2:-$ROOT_DIR/artifacts/backups/$STAMP}"
    mkdir -p "$OUT_DIR"
    echo "[backup] Dumping PostgreSQL database '$POSTGRES_DB'..."
    docker compose exec -T db pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" --clean --if-exists > "$OUT_DIR/db.sql"

    echo "[backup] Archiving runtime artifacts (uploads, crops, noaa, seg, outlook)..."
    ARTS_SUBDIRS=()
    for d in uploads crops noaa seg outlook; do
      if [ -d "$DATA_DIR_ABS/$d" ]; then
        ARTS_SUBDIRS+=("$d")
      fi
    done
    if [ "${#ARTS_SUBDIRS[@]}" -gt 0 ]; then
      tar -C "$DATA_DIR_ABS" -czf "$OUT_DIR/artifacts.tar.gz" "${ARTS_SUBDIRS[@]}"
      (cd "$DATA_DIR_ABS" && find "${ARTS_SUBDIRS[@]}" -type f -print0 | sort -z | xargs -0 -r sha256sum) > "$OUT_DIR/artifacts.sha256"
    else
      tar -C "$DATA_DIR_ABS" -czf "$OUT_DIR/artifacts.tar.gz" --files-from /dev/null
      : > "$OUT_DIR/artifacts.sha256"
    fi
    (cd "$OUT_DIR" && sha256sum db.sql artifacts.tar.gz > backup.sha256)
    echo "[backup] Completed at $OUT_DIR"
    ;;

  restore)
    IN_DIR_ARG="${2:-}"
    if [ -z "$IN_DIR_ARG" ] || [ ! -d "$IN_DIR_ARG" ]; then
      echo "Usage: $0 restore <backup_dir>" >&2
      exit 1
    fi
    IN_DIR="$(cd "$IN_DIR_ARG" && pwd)"
    if [ ! -f "$IN_DIR/db.sql" ] || [ ! -f "$IN_DIR/artifacts.tar.gz" ]; then
      echo "Usage: $0 restore <backup_dir>" >&2
      exit 1
    fi
    echo "[restore] Verifying backup checksums..."
    (cd "$IN_DIR" && sha256sum -c backup.sha256)
    echo "[restore] Restoring PostgreSQL database '$POSTGRES_DB'..."
    docker compose exec -T db psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -v ON_ERROR_STOP=1 < "$IN_DIR/db.sql"
    echo "[restore] Restoring runtime artifacts to '$DATA_DIR_ABS'..."
    mkdir -p "$DATA_DIR_ABS"
    tar -C "$DATA_DIR_ABS" -xzf "$IN_DIR/artifacts.tar.gz"
    if [ -s "$IN_DIR/artifacts.sha256" ]; then
      (cd "$DATA_DIR_ABS" && sha256sum -c "$IN_DIR/artifacts.sha256")
    fi
    echo "[restore] Completed from $IN_DIR"
    ;;

  *)
    echo "Usage: $0 {backup [dir]|restore <dir>}" >&2
    exit 1
    ;;
esac
