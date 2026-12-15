# ReefGuard AI — Independent Test & Verification Results

**Audit Date:** 2026-12-06  
**Host:** Linux `6.2.0-39-generic` (`x86_64`), CPU-only (`MODEL_DEVICE=cpu`)

| Check | Command | Exit Code | Observed Result |
|---|---|---|---|
| **Python dependency integrity** | `.venv/bin/python -m pip check` | `0` | `No broken requirements found.` |
| **Root NOAA & eval metrics unit tests** | `.venv/bin/python -m unittest discover -s tests -v` | `0` | `8/8` passed (`0.000s`) |
| **Backend integration & acceptance tests** | `(cd backend && ../.venv/bin/pytest -v)` | `0` | `31/31` passed (`26.72s`) |
| **OpenAPI schema parity** | `create_app(load_model_on_startup=False).openapi() == docs/openapi.json` | `0` | `MATCH: True` (`12` API paths) |
| **Frontend TypeScript check** | `(cd frontend && npx tsc --noEmit)` | `0` | `0` TypeScript errors |
| **Frontend Vitest suite** | `(cd frontend && npm test)` | `0` | `8` files, `20/20` tests passed (`2.03s`) |
| **Frontend production build** | `(cd frontend && npm run build)` | `0` | Built `frontend/dist/` (`2.50s`) |
| **20-sample M1 evaluation** | `.venv/bin/python scripts/evaluate_model.py` | `0` | `18/20` (`0.9000` sample accuracy; `CORAL` F1 `0.9091`, `CORAL_BL` F1 `0.8889`, Macro F1 `0.8990`), `audit/MODEL-EVALUATION.json` |
| **Live health & offline readiness** | `curl -sf http://127.0.0.1:8000/api/v1/health` | `0` | `status="ok"`, `db ok` (`1.35 ms`), `model ready`, `segmentation ready`, `regionsCached=3` |
| **Network exposure check** | `ss -tlnp \| grep 8000` | `0` | Bound strictly to `127.0.0.1:8000` (not `0.0.0.0`) |
| **Backup & isolated DB restore** | `./scripts/backup_restore.sh backup audit/_tmp_backup` -> `sha256sum -c backup.sha256` -> restore to `reefguard_audit_restore` | `0` | `db.sql: OK`, `artifacts.tar.gz: OK`; `LIVE_DB_COUNTS=11\|45936` matched `RESTORED_ISOLATED_DB_COUNTS=11\|45936` |
| **Headless Chrome E2E & screenshots** | `google-chrome` CDP across all 6 routes + SegFormer + ViT survey + PDF + `390×844` mobile | `0` | `CONSOLE_ERRORS=[]`, `EXCEPTIONS=[]`, `HTTP_ERRORS=[]`, `MOBILE_OVERFLOW=false`; `MAP_MARKER_COUNT=3`; `OUTLOOK_IMG` `naturalWidth=450`; `evidence-v2` survey `d4a06557-966f-428d-a18a-ff7b1da64bc6`, `audit/sample-report.pdf` (`899,704` bytes, HTTP `200`) |
