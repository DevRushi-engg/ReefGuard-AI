# ReefGuard AI — Release Notes (`v0.2.1-semester1`)

**Release Tag:** `v0.2.1-semester1` · **Date:** 2026-12-06 · **License:** GNU AGPL-3.0

## Verified Dependencies & Runtime
- **Python (`3.11.4`):** FastAPI, SQLAlchemy 2, Alembic, `torch==2.15.0+cpu`, `torchvision==0.29.2+cpu`, `transformers==4.57.6`, `safetensors==0.8.0`, `reportlab==4.5.1`, `pillow==12.3.0`.
- **Frontend (`Node v22.14.0`):** React `18.3.1`, TypeScript, Vite `6.1.0`, Tailwind CSS, Leaflet `1.9.4`, Recharts `2.15.1`.
- **Database:** PostgreSQL `16` (`postgres:16-alpine` via `compose.yaml`).

## Verification Summary
- `.venv/bin/python -m pip check`: exit `0`
- Root `unittest` (`tests/`): `8/8` passed
- Backend `pytest` (`backend/tests/`): `31/31` passed
- Frontend `tsc --noEmit` (`0` errors), Vitest (`20/20` passed), `vite build` (exit `0`)
- OpenAPI parity (`docs/openapi.json`): `MATCH: True` (`12` API paths)
- Live `evidence-v2` E2E (`d4a06557-966f-428d-a18a-ff7b1da64bc6`), PDF export (`899,704` bytes), 11 screenshots, `0` console/HTTP/mobile-overflow errors
- Isolated backup & restore (`./scripts/backup_restore.sh`): `db.sql: OK`, `artifacts.tar.gz: OK`

## Known Limitations
See [audit/KNOWN-LIMITATIONS.md](../audit/KNOWN-LIMITATIONS.md): unvalidated Indian-reef generalization, closed-set binary classifier requiring `hardCoralConfirmed=true`, experimental `150 km` / `7-day` `evidence-v2` thresholds, CPU-bound SegFormer memory profile, deferred Semester II auth/XAI, and fresh-machine verification outstanding.
