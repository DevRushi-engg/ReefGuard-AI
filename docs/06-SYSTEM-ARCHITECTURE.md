# 06 | System architecture and API contract

## Architecture decision record
A modular monolith is adequate for the deadline. React/Vite/TypeScript frontend, Tailwind styling, FastAPI/Pydantic backend, PostgreSQL + SQLAlchemy 2 + Alembic, Pillow/PyTorch/Transformers, Leaflet, Recharts, local persisted file artifacts. Docker Compose for DB first; native backend/frontend during inference bring-up; containerize full stack after P0. ReportLab optional. Pin tested versions rather than using latest blindly. Python 3.11 recommended, Node supported LTS. No microservices, Redis, Kubernetes, paid cloud, or mandatory LLM API.

```mermaid
flowchart TD
  UI[React survey UI] --> API[FastAPI]
  API --> IO[Upload validation and ROI]
  IO --> Vision[Local pretrained classifier]
  IO -. optional .-> Seg[SegFormer semantic mask]
  Seg -. ROI candidate .-> Vision
  API --> Climate[NOAA station adapter]
  Climate --> NOAA[Official station text files]
  Climate --> Cache[Raw verified cache]
  Vision --> Evidence[Evidence summary]
  Climate --> Evidence
  Evidence --> DB[(PostgreSQL)]
  IO --> Disk[Persistent artifact volume]
  API --> DB
  API --> Disk
  API --> PDF[Optional PDF export]
  API --> UI
```

## Suggested repository structure
```text
frontend/src/
  app/ routes/ components/ features/{survey,climate,map,history}/
  lib/{api,format,types}.ts
backend/app/
  main.py config.py db.py
  api/{health,regions,surveys,artifacts,reports}.py
  schemas/ models/ repositories/
  services/{image_validation,vision,segmentation,climate,evidence,storage}.py
backend/alembic/
backend/tests/
experiments/        # included POC; adapt tested code, not blind copy
scripts/            # bootstrap, download, smoke, cache, demo backup
artifacts/          # ignored, mounted volume
models/             # ignored model cache, mounted volume
compose.yaml
.env.example
```

## Processing strategy
A synchronous POST with bounded inference can be enough after POC (<30s warm target). Prefer explicit prepare/analyze two-stage requests for manual crop; backend runs inference in a bounded thread executor or sync endpoint so async event loop is not blocked. Single inference semaphore and clear 429/503 busy response. If CPU slow, use DB-backed job status + one background worker with restart recovery; do not introduce an external queue on deadline. Frontend must handle progress and abort display (client cancel does not guarantee server job cancellation). Save once with client idempotency key. Use transactions for result persistence, atomic artifact writes and clean orphans on failure. Completed records immutable; retry creates a new analysis attempt. On startup mark interrupted running jobs failed, not complete.

## HTTP API (proposed `/api/v1`)
| Method and route | Request | Response / semantics |
|---|---|---|
| GET `/health` | none | API alive; separate DB/model availability and versions; no model load per request |
| GET `/regions` | none | allowlisted id/name, marker or null, provenance |
| GET `/regions/{id}/climate?days=90&as_of=YYYY-MM-DD` | days 1–365; optional as_of | ClimateResult from docs/05; no arbitrary URL |
| POST `/regions/{id}/refresh` | none | bounded fetch; updated result or cache status |
| POST `/uploads` | multipart `image` | 201 uploadId, oriented width/height, preview URL; expires if unused |
| POST `/uploads/{id}/segment` | optional P1 | mask/overlay URLs, coverage and ROI candidates; explicit unavailable if not implemented |
| POST `/surveys` | JSON below + Idempotency-Key | 201 completed/partial record, or 202 job if async chosen |
| GET `/surveys?limit=20&offset=0&region=...` | bounded params | paginated metadata, ordered newest first |
| GET `/surveys/{id}` | UUID | complete immutable evidence, timestamps, provenance |
| GET `/artifacts/{id}` | UUID | safe validated image response; never filesystem path input |
| GET `/surveys/{id}/report.pdf` | optional P1 | PDF bytes from saved record, no rerun inference |

Request example as schema only:
```json
{
  "uploadId": "<existing UUID>",
  "roi": {"x": 0.1, "y": 0.1, "w": 0.5, "h": 0.5},
  "roiMethod": "manual",
  "hardCoralConfirmed": true,
  "imageOrigin": {"label": null, "lat": null, "lon": null, "capturedOn": null, "provenance": "unknown"},
  "environmentRegionId": "lakshadweep",
  "environmentAsOf": null,
  "pairingConfirmed": false,
  "notes": ""
}
```
Never accept client-provided model scores, station values, filesystem paths or arbitrary source URL. Response: id, createdAt, status (complete/partial/failed), image metadata, health (docs/04), climate (docs/05), recommendations [{ruleId,text,evidence}], pairingStatus, warnings. Prefer one JSON naming convention camelCase at boundary, snake_case internally via Pydantic aliases (climate row fields may remain snake_case consistently if specified in OpenAPI). Export generated OpenAPI and frontend types. If climate unavailable while vision succeeds, status partial, not fake complete. Error envelope `{error:{code,message,field,requestId}}`; 400 malformed, 404 unknown IDs, 409 duplicate conflict, 413 size, 415 unsupported format, 422 invalid ROI/parameters, 429 busy, 503 unavailable dependencies. Keep upstream raw errors out of UI.

## Storage schema (logical; use migration)
| Table | Fields and constraints |
|---|---|
| regions | id text PK, name, lat/lon nullable numeric, source_url, updated_at |
| climate_snapshots | uuid PK, region FK, raw_sha256, fetched_at timestamptz, raw_artifact_id FK, parser_version, latest_observation_date; unique region+hash optional |
| climate_rows | snapshot FK + date PK, nullable numeric SST/min/max/anomaly/hotspot/DHW, alert_code smallint |
| artifacts | uuid PK, kind enum, internal relative_path unique, content_type, sha256, bytes, created_at; no arbitrary client path |
| uploads | uuid PK, artifact FK, original_sha256, width,height, created_at, expires_at; store sanitized derivative |
| model_versions | uuid PK, model_id, revision, artifact_sha256, runtime_version, label_mapping jsonb, license |
| surveys | uuid PK, upload FK, region nullable FK, status, image_origin jsonb, roi jsonb, pairing_confirmed, created_at, notes, idempotency_key unique |
| analysis_results | survey FK unique, model_version FK nullable, health jsonb, climate_snapshot FK nullable, climate_as_of, climate_evidence jsonb, segmentation jsonb nullable, recommendations jsonb, warnings jsonb, rule_version, elapsed_ms |
| users | optional P1; uuid PK, email unique, password_hash, role, created_at |

Index surveys(created_at desc), surveys(region,created_at), climate_rows(date) if needed. Use foreign keys, timezone-aware dates, CHECK lat/lon and valid status. Preserve the exact climate snapshot and selected row in survey, not a moving latest value. Keep raw external artifact and SHA linked. No cascade deletion that loses shared evidence; deletion/export optional and intentional. For local SQLite fallback document changed DB and use compatible migrations; JSONB becomes JSON. PostGIS not needed for marker-only map.

## Security and reliability
- Bind API to localhost for single-user mode; no public deployment with unauthenticated upload. If multi-user add Argon2/bcrypt hashes, expiring JWT, server-side ownership on every read/write, admin role, rate limit; CORS exact origins, never credentials wildcard. Secrets in .env, no default production JWT.
- Limit bytes and dimensions, verify content, UUID filenames, safe resolved paths, no shell commands based on user data. Strip EXIF, do not expose raw uploads or directory listing. Protect artifact and PDF routes same as surveys. Limit report size and escape user text. Use URL allowlist and bounded HTTP response for NOAA.
- Log request IDs, model revision, duration, errors (no sensitive image paths or personal info). Health check should not hammer external NOAA. Record separate DB/model ready statuses. Start with one worker and memory limits.
- Persistence: named PostgreSQL volume and mounted artifacts/models. `docker compose down` safe, never `down -v` in handover. Backup DB using `pg_dump` and artifact manifest; restore test. Use `localhost` ports in native mode, compose service DNS inside containers.
- Offline: verified weights cached and pinned; actual NOAA snapshot seeded from prior successful fetch; no internet needed for inference after local load; Leaflet tiles may be unavailable, provide table. No hidden fallback fixtures.

## Deployment commands (agent to implement and verify)
`docker compose up -d db`; create venv; install pinned backend deps; `alembic upgrade head`; `uvicorn app.main:app --host 127.0.0.1 --port 8000` from backend; frontend `npm ci && npm run dev`; run tests, then `npm run build`. Compose full stack optional after stable. Actual commands must be verified and documented in final README. Add scripts with correct working directories and error handling, no secrets baked into images.
