# ReefGuard AI v0.3 — Execution Status Ledger

**Branch:** `feature/original-model-alignment` (branched from `v0.2.1-semester1` @ `82eb686`)  
**Started (UTC):** 2026-12-06T12:27:00Z  
**Active Milestone:** `M1` (Completed) -> Next: `{M2, M3, M4}`

---

## 1. Milestone & Phase Ledger

| Milestone | Scope | Status | Notes / Artifacts |
|---|---|---|---|
| **M0** | R1 Baseline Verification & `docs/v03/` Documentation Foundation | **PASSED (2026-12-06)** | Clean checkout `82eb686` verified; all 8 `docs/v03/` files created; zero source/test mutations. |
| **M1** | Phase 1: Foundation (`0002` migration, `config`, `capabilities`), OpenCV Preprocessing & SAM2.1 Gate | **PASSED (2026-12-06)** | `0002_v03_extensions` verified on SQLite + PG16 (`14` existing surveys preserved); `opencv-python-headless==5.1.0.95` & `facebook/sam2.1-hiera-tiny` (`de431c4043854a71d8101e17995dfe596bf101a5`) benchmarked (`artifacts/v03/preprocessing/compat_results.json`, `artifacts/v03/sam2/sam2_benchmark.json`); OpenAPI `15` paths parity `True`. |
| **M2** | Phase 2: NOAA Historical Audit & Leak-Free PyTorch LSTM SST Forecasting | `PENDING` | — |
| **M3** | Phase 3: BCO-DMO 773466 Audit & Leak-Free XGBoost + `TreeExplainer` SHAP | `PENDING` | — |
| **M4** | Phases 4 & 5: YOLO11 Coral Detection & EfficientNetV2-S Taxonomy | `PENDING` | — |
| **M5** | Phases 6 & 7: ViT Visual XAI, Copernicus Feasibility & Unified Integration | `PENDING` | — |
| **M6** | Phase 8: Full Regression, Live E2E, Screenshots & Final `audit/v03/` Deliverables | `PENDING` | — |

---

## 2. M0 Verified Host Hardware & Runtime Environment (`2026-12-06`)

| Item | Verified Command / Value |
|---|---|
| **Git Branch & HEAD** | `git status -sb`: `## feature/original-model-alignment` (clean working tree) @ `82eb686` |
| **OS / Kernel** | `uname -a`: `Linux 6.2.0-39-generic #40-Ubuntu SMP PREEMPT_DYNAMIC x86_64` |
| **CPU / GPU** | `lscpu`: `12th Gen Intel(R) Core(TM) i5-12500H` (12 cores / 16 threads), **CPU-only** (no GPU) |
| **Memory** | `free -h`: `15 GiB` RAM (`~7.1 GiB` available at M0 check; `~7.5 GiB` at SPEC baseline), `4.0 GiB` swap |
| **Disk** | `df -h`: `/dev/nvme0n1p6` `197 GiB` total, `97 GiB` free |
| **Python** | `.venv/bin/python --version`: `Python 3.11.4` (`62` packages; `.venv/bin/python -m pip check` -> `No broken requirements found.`) |
| **Node / npm / Docker** | `node --version`: `v22.14.0`, `npm --version`: `10.9.2`, `docker --version`: `25.0.2` (`postgres:16-alpine`) |

---

## 3. M0 Baseline Verification Commands & Counts (`82eb686`)

All baseline checks passed on clean checkout (`82eb686`) prior to any `v0.3` code edits:

| Check | Exact Command | Exit Code | Verified Output / Counts |
|---|---|---|---|
| **Python Dependency Check** | `.venv/bin/python -m pip check` | `0` | `No broken requirements found.` (`62` packages in `.venv`) |
| **Root Unittest Suite** | `.venv/bin/python -m unittest discover -s tests -v` | `0` | **`8 passed`**, `0 failed` (`0.000s`) |
| **Root Pytest Suite** | `.venv/bin/python -m pytest tests -v` | `0` | **`8 passed`**, `0 failed` (`0.02s`) |
| **Backend Pytest Suite** | `cd backend && ../.venv/bin/python -m pytest -v` | `0` | **`31 passed`**, `0 failed`, `0 skipped` (`22.23s`; offline `M1` ViT & `M3` SegFormer inference included; 6 non-fatal Starlette deprecation warnings) |
| **OpenAPI Schema Parity** | `.venv/bin/python -c "import json, os, sys; sys.path.insert(0, 'backend'); os.environ['SKIP_MODEL_LOAD']='true'; from app.main import create_app; app = create_app(load_model_on_startup=False); schema = app.openapi(); doc = json.load(open('docs/openapi.json')); print('MATCH:', schema == doc, 'PATHS:', len(schema.get('paths', {})))"` | `0` | `MATCH: True PATHS: 12` |
| **Frontend TypeScript** | `cd frontend && npx tsc --noEmit` | `0` | `0` TypeScript errors |
| **Frontend Vitest Suite** | `cd frontend && npm test` | `0` | **`8 test files passed, 20 tests passed`**, `0 failed` (`2.10s`) |
| **Frontend Production Build** | `cd frontend && npm run build` | `0` | Built `frontend/dist/` (`index.html` 0.83 kB, CSS 37.77 kB, JS 890.24 kB; `2.58s`) |

---

## 4. M0 Decisions & Guardrails Recorded

1. **Preserve `v0.2.1` Stability:** `M1` ViT (`678da240bd46d5a00d5d0f26cd5e4e129685ca71`, `AGPL-3.0`), `M3` SegFormer (`c4bf10da31d01e6d628da7febec9dc52f8c708e4`, `Apache-2.0`, 13-class allowlist), NOAA CRW Virtual Stations, NOAA 4-Month CFSv2 v5 Outlook, and `evidence-v2` (`RULE_VERSION = "evidence-v2"`) remain completely intact.
2. **Dependency Isolation Rule:** New ML/CV libraries will be tested via `pip install --dry-run` + `pip check` against `numpy==2.4.6` and `torch==2.15.0+cpu`; any conflicting training packages (e.g., `shap`, `ultralytics`) will run strictly in an isolated `experiments/.venv-train`.
3. **7-Category Classification Enforced:** All models and modules are tracked under `SPEC.md` §3.2 across `01-PROPOSAL-TRACEABILITY.md` and `05-MODEL-REGISTRY.md`, with unrun v0.3 modules explicitly marked `PENDING`.

---

## 5. M1 Execution Log — Phase 1 Foundation, OpenCV Preprocessing & SAM2.1 Gate (`2026-12-06`)

### 5.1 Foundation Wiring & Database Migration (`0002_v03_extensions`)
- **Settings & Capabilities:** Added all v0.3 capability flags and artifact/model path settings to `backend/app/config.py` and `.env.example` (`enable_preprocessing=True`, `enable_sam2_segmentation=False` safe default when unconfigured/offline until cached & enabled, `sam2_model_id="facebook/sam2.1-hiera-tiny"`, `sam2_model_revision="de431c4043854a71d8101e17995dfe596bf101a5"`, `sam2_max_dim=1024`, plus `enable_sst_forecast`, `enable_bleaching_risk_model`, `enable_coral_detection`, `enable_species_taxonomy`, `enable_vit_xai`, `enable_copernicus` defaulting `False`). Implemented `backend/app/services/capabilities.py` + `GET /api/v1/capabilities` and additive `HealthResponse.capabilities`.
- **Alembic `0002_v03_extensions`:** Implemented `backend/alembic/versions/0002_v03_extensions.py` (`down_revision = "0001_initial_schema"`), expanding `ck_artifacts_kind` (`preprocessed_preview`, `sam2_mask`, `sam2_overlay`, `xai_heatmap`, `detection_overlay`) and adding 5 nullable `JSONB_COMPAT` columns to `analysis_results` (`preprocessing`, `detection`, `taxonomy`, `xai`, `environmental_models`).
- **Migration Verification:** Tested `upgrade head -> downgrade -1 -> upgrade head` cleanly on both SQLite and PostgreSQL 16; live PG16 upgraded cleanly with all **14 existing surveys preserved** intact (`NULL` in new v0.3 columns).

### 5.2 OpenCV Underwater Preprocessing & Compatibility Gate
- **Dependency:** Verified `opencv-python-headless==5.1.0.95` installs cleanly alongside `numpy==2.4.6` and `torch==2.15.0+cpu` (`pip check` = `0` broken).
- **Implementation:** Added `backend/app/services/preprocessing.py` and `POST /api/v1/uploads/{upload_id}/preprocess` (`404`/`422` expiry checks, lossless `preprocessed_preview` PNG + JSON metadata, original RGB untouched), plus `frontend/src/components/PreprocessingPanel.tsx` (Original vs Enhanced comparison & Reset to Original).
- **D1 20-Patch Compatibility Experiment (`artifacts/v03/preprocessing/compat_results.json`):**
  - Baseline original RGB: `0.90` accuracy (`18/20`), `0.899` Macro F1.
  - `gray_world` + LAB CLAHE + contrast + bilateral: **`4/20` flips** (`0.20`), accuracy `0.90 -> 0.70`, Macro F1 `0.70`, `mean |Δp| = 0.20064`, `max |Δp| = 0.739054` (**FAIL**).
  - `shades_of_gray` + LAB CLAHE + contrast + bilateral: **`4/20` flips** (`0.20`), accuracy `0.90 -> 0.70`, Macro F1 `0.70`, `mean |Δp| = 0.185211`, `max |Δp| = 0.729764` (**FAIL**).
  - `clahe_only` (`whiteBalance="none"`, `denoiseMethod="none"`): `0/20` flips, accuracy `0.90 -> 0.90`, `mean |Δp| = 0.06651 > 0.05` (**FAIL**).
- **Decision:** `appliedToClassifier` remains permanently **`false`**; OpenCV preprocessing is integrated strictly as a visual inspection/alignment pipeline (**Category 3: `Integrated — Pretrained / Deterministic Pipeline`**).

### 5.3 SAM2.1 Hiera Tiny Feasibility Gate & Integration
- **Model & Supply Chain:** `facebook/sam2.1-hiera-tiny` @ `de431c4043854a71d8101e17995dfe596bf101a5` (`apache-2.0`), `model.safetensors` SHA-256 `48c14467e5cf9e51870511feb72c89688e82dd74523142c0538b663e193ac2a7`, `trust_remote_code=False`, `transformers==4.57.6`.
- **Benchmarks (`artifacts/v03/sam2/sam2_benchmark.json`):**
  - Cached cold-start load `0.039 s`; resident RAM with `M1`+`M3`+`SAM2.1` `896.95 MB`; peak RSS **`1,847.59 MB`**.
  - Warm prompt latency on `coralscapes_demo_site23.png` (`2048x1024`, `sam2_max_dim=1024`): point `1,198.3 ms`, bbox `1,184.62 ms`, point+bbox `1,193.11 ms` (~`1.2 s`; cold point `1,223.5 ms`). D1 `224x224` patches: `1,512.63 ms` & `1,558.62 ms` (~`1.5 s`).
- **Gate & Integration:** **PASSED** (`<30s`, `safetensors`, fits RAM budget). Implemented `backend/app/services/sam2_segmentation.py` (`POST /api/v1/uploads/{upload_id}/segment-sam2`, normalized prompt rescaling + nearest-neighbor mask upsampling, `hardCoralConfirmed=true` still mandatory) and `frontend/src/components/Sam2PromptPanel.tsx`. Assigned **Category 3: `Integrated — Pretrained / Deterministic Pipeline`**; `enable_sam2_segmentation` defaults safely to `False` in `.env.example`/`config.py` until explicitly enabled with cached weights.

### 5.4 M1 Verification Totals
- `.venv/bin/python -m pip check`: **0 broken** (exit `0`)
- `.venv/bin/python -m unittest discover -s tests -v`: **`8/8` passed** (exit `0`)
- `cd backend && ../.venv/bin/python -m pytest -v`: **`39/39` passed** (exit `0`)
- `cd frontend && npx tsc --noEmit`: **`0` errors** (exit `0`)
- `cd frontend && npm test`: **`20/20` passed** (exit `0`)
- `cd frontend && npm run build`: **built cleanly** (exit `0`)
- OpenAPI parity (`docs/openapi.json`): **`MATCH: True` (`15` paths)**
