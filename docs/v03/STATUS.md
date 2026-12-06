# ReefGuard AI v0.3 — Execution Status Ledger

**Branch:** `feature/original-model-alignment` (branched from `v0.2.1-semester1` @ `82eb686`)  
**Started (UTC):** 2026-12-06T12:27:00Z  
**Active Milestone:** `M6` (Phase 8 Final Audit) **PASSED (2026-12-06T14:27:00Z)** — Gate 1 & Gate 2 Clean

---

## 1. Milestone & Phase Ledger

| Milestone | Scope | Status | Notes / Artifacts |
|---|---|---|---|
| **M0** | R1 Baseline Verification & `docs/v03/` Documentation Foundation | **PASSED (2026-12-06)** | Clean checkout `82eb686` verified; all 8 `docs/v03/` files created; zero source/test mutations. |
| **M1** | Phase 1: Foundation (`0002` migration, `config`, `capabilities`), OpenCV Preprocessing & SAM2.1 Gate | **PASSED (2026-12-06)** | `0002_v03_extensions` verified on SQLite + PG16 (`14` existing surveys preserved); `opencv-python-headless==5.1.0.95` & `facebook/sam2.1-hiera-tiny` (`de431c4043854a71d8101e17995dfe596bf101a5`) benchmarked (`artifacts/v03/preprocessing/compat_results.json`, `artifacts/v03/sam2/sam2_benchmark.json`); OpenAPI `15` paths parity `True`. |
| **M2** | Phase 2: NOAA Historical Audit & Leak-Free PyTorch LSTM SST Forecasting | **PASSED (2026-12-06)** | 3 NOAA stations (`15,312`–`15,313` days, `100%` coverage); 60-day purge gaps; 2-layer `hidden=64` LSTM (`models/v03/lstm/model.safetensors`, `394ad282...`); beats persistence & DOY climatology on `8/9` station-horizons (mean MAE `0.3737°C` vs `0.6058°C` persistence vs `0.6778°C` DOY clim); Category 2 (experimental SST trajectory only). |
| **M3** | Phase 3: BCO-DMO 773466 Audit & Leak-Free XGBoost + `TreeExplainer` SHAP | **PASSED (2026-12-06)** | BCO-DMO 773466 v2 (`CC-BY-4.0`, `41,361` raw -> `17,368` `(Site_ID, Date)` events); excluded 24 archive summary cols + proxies; `models/v03/xgboost/model.ubj` (`418e0e88...`) + `TreeExplainer` (`8.66e-06` max additivity error); site-grouped ROC-AUC `0.8968` (5-fold CV `0.9042±0.0088`), strict site-disjoint `>=2016` ROC-AUC `0.8294`; **blocked for live Indian stations** -> Category 4 (Research-Only). |
| **M4** | Phases 4 & 5: YOLO11 Coral Detection & EfficientNetV2-S Taxonomy | **PASSED (2026-12-06)** | Phase 4: `CoralVision` rejected; `NMFS-OSI` ICRA specialist (`cbef406b...`) `0` dets on `site23`; `LibreYOLO/coral-lwptl` (`11` seq-disjoint clusters) `YOLO11n` `.onnx` (`c243226e...`, `45.98 ms` CPU) scored `mAP50=0.3914`, `R=0.3879` (`<0.45` gate) -> gated (`enable_coral_detection=False`, Category 4). Phase 5: `ReefNet` (`CC-BY-NC-SA-4.0`, `41/42` leakage) rejected; `EPFL-ECEO/coralscapes` (`27`/`3`/`5` dive sites) 4-class morphology `EfficientNetV2-S` (`d5105b05...`, `37.26 ms` CPU) achieved Test Acc `0.7599`, Macro F1 `0.6586` -> **PASSED** (Category 2, eligible for M5). |
| **M5** | Phases 6 & 7: ViT Visual XAI, Copernicus Feasibility & Unified Integration | **PASSED (2026-12-06)** | Phase 6A: `VisionClassifier` `eager` parity `max |Δp| = 4.1723e-07 <= 1e-5` (`20/20`), Gradient-Weighted Attention Rollout (`14x14`) distinct across `CORAL` vs `CORAL_BL` (`max cos_sim = 0.952212 < 0.99`, `min L1 = 0.031915`), `446.32 ms` mean CPU, `1,700.28 MB` peak RSS -> Category 3 (`enable_vit_xai=True`). Phase 6B: Copernicus `GLOBAL_ANALYSISFORECAST_PHY_001_024` STAC `200`, `copernicusmarine==2.5.2` dry-run compatible (`numpy==2.4.6`), blocked by missing credentials (`enable_copernicus=False`, `CREDENTIALS_REQUIRED`) -> Category 6. Phase 7: OpenAPI regenerated (`21` paths), `evidence-v2` invariant, `/research` route, `SurveyRecord`/PDF v0.3 sections integrated. |
| **M6** | Phase 8: Full Regression, Live E2E, Screenshots & Final `audit/v03/` Deliverables | **PASSED (2026-12-06)** | Gate 1 & Gate 2 passed (`81/81` backend pytest, `8/8` root unittest/pytest, `25/25` frontend Vitest, `0` TS errors, `vite build` OK, OpenAPI `21` paths parity `True`, `pip check` `0` broken); live `127.0.0.1:18000` headless Chrome CDP (`1440×900` & `390×844`) `0` errors / `0` overflow across 14 checks, `15` PNGs in `audit/v03/screenshots/`, `T21_TRACKED_CLEAN=True`, and all `audit/v03/` deliverables finalized. |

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

---

## 6. M2 Execution Log — Phase 2 NOAA Historical Audit & PyTorch LSTM SST Forecasting (`2026-12-06`)

- **NOAA Virtual Station Historical Audit (`artifacts/v03/lstm/noaa_historical_audit.json`):** Audited all 3 Indian stations via `app.services.climate.parse_noaa_station_text`:
  - `lakshadweep`: `15,312` daily rows (`1985-01-01`..`2026-12-03`, SHA-256 `dbed6d98...`), `100.0%` calendar coverage, `0` gaps/duplicates/sentinels, `15,223` valid `L=60, H={7,14,30}` windows.
  - `gulf_of_kutch`: `15,313` daily rows (`1985-01-01`..`2026-12-04`, SHA-256 `331870db...`), `100.0%` coverage, `0` gaps/duplicates/sentinels, `15,224` valid windows.
  - `gulf_of_mannar`: `15,312` daily rows (`1985-01-01`..`2026-12-03`, SHA-256 `774b2019...`), `100.0%` coverage, `0` gaps/duplicates/sentinels, `15,223` valid windows.
  - Verified `First Valid DHW Date: 1985-03-25` and `First Valid BAA Date: 1985-03-31` across all 3 stations.
- **Leak-Free Dataset & Model (`models/v03/lstm/config.json`, `artifacts/v03/lstm/evaluation_summary.json`):**
  - Strict `freq='D'` reindex, `60`-day lookback, `{7, 14, 30}`-day horizons, **60-day purge gaps** between splits (`Train`: `1985-01-01`..`2014-02-11`, `31,635` windows; `Val`: `2014-04-13`..`2020-07-08`, `6,570` windows; `Test`: `2020-09-07`..`2026-12-03`, `2,190` windows/station), train-only scaler.
  - Trained 2-layer `hidden_size=64` PyTorch LSTM (`dropout=0.15`, `input_dim=9`, `seed=42`, `direct` mode selected at epoch 24 val MSE `0.205197`) in `382.52 s` (peak RSS `1,236.53 MB`). Exported `models/v03/lstm/model.safetensors` (SHA-256 `394ad282ce21103ef805784b279e18381a8425c47db96a67745b8b28a00750f6`).
- **Held-Out Evaluation vs Baselines:** Beats both last-value persistence and train-only DOY climatology on **`8/9` station-horizons** (mean LSTM MAE **`0.3737°C`** vs Persistence `0.6058°C` vs DOY Climatology `0.6778°C`; only exception is `lakshadweep` 7d MAE `0.2590°C` vs persistence `0.2534°C`).
- **Gate Decision:** **PASSED** — Category 2 (**`Integrated — Custom Trained & Validated`**), strictly scoped as experimental regional SST trajectory forecasting (`GET /api/v1/regions/{region_id}/forecast` + `SstForecastPanel.tsx`), never validated coral bleaching prediction.

---

## 7. M3 Execution Log — Phase 3 BCO-DMO 773466 Audit & XGBoost + SHAP (`2026-12-06`)

- **Dataset Audit (`artifacts/v03/xgboost/bcodmo_audit.json`):** Audited BCO-DMO 773466 v2 CSV (`CC-BY-4.0`, `16,772,400` B, SHA-256 `78cc014b1e7887f26f4c44a40d4d9213212f3c6217541c6a1b69e723b61bfacb`, `1980-06-15`..`2020-08-15`; ERDDAP serves v1 only). Aggregated `41,361` raw rows to **`17,368` labeled `(Site_ID, Date)` survey events** (`11,068` unique sites; `60.88%` multi-row events; `51` Indian events). Excluded `24` full-archive 1982–2020 CoRTAD summary columns + `15` proxy/ID columns (`Percent_Bleaching`, `Bleaching_Level`, comments, `Percent_Cover`, `Substrate_Name`, IDs). Task: retrospective `Percent_Bleaching >= 10.0%` (`5,002` positive = `28.8%`).
- **Training, Evaluation & SHAP (`models/v03/xgboost/metadata.json`, `artifacts/v03/xgboost/eval_metrics.json`):**
  - Trained `xgboost==3.2.0` (`hist`, `max_depth=4`, `scale_pos_weight=2.5021`, `best_iteration=799`) in `21.84 s` (peak RSS `338.4 MB`), saved as `models/v03/xgboost/model.ubj` (SHA-256 `418e0e8879045a91572f2de16c8c381437ea961f35c0447acb3457512a10b032`).
  - **5-Fold Site `GroupKFold`:** ROC-AUC **`0.9042 ± 0.0088`**, PR-AUC `0.8059 ± 0.0151`, Macro F1 `0.8125 ± 0.0107`, Brier `0.1168`.
  - **80/20 Site Holdout (`3,471` events):** ROC-AUC **`0.8968`**, PR-AUC `0.7828`, Macro F1 `0.8066`, Brier `0.1268` (vs Logistic `0.7589`, Dummy `0.5000`).
  - **Chronological `>=2016`:** All `2,771` events ROC-AUC `0.8074`; **Strict site-disjoint `>=2016` (`1,301` unseen-site events)** ROC-AUC **`0.8294`**, PR-AUC `0.7246`, Macro F1 `0.7730`, Brier `0.1496`.
  - **SHAP Verification:** `.ubj` reload probability max diff **`0.0`**; `shap.TreeExplainer` (`shap==0.51.0`, `base_value=0.086446`) max additivity error **`8.66e-06`** (mean `1.13e-06`). Top features: `Depth_m` (`0.5031`), `Longitude_Degrees` (`0.4916`), `TSA_DHW` (`0.4578`), `Temperature_Kelvin` (`0.3810`).
- **Gate Decision:** **BLOCKED FOR LIVE INDIAN STATIONS -> Category 4 (`Experimental / Research-Only (Gated — Not Live Integrated)`)**: Live NOAA `.txt` feeds lack benthic/site fields (`Depth_m`, `Exposure`, `Turbidity`, `Cyclone_Frequency`, `Distance_to_Shore`, `Windspeed`) and differ from CoRTAD 4 km weekly Kelvin/TSA/SSTA definitions (plus informative `Depth_m` missingness: `69.2%` bleaching when `NaN` vs `24.8%` recorded). Exposed strictly via Research Evaluation endpoints (`/api/v1/research/bleaching-risk/...`) and `BleachingRiskShapPanel.tsx`.

---

## 8. M4 Execution Log — Phases 4 & 5 YOLO11 Detection & EfficientNetV2-S Morphology (`2026-12-06`)

### 8.1 Phase 4 — Coral Detection Audit & Sequence-Grouped `YOLO11n` (`artifacts/v03/detection/`)
- **Candidate Dataset & Model Audits (`coral_detection_audit.json`):**
  - `USTP-CoralVision/CoralVision-AI-Datasets`: **REJECTED** (images gitignored/absent, ~3x Roboflow pre-augmentation, cross-split leakage `115` train∩valid / `64` train∩test / `20` valid∩test in v2, duplicate class names).
  - `NMFS-OSI/yolo11m-esa-coral-icra-detector` (`cbef406b4057be578c5f0d18a9690d35c3e40df4`, `agpl-3.0`, `.onnx` SHA-256 `3c1e73f8...`, `1,035.0 ms` CPU): single-species `Isopora crateriformis` (`nc=1`) specialist; `0` detections `>=0.25` on `coralscapes_demo_site23.png` (max conf `0.1809`) -> Category 6 (`Blocked / Deferred`, specialist only).
  - `LibreYOLO/coral-lwptl` (`e31fb6baf7481f11ce7abfea7826903f22ce285f`, `CC-BY-4.0`, `594` images): `118` adjacent `IMG_xxxx` camera frames leaked across default splits -> re-split into `11` sequence-disjoint clusters (`437` train / `60` val / `97` test) and collapsed to 1-class `hard_coral`.
  - Generic COCO `yolo11n.pt`: Category 7 (`Rejected / Unsubstantiated`).
- **Bounded Training & Evaluation (`yolo11_coral_eval.json`):**
  - Trained `YOLO11n` in isolated `experiments/.venv-train` (`15` epochs, `imgsz=640`, `1,677.41 s`, peak RSS `3,428.8 MB`), `.pt` SHA-256 `ca6af096...` exported to `models/v03/detection/yolo11n_coral_grouped.onnx` (SHA-256 `c243226e2684ea9410b91ab486304a24f3108fe9d9fb6bc4ccbe565d4c35f947`, `45.98 ms` mean CPU latency).
  - Sequence-grouped held-out test (`97` imgs / `2,297` boxes): **`P = 0.5097`**, **`R = 0.3879`**, **`mAP50 = 0.3914`**, **`mAP50-95 = 0.2482`** (`< 0.45` `mAP50`/recall gate; ONNX `conf>=0.25` `TP=855, FP=695, FN=1442`).
- **Gate Decision:** **GATED (`enable_coral_detection = false`)** -> Category 4 (**`Experimental / Research-Only (Gated — Not Live Integrated)`**).

### 8.2 Phase 5 — Coral Taxonomy Audit & `EfficientNetV2-S` Morphology (`artifacts/v03/taxonomy/`)
- **Candidate Audits (`taxonomy_audit.json`):**
  - `ReefNet/ReefNet-1.0` (`2a9c3f1f...`) & `BobDerBaum/reefnet_species_images` (`924117ab...`): rejected for live integration (`Growthform` 100% null, `41/42` source leakage across default splits, `CC-BY-NC-SA-4.0` NonCommercial license).
  - `EPFL-ECEO/coralscapes` (`ce6fa7f56460e1a8f683e4d73b2858145cf70020`, `Apache-2.0`): official dive-site-disjoint splits (`27` train / `3` val / `5` test dive sites) selected at **4-class morphology level** (`branching`, `massive_meandering`, `other_coral`, `table_acropora`), avoiding unsupported species claims.
- **Training & Evaluation (`efficientnet_taxonomy_eval.json`):**
  - Fine-tuned `torchvision.models.efficientnet_v2_s` (`10` epochs, `1,560.94 s`, peak RSS `2,698.8 MB`), exported `models/v03/taxonomy/efficientnetv2s_coral_morphology.safetensors` (SHA-256 `d5105b0569f3ecfb26cebc2326397003bd8d17c4cfc72635b388363c8468916d`), **`37.26 ms`** single-crop CPU latency.
  - Dive-site-disjoint test (`1,362` crops): **Accuracy `0.7599`**, **Macro F1 `0.6586`** vs Majority Dummy (`0.3238` / `0.1223`) and Frozen Linear Probe (`0.6725` / `0.5698`); threshold `0.55` covers `94.49%` at `0.7778` selective accuracy (`"Unresolved / low confidence"` below threshold).
- **Gate Decision:** **PASSED** (`enable_species_taxonomy = true` eligible for `M5`, morphology-level on confirmed hard-coral ROIs only) -> Category 2 (**`Integrated — Custom Trained & Validated`**).

---

## 9. M5 Execution Log — Phases 6 & 7 ViT Visual XAI, Copernicus Feasibility & Unified Integration (`2026-12-06`)

### 9.1 Phase 6A — ViT Visual Explainability (`artifacts/v03/xai/vit_xai_eval.json`)
- **Attention Implementation & Parity:** Updated `VisionClassifier.load()` to load `M1` with `attn_implementation="eager"` (since default `sdpa` returns `attentions=None`). On all `20` D1 test patches, `eager` vs `sdpa` probability parity measured **`max |Δp| = 4.1723e-07 <= 1e-5`** with **`20/20` label agreements**.
- **Class-Conditional Attribution:** Implemented Gradient-Weighted Attention Rollout (`backend/app/services/vit_xai.py`) over `14x14` patch tokens (`12` layers × `12` heads) inside `VisionClassifier.run_exclusive`. Across all 20 D1 samples, `CORAL` vs `CORAL_BL` maps are strictly distinct (`mean cos_sim = 0.815498`, `max cos_sim = 0.952212 < 0.99`, `min L1 = 0.031915 > 0`, `mean L1 = 0.11066`).
- **Performance & Gate:** CPU latency mean **`446.32 ms`** (median `490.91 ms`, P95 `551.51 ms`), peak RSS **`1,700.28 MB`**. **PASSED** (`enable_vit_xai=True`) -> Category 3 (**`Integrated — Pretrained / Deterministic Pipeline`**). Saved 4 sample overlay PNGs in `artifacts/v03/xai/`.

### 9.2 Phase 6B — Copernicus Marine Service Feasibility (`artifacts/v03/copernicus/copernicus_audit.json`)
- **Product & Resolution Audited:** `GLOBAL_ANALYSISFORECAST_PHY_001_024` (`cmems_mod_glo_phy-cur_anfc_0.083deg_P1D-m`, variables `uo`, `vo`, `thetao`, `so`; `1/12°` / `~9 km` horizontal resolution, `50` depth levels `0.49 m–5728 m`, `Copernicus Marine Service License`).
- **Probes & Dependency Check:** Public STAC metadata (`42,458` B) and product landing page both returned HTTP `200`; `copernicusmarine==2.5.2` `pip install --dry-run` exited `0` (compatible with `numpy==2.4.6`, pulling `48` extra packages).
- **Gate Decision:** **BLOCKED** (`enable_copernicus=False`, `status="blocked"`, `errorCode="CREDENTIALS_REQUIRED"`) -> Category 6 (**`Blocked / Deferred (Data, Compute, License, or API Constraint)`**); no credentials or synthetic ocean current data bundled.

### 9.3 Phase 7 — Unified Modular Integration
- **Backend & OpenAPI:** Wired all gate-passed M1–M5 routers/services and capability flags (`backend/app/config.py`, `backend/app/services/capabilities.py`); regenerated `docs/openapi.json` (**`21` paths** under `/api/v1`).
- **`evidence-v2` & PDF Invariance:** Preserved `RULE_VERSION = "evidence-v2"` in `backend/app/services/evidence.py` with zero unified reef health score. Extended `SurveyRecord` and `backend/app/services/pdf_report.py` to render saved `preprocessing`, `xai`, `taxonomy`, and `detection` provenance strictly from persisted records without rerunning inference.
- **Frontend:** Integrated live capabilities gating across `/analysis/new`, `/climate`, `/history/:id`, `/about`, and the dedicated `/research` route (`ResearchPage.tsx`) with zero dead controls.

---

## 10. M6 Execution Log — Phase 8 Comprehensive Verification, Screenshots & Final Audit (`2026-12-06T14:27:00Z`)

### 10.1 Phase 8 Test Additions & Challenger Repairs
- **Backend Phase 8 & Challenger Suites:** Added `backend/tests/test_v03_e2e_phase8.py` (`4/4` tests covering capability isolation, `503` error envelopes, `freq='D'` + `>=30d` purge-gap leakage checks, `0002` Alembic `upgrade/downgrade/upgrade` + `v0.2.1` survey compatibility, and full `MODEL_OFFLINE=true` E2E workflow) and `backend/tests/test_v03_challenger_probes.py` (`7/7` tests). Repaired the Gate 2 80-class COCO ONNX output shape validation bug in `backend/app/services/coral_detection.py` and re-verified (`0` xfails, `0` remaining critical/major issues).
- **Frontend Integration Suite:** Added `frontend/src/__tests__/v03_integration.test.tsx` (`5/5` tests covering OpenCV preprocessing & reset, SAM2.1 prompt panel, XAI/Taxonomy toggles, zero dead YOLO buttons, `SstForecastPanel`, `BleachingRiskShapPanel`, `AboutPage` 7-category registry, and `v0.2.1` legacy survey compatibility).

### 10.2 Final Canonical Gate 1 & Gate 2 Verification Totals
- `.venv/bin/python -m pip check`: **exit `0`** (`No broken requirements found.`)
- `.venv/bin/python -m unittest discover -s tests -v`: **`8/8` passed** (`0.000s`, exit `0`)
- `.venv/bin/python -m pytest tests -v`: **`8/8` passed** (`0.02s`, exit `0`)
- `cd backend && ../.venv/bin/pytest -v`: **`81 passed, 0 failed, 0 xfailed, 0 skipped`** (`58.50s`, exit `0`)
- OpenAPI parity (`docs/openapi.json`): **`MATCH: True PATHS: 21`** (exit `0`)
- `cd frontend && npx tsc --noEmit`: **`0` TypeScript errors** (exit `0`)
- `cd frontend && npm test`: **`9` test files / `25/25` Vitest passed** (`2.37s`, exit `0`)
- `cd frontend && npm run build`: **built cleanly** (`dist/`, `2.54s`, exit `0`)

### 10.3 Live Single-Origin E2E, Headless Chrome Visual Audit & `T21` Hygiene
- Executed live single-origin server (`127.0.0.1:18000`, `SERVE_FRONTEND=true MODEL_OFFLINE=true`), verifying `/api/v1/health`, `/api/v1/capabilities`, `/api/v1/research/bleaching-risk/evaluation`, Survey 1 (`coralscapes_demo_site23.png` + `1,490,270` B `%PDF-` export), and Survey 2 (`FFS-B012_2019_41_703.PNG` -> `CORAL_BL`).
- Headless `/usr/bin/google-chrome` CDP verified all 14 desktop (`1440×900`) and mobile (`390×844`) route/viewport checks with **`0` console errors**, **`0` JS exceptions**, **`0` HTTP `>=400` errors**, and **`0` horizontal overflow**, saving **`15` PNG screenshots** to `audit/v03/screenshots/`.
- Git secrecy & hygiene (`T21`): **`T21_TRACKED_CLEAN=True`** (zero weights, datasets, `.venv`, `.env`, SQLite DBs, or `references/` tracked).
- Finalized `audit/v03/` pack (`FINAL-AUDIT.md`, `ACCEPTANCE-MATRIX.md`, `ORIGINAL-PROPOSAL-COMPARISON.md`, `TRAINING-RESULTS.md`, `MODEL-EVALUATION.json`, `DATASET-AUDIT.md`, `BENCHMARKS.md`, `KNOWN-LIMITATIONS.md`, `screenshots/`).
