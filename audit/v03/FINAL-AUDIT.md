# ReefGuard AI v0.3 — Final Engineering Audit Report

**Audit Date:** 2026-12-06 (Final Pass Timestamp: `2026-12-06T14:27:00Z`)  
**Branch:** `feature/original-model-alignment` (branched from `v0.2.1-semester1` @ `82eb686`)  
**Overall Verdict:** **PASS (Gate 1 & Gate 2 Clean — 0 Remaining Critical or Major Issues)**

---

## 1. Executive Summary

ReefGuard AI `v0.3` aligns the stable `v0.2.1` Semester I modular monolith (`FastAPI + PostgreSQL 16 + React/Vite/TS`) with the academic project proposal by empirically auditing, training, evaluating, and modularly gating every proposed AI/ML pipeline on the target CPU-only host (`12th Gen Intel Core i5-12500H`, 15 GiB RAM). All `v0.2.1` regression checks (`T01`–`T25`), `T27` XAI upgrade, and all `20` `v0.3` acceptance gates (`V01`–`V20`) pass with zero fabricated metrics, zero untrusted checkpoints, and clean `T21` Git hygiene.

---

## 2. 7-Category Model Classification Summary (`SPEC.md` §3.2)

| Category | Models / Modules | Disposition Details |
|---|---|---|
| **1. `Production / Baseline Retained (Pretrained Verified)`** | **M1** NOAA ViT (`678da240...`, `AGPL-3.0`), **NOAA CRW 4-Month Outlook** (`CFSv2 v5`), NOAA Virtual Stations (`lakshadweep`, `gulf_of_kutch`, `gulf_of_mannar`) | Retained intact; M1 updated to `attn_implementation="eager"` (`max \|Δp\| = 4.1723e-07 <= 1e-5`). |
| **2. `Integrated — Custom Trained & Validated`** | **`V03-LSTM`** PyTorch SST Forecaster (`394ad282...`, `0.3737°C` mean MAE, beats persistence & DOY clim on `8/9` station-horizons); **`V03-TAX`** `EfficientNetV2-S` 4-class Coral Morphology (`d5105b05...`, dive-site-disjoint Test Acc `0.7599`, Macro F1 `0.6586`) | Live integrated under capability flags (`enable_sst_forecast=True`, `enable_species_taxonomy=True`); LSTM scoped strictly to SST trajectory (not bleaching); Taxonomy scoped to morphology on confirmed ROIs only. |
| **3. `Integrated — Pretrained / Deterministic Pipeline`** | **`V03-PREP`** OpenCV Underwater Preprocessing (`5.1.0.95`, `appliedToClassifier=false`); **`V03-SAM2`** `facebook/sam2.1-hiera-tiny` (`de431c40...`, `model.safetensors`, ~`1.2s` warm); **`V03-XAI`** ViT Gradient-Weighted Attention Rollout (`446.32 ms` mean CPU, `20/20` class-conditional distinct) | Live integrated under `enable_preprocessing=True`, `enable_sam2_segmentation=True`, `enable_vit_xai=True`. |
| **4. `Experimental / Research-Only (Gated — Not Live Integrated)`** | **`V03-XGB`** BCO-DMO 773466 XGBoost + `TreeExplainer` SHAP (`418e0e88...`, site-holdout ROC-AUC `0.8968`, site-disjoint `>=2016` `0.8294`, `8.66e-06` additivity error); **`V03-YOLO`** `LibreYOLO/coral-lwptl` `YOLO11n` `.onnx` (`c243226e...`, `mAP50=0.3914`, `R=0.3879` < `0.45` gate) | `V03-XGB` exposed strictly via `/research` (`live_integration_allowed=false` due to missing benthic predictors); `V03-YOLO` gated off (`enable_coral_detection=False`). |
| **5. `Substituted (Verified Alternative Adopted)`** | **M3** SegFormer-B2 (`c4bf10da...`, `Apache-2.0`, 13-class allowlist) | Retained alongside SAM2.1; `V03-TAX` morphology & `V03-XAI` Attention Rollout also replace ungrounded species/CNN Grad-CAM proposals. |
| **6. `Blocked / Deferred (Data, Compute, License, or API Constraint)`** | **`V03-COP`** Copernicus Marine `GLOBAL_ANALYSISFORECAST_PHY_001_024` (`CREDENTIALS_REQUIRED`); **`V03-YOLO-ICRA`** (`Isopora crateriformis` single-species specialist, `0` dets on `site23`); **`M2-CLS`** (`yolo11n-cls`); **`FR1` Auth (`T26`)** | `enable_copernicus=False` (`status="blocked"`); single-user `127.0.0.1` security boundary retained. |
| **7. `Rejected / Unsubstantiated (Excluded for Scientific/Safety Integrity)`** | Proposal `"Modified ResNet-50 (87%)"`, 4-Class Health (`Healthy/Bleached/Diseased/Dead`), `"Data Fusion Engine / Reef Health Score"`, Generic COCO `yolo11n.pt`, `USTP-CoralVision/CoralVision-AI-Datasets`, `ArniGoyal/.pth`, `prithivMLmods/Coral-Health`, `ReefNet`/`BobDerBaum` live use | Explicitly excluded from runtime and UI. |

---

## 3. Final Canonical Verification Evidence (Gate 1 & Gate 2 Clean)

| Check | Exact Command | Exit Code | Verified Result |
|---|---|---|---|
| **Dependency Integrity** | `.venv/bin/python -m pip check` | `0` | `No broken requirements found.` |
| **Root Unittest** | `.venv/bin/python -m unittest discover -s tests -v` | `0` | **`8 passed`**, `0 failed` (`0.000s`) |
| **Root Pytest** | `.venv/bin/python -m pytest tests -v` | `0` | **`8 passed`**, `0 failed` (`0.02s`) |
| **Backend Pytest** | `cd backend && ../.venv/bin/pytest -v` | `0` | **`81 passed, 0 failed, 0 xfailed, 0 skipped`** (`58.50s`), including `test_v03_e2e_phase8.py` (`4/4`) & `test_v03_challenger_probes.py` (`7/7`) |
| **OpenAPI Parity** | `.venv/bin/python -c "...create_app() == docs/openapi.json..."` | `0` | **`MATCH: True PATHS: 21`** |
| **Frontend TypeScript** | `cd frontend && npx tsc --noEmit` | `0` | **`0` TypeScript errors** |
| **Frontend Vitest** | `cd frontend && npm test` | `0` | **`9 test files passed, 25 tests passed`**, `0 failed` (`2.37s`), including `v03_integration.test.tsx` (`5/5`) |
| **Frontend Build** | `cd frontend && npm run build` | `0` | Built `frontend/dist/` (`index.html` `0.83 kB`, CSS `40.98 kB`, JS `943.89 kB`; `2.54s`) |
| **Git Secrecy (`T21`)** | `git ls-files \| grep -E '\.(safetensors\|ubj\|pt\|pth\|onnx\|sqlite3)$\|^\.env$\|^\.venv\|^models/\|^datasets/\|^artifacts/v03/\|^references/'` | `1` (empty) | **`T21_TRACKED_CLEAN=True`** |

---

## 4. Live Single-Origin E2E & Headless Chrome Audit (`127.0.0.1:18000`)

- **Runtime Setup:** `SERVE_FRONTEND=true MODEL_OFFLINE=true` against isolated temporary SQLite DB (`alembic upgrade head` + seeded NOAA station files + outlook cache, preserving production PG16 `pgdata` untouched).
- **API & Survey Flow:** Verified `/api/v1/health` (`status="ok"`), `/api/v1/capabilities` (exact 10-capability readiness states), `/api/v1/research/bleaching-risk/evaluation` (`liveIntegrationAllowed=false`), Survey 1 (`coralscapes_demo_site23.png` with OpenCV `appliedToClassifier=false`, SAM2 prompt, SegFormer, ViT+XAI, Morphology + `1,490,270` B `%PDF-` export), and Survey 2 (`FFS-B012_2019_41_703.PNG` -> `CORAL_BL`, XAI target `CORAL_BL`, morphology `other_coral`).
- **Headless `/usr/bin/google-chrome` CDP (`1440×900` Desktop & `390×844` Mobile):**
  - `consoleErrors = []` (`0`), `jsExceptions = []` (`0`), `httpErrors = []` (`0` HTTP `>=400`).
  - Horizontal overflow (`scrollWidth > clientWidth`): **`false` across all 14 route/viewport checks** (`/`, `/analysis/new`, `/climate`, `/research`, `/history`, `/history/:id`, `/about`).
  - **Captured Screenshots (`audit/v03/screenshots/`, 15 PNGs):**
    `01-overview-desktop.png`, `02-new-survey-preprocessing-desktop.png`, `03-new-survey-sam2-step2-desktop.png`, `04-climate-lstm-forecast-desktop.png`, `05-research-xgboost-shap-desktop.png`, `06-history-desktop.png`, `07-survey-detail-xai-morphology-desktop.png`, `08-about-capabilities-desktop.png`, `09-overview-mobile.png`, `10-new-survey-mobile.png`, `11-climate-mobile.png`, `12-research-mobile.png`, `13-history-mobile.png`, `14-survey-detail-mobile.png`, `15-about-mobile.png`.
- **Gate 2 Code Review & Challenger Repair:** All review findings (including the 80-class COCO ONNX output shape check bug in `coral_detection.py`) were repaired and re-verified clean (`7/7` challenger probes passed, `0` xfails, `0` remaining critical/major issues).

---

## 5. Complete `audit/v03/` Deliverable Index

- `audit/v03/FINAL-AUDIT.md`
- `audit/v03/ACCEPTANCE-MATRIX.md`
- `audit/v03/ORIGINAL-PROPOSAL-COMPARISON.md`
- `audit/v03/TRAINING-RESULTS.md`
- `audit/v03/MODEL-EVALUATION.json`
- `audit/v03/DATASET-AUDIT.md`
- `audit/v03/BENCHMARKS.md`
- `audit/v03/KNOWN-LIMITATIONS.md`
- `audit/v03/screenshots/` (`15` PNG files)
