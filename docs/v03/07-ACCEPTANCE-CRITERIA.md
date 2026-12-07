# ReefGuard AI v0.3 / v0.4 — Verification & Acceptance Criteria

**Contract:** Every `v0.2.1` baseline check (`T01`–`T25`) MUST continue passing without regression, every `v0.3` gate (`V01`–`V20`) MUST remain verified, and every remaining-module gate (`M1`–`M5`: YOLO11/SAM2.1, NOAA-CRW XGBoost+SHAP, Copernicus Marine, Auth/RBAC, E2E CDP) MUST pass on the target machine with recorded logs and visual artifacts.

---

## 1. Retained `v0.2.1` & `v0.3` Regression Gates (`T01`–`T27`)

- **`T01`–`T22` (P0):** Startup/degraded health, EXIF orient+strip upload validation, invalid upload rejection, ROI pixel math, pinned safetensors `M1` load (`trust_remote_code=False`), real inference, `<0.70` review threshold & `hardCoralConfirmed=true`, repeat determinism, NOAA live/schema-drift/offline/no-cache/date logic, provenance separation, PG16 restart persistence, partial survey handling, Leaflet map, Recharts null-gap charts, `1440/1024/390` responsiveness, `ErrorEnvelope`, `T21` Git secrecy, `T22` AGPL-3.0 notices — **ALL PASSED**.
- **`T23`–`T25` (P1 Retained):** `M3` SegFormer segmentation (`1024px` cap, 13-class allowlist), ReportLab PDF export (no rerun), external NOAA 4-Month Outlook cache/refresh — **ALL PASSED**.
- **`T26` (Auth):** **PASSED (`v0.4` M4)** — Argon2id hashing, PyJWT HS256 + `auth_sessions` revocation, open `researcher` self-registration, bootstrapped/admin-promoted `administrator`, sliding-window rate limiting (`429`), `0004_auth_and_ownership` migration preserving all pre-auth records, `<AuthorizedImage />`, and cross-user isolation across surveys, uploads, artifacts, and PDFs.
- **`T27` (XAI):** **PASSED (`v0.3` M5)** — Gradient-Weighted Attention Rollout (`V14`–`V15`).

---

## 2. `v0.3` Verification Matrix (`V01`–`V20`)

| ID | Milestone | Requirement / Gate | Pass Criterion | Status |
|---|---|---|---|---|
| **V01** | `v0.3 M1` | Dependency & `.venv` integrity | `pip check` == 0 broken; conflicting packages isolated in `experiments/.venv-train` | **PASSED** |
| **V02** | `v0.3 M1` | Alembic `0002_v03_extensions` | `upgrade head` -> `downgrade -1` -> `upgrade head` passes on both SQLite and PG16; `v0.2.1` rows intact | **PASSED** |
| **V03** | `v0.3 M1` | Capabilities & non-degrading `/health` | `GET /api/v1/capabilities` accurate; disabled optional modules return `503` `ErrorEnvelope` | **PASSED** |
| **V04** | `v0.3 M1` | OpenCV underwater preprocessing | Original upload unmutated; lossless `preprocessed_preview` PNG + config saved; UI toggle & Reset work | **PASSED** |
| **V05** | `v0.3 M1` | Preprocessing classifier guardrail | `preprocess_compat.py` records D1 flip rate; `appliedToClassifier=false` enforced | **PASSED** |
| **V06** | `v0.3 M1` | SAM2.1 feasibility & promptable masks | Safe weight check + CPU benchmark (`~1.2s`); point/box prompts rescale cleanly; `hardCoralConfirmed=true` enforced | **PASSED** |
| **V07** | `v0.3 M2` | NOAA historical audit | All 3 stations audited (`15,312`–`15,313` rows, `100%` coverage, `First Valid DHW/BAA Date`) | **PASSED** |
| **V08** | `v0.3 M2` | LSTM leak-free splits & scaling | Automated tests verify `freq='D'`, zero target `bfill`, `60d` purge gap, train-only scaler | **PASSED** |
| **V09** | `v0.3 M2` | LSTM held-out evaluation & serialization | `safetensors` saved/reloaded; mean MAE `0.3737°C`, beats baselines on `8/9` station-horizons | **PASSED** |
| **V10** | `v0.3 M3` | BCO-DMO 773466 audit & leakage check | Same-`(Site_ID, Date)` grouping verified; proxy columns excluded; `CC-BY-4.0` documented | **PASSED** |
| **V11** | `v0.3 M3` | XGBoost grouped+chronological eval & `.ubj` reload | Site-holdout ROC-AUC `0.8968`, site-disjoint `>=2016` `0.8294`; `.ubj` reload `max_diff=0.0` | **PASSED** |
| **V12** | `v0.3 M3` | Genuine `shap.TreeExplainer` output | Additivity error `8.66e-06` (`< 1e-4`); preserved strictly under `/research` | **PASSED** |
| **V13** | `v0.3 M4` | YOLO11 & EfficientNetV2-S audit/gates | `EfficientNetV2-S` passed (`0.7599` acc, `0.6586` Macro F1); `YOLO11n` gated off (`mAP50=0.3914 < 0.45`) | **PASSED** |
| **V14** | `v0.3 M5` | ViT XAI eager-vs-sdpa parity | `max |Δp| = 4.1723e-07 <= 1e-5` across 20/20 samples | **PASSED** |
| **V15** | `v0.3 M5` | Class-conditional ViT attribution | `14x14` distinct maps (`CORAL` vs `CORAL_BL`), `xai_heatmap` rendered in UI & PDF without rerun | **PASSED** |
| **V16** | `v0.3 M5` -> `v0.4 M3` | Copernicus Marine integration | Upgraded from feasibility stub to full `copernicusmarine` + `xarray` + PG16 `0003` + UI charts (`uo`/`vo`, `thetao`, `so`) | **PASSED** |
| **V17** | `v0.3 M5` | `evidence-v2` & OpenAPI parity | `RULE_VERSION="evidence-v2"` preserved; `docs/openapi.json` matches `create_app().openapi()` (`31` paths) | **PASSED** |
| **V18** | `v0.3 M6` -> `v0.4 M5` | Offline / degraded E2E resilience | `MODEL_OFFLINE=true SERVE_FRONTEND=true` runs end-to-end against PG16 cleanly | **PASSED** |
| **V19** | `v0.3 M6` -> `v0.4 M5` | UI & mobile visual audit | `audit/v04/screenshots/` captured at `1440x900` and `390x844` with `0` console/JS/HTTP errors and `0` horizontal overflow | **PASSED** |
| **V20** | `v0.3 M6` -> `v0.4 M5` | Git hygiene & final audit pack | `T21` clean; `audit/v04/{FINAL-REPORT.md,MODEL-EVALUATION.json,screenshots/}` complete | **PASSED** |

---

## 3. `v0.4` Remaining-Module Acceptance Gates (`M1`–`M5` on `feature/remaining-module-completion`)

| Gate | Module / Phase | Pass Criterion | Status |
|---|---|---|---|
| **RM-1** | Phase 1: YOLO11 Investigation, Coralscapes Pipeline & SAM2.1 Workflow | Root-cause report (`artifacts/v03/yolo11_coral/investigation_report.md`), Coralscapes connected-component extraction + train-only pseudo-label leakage guard (`test_yolo11_coralscapes_pipeline.py`), Colab/external-GPU script & notebook (`experiments/v03/yolo11_coral_colab.ipynb`), 114-LetterBox ONNX parity (`mean IoU=0.999988`), and `YOLO11 -> SAM2.1 -> Confirmed ROI -> ViT -> Morphology -> XAI -> PDF` UI/API flow; `ENABLE_CORAL_DETECTION=false` preserved until external GPU weights exceed `mAP50>=0.45 && Recall>=0.45`. | **PASSED** *(External GPU execution honestly documented as CPU-host blocker)* |
| **RM-2** | Phase 2: NOAA CRW v3.1 XGBoost + SHAP & LSTM Bleaching Investigation | BCO-DMO + PacIOOS/OceanWatch ERDDAP `0.05°` matching (`5,987` events, `0` future leakage), single shared contract (`backend/app/services/noaa_crw_features.py`, parity `max_diff=0.0`), benchmarks vs Dummy & Logistic across CV/holdout/chrono/Indian subset (`eval_metrics.json`), `TreeExplainer` SHAP (`4.75e-06` additivity), strict `422`/`503` missing-input rejection, UI panel on `/research`, and empirical LSTM non-integration verdict (`DO_NOT_INTEGRATE_LSTM_BLEACHING_FORECAST`). | **PASSED** |
| **RM-3** | Phase 3: Copernicus Marine Service Integration | `copernicusmarine==2.5.2` + `xarray` + `netCDF4` + `h5netcdf` installed (`pip check == 0`), Alembic `0003_copernicus_marine`, verified non-spoofable readiness machine, live authenticated subsets cached for all 3 Indian stations (`90` rows through `2026-12-06`), and independent `CopernicusPanel` charts on `/climate`. | **PASSED** |
| **RM-4** | Phase 4: Authentication, RBAC & Multi-User Ownership Isolation | Alembic `0004_auth_and_ownership` preserving all `15` pre-auth surveys / `23` uploads / `83` artifacts, Argon2id hashing, PyJWT HS256 + `auth_sessions` revocation, sliding-window rate limiting (`429`), CLI `bootstrap-admin`, cross-user `403` isolation, `<AuthorizedImage />`, and protected React routes. | **PASSED** |
| **RM-5** | Phase 5: Final Integration & Live CDP E2E Verification | Full regression suites (`8/8` root, `113/113` backend, `43/43` Vitest, `0` TS errors, OpenAPI `31` paths parity), verified artifact manifests, `scripts/e2e_browser_verify.py` live PG16 desktop & mobile CDP E2E (`0` errors, `0` overflow), and `audit/v04/FINAL-REPORT.md`. | **PASSED** |
