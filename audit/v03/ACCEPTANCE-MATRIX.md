# ReefGuard AI v0.3 — Acceptance Matrix (`T01`–`T27` & `V01`–`V20`)

**Verification Timestamp (UTC):** 2026-12-06T14:27:00Z  
**Tree:** `feature/original-model-alignment` (Gate 1 & Gate 2 Final Pass)

---

## 1. Retained `v0.2.1` Regression Checks (`T01`–`T27`)

| Test ID | Priority | Status | Evidence (`v0.3` Final Verification) |
|---|---|---|---|
| **T01**–**T22** | P0 | **PASS** | All `v0.2.1` P0 tests in `backend/tests/test_p0_acceptance_blackbox.py`, `test_api_core.py`, `test_climate_service.py`, `test_real_inference_and_surveys.py`, `test_temporal_geo_pairing.py`, `test_adversarial_regressions.py`, `test_milestone_repairs.py`, `test_spa_serving.py`, and root `tests/` (`8/8`) pass inside the `81/81` backend pytest suite (`0` failed); `T21_TRACKED_CLEAN=True`. |
| **T23**–**T25** | P1 | **PASS** | SegFormer (`M3`), ReportLab PDF export, and external NOAA 4-Month Outlook (`test_p1_features.py`, `ClimatePage.test.tsx`, `SurveyResultView.test.tsx`, live `127.0.0.1:18000` E2E PDF `1,490,270` B) all pass. |
| **T26** auth | P1 | **DEFERRED** | Preserved out of scope for single-user `127.0.0.1` local prototype (`FR1`). |
| **T27** XAI | P1 -> **v0.3** | **PASS** | Implemented and verified in `V14`–`V15` via M1 Gradient-Weighted Attention Rollout (`vit_xai.py`, `artifacts/v03/xai/vit_xai_eval.json`, `test_v03_xai_copernicus.py`). |

---

## 2. `v0.3` Acceptance Criteria (`V01`–`V20`)

| ID | Milestone | Gate / Requirement | Status | Verified Evidence |
|---|---|---|---|---|
| **V01** | `M1` | Dependency & `.venv` integrity | **PASS** | `.venv/bin/python -m pip check` -> `No broken requirements found.` (`0`); `ultralytics` isolated in `experiments/.venv-train` (`experiments/requirements-v03-train.txt`). |
| **V02** | `M1` | Alembic `0002_v03_extensions` | **PASS** | Verified `upgrade -> downgrade -> upgrade` on both SQLite (`test_v03_migrations_and_capabilities.py`, `test_phase8_alembic_0002_v021_backward_compat_and_pdf`) and live PG16 (`14` existing surveys intact). |
| **V03** | `M1` | Capabilities & non-degrading `/health` | **PASS** | `GET /api/v1/capabilities` & `HealthResponse.capabilities` verified (`test_phase8_capability_isolation_and_error_envelopes`); disabled/blocked modules return `503` `ErrorEnvelope` without degrading core `/health`. |
| **V04** | `M1` | OpenCV underwater preprocessing | **PASS** | `POST /uploads/{id}/preprocess` preserves original RGB, saves lossless `preprocessed_preview` PNG + JSON config, enforces `404`/`422` expiry/mismatch (`test_v03_preprocessing.py`, `02-new-survey-preprocessing-desktop.png`). |
| **V05** | `M1` | Preprocessing classifier guardrail | **PASS** | `artifacts/v03/preprocessing/compat_results.json` proved D1 distribution shift (`gray_world`/`shades_of_gray` 4/20 flips, `clahe_only` `mean |Δp|=0.06651 > 0.05`); `appliedToClassifier=false` enforced in code & tests. |
| **V06** | `M1` | SAM2.1 feasibility & promptable masks | **PASS** | `facebook/sam2.1-hiera-tiny` (`de431c40...`, `model.safetensors`, ~`1.2s` warm, `1,847.59 MB` peak RSS) verified in `sam2_benchmark.json` & `test_v03_sam2.py`; coordinate rescale + nearest-neighbor upsample + `hardCoralConfirmed=true` enforced. |
| **V07** | `M2` | NOAA historical audit | **PASS** | `artifacts/v03/lstm/noaa_historical_audit.json` audited all 3 stations (`15,312`–`15,313` rows, `100%` coverage, `First Valid DHW/BAA Date` masked). |
| **V08** | `M2` | LSTM leak-free splits & scaling | **PASS** | `test_v03_lstm_forecast.py` & `test_phase8_leakage_splits_and_artifact_invariants` verify `freq='D'` calendar reindexing, no target `bfill`, `60d` (`>=30d`) purge gaps, and train-only scaler. |
| **V09** | `M2` | LSTM held-out eval & serialization | **PASS** | `models/v03/lstm/model.safetensors` (`394ad282...`) reloaded and evaluated; `0.3737°C` mean MAE beating persistence & DOY climatology on `8/9` station-horizons (`evaluation_summary.json`), labelled SST-only. |
| **V10** | `M3` | BCO-DMO 773466 audit & leakage check | **PASS** | `artifacts/v03/xgboost/bcodmo_audit.json` verified `(Site_ID, Date)` deduplication (`17,368` events), exclusion of 24 full-archive CoRTAD summary cols + 15 proxies, and live-station block. |
| **V11** | `M3` | XGBoost grouped+chrono eval & `.ubj` reload | **PASS** | `eval_metrics.json` reported 5-fold `GroupKFold` (`0.9042±0.0088`), 80/20 site holdout (`0.8968`), and strict site-disjoint `>=2016` (`0.8294`) vs Dummy & Logistic; `.ubj` reload delta `0.0` (`test_v03_xgboost_shap.py`). |
| **V12** | `M3` | Genuine `shap.TreeExplainer` output | **PASS** | Max additivity error `8.66e-06`; global & per-sample SHAP outputs served via `/api/v1/research/bleaching-risk/*` (`05-research-xgboost-shap-desktop.png`), never fabricating live Indian station inputs. |
| **V13** | `M4` | YOLO11 & EfficientNetV2-S audit/gates | **PASS** | `coral_detection_audit.json` & `yolo11_coral_eval.json` gated `YOLO11n` (`mAP50=0.3914 < 0.45`, `enable_coral_detection=False`, COCO 80-class shape check repaired in `coral_detection.py`, `test_v03_challenger_probes.py` `7/7`); `EfficientNetV2-S` morphology (`0.7599` Acc, `0.6586` Macro F1 on `coralscapes` dive-site-disjoint splits) passed & integrated on confirmed ROIs (`test_v03_detection_taxonomy.py`). |
| **V14** | `M5` | ViT XAI eager-vs-sdpa parity | **PASS** | `artifacts/v03/xai/vit_xai_eval.json`: `max |Δp| = 4.1723e-07 <= 1e-5` (`20/20` label agreements); verified in `test_v03_xai_copernicus.py`. |
| **V15** | `M5` | Class-conditional ViT attribution | **PASS** | `14x14` Gradient-Weighted Attention Rollout distinct for `CORAL` vs `CORAL_BL` (`max cos_sim=0.952212 < 0.99`, `min L1=0.031915`), saved as `xai_heatmap` PNG, rendered in UI & PDF (`07-survey-detail-xai-morphology-desktop.png`). |
| **V16** | `M5` | Copernicus Marine feasibility | **PASS** | `artifacts/v03/copernicus/copernicus_audit.json` documented `GLOBAL_ANALYSISFORECAST_PHY_001_024` (STAC `200`, `copernicusmarine==2.5.2` dry-run OK); `enable_copernicus=False` (`blocked`/`CREDENTIALS_REQUIRED`). |
| **V17** | `M5` | `evidence-v2` & OpenAPI parity | **PASS** | `RULE_VERSION="evidence-v2"` preserved (no fused reef score); OpenAPI parity `MATCH: True PATHS: 21` (`docs/openapi.json`). |
| **V18** | `M6` | Offline / degraded E2E resilience | **PASS** | `test_v03_e2e_phase8.py` (`4/4`) + live single-origin `127.0.0.1:18000` (`SERVE_FRONTEND=true MODEL_OFFLINE=true`) completed end-to-end with disabled/blocked modules safely returning `503`. |
| **V19** | `M6` | UI & mobile visual audit | **PASS** | Headless Chrome CDP across all 14 desktop (`1440×900`) & mobile (`390×844`) route checks produced `0` console errors, `0` JS exceptions, `0` HTTP `>=400` errors, `0` dead buttons, and `0` horizontal overflow (`15` PNGs in `audit/v03/screenshots/`). |
| **V20** | `M6` | Git hygiene & final `audit/v03/` pack | **PASS** | `T21_TRACKED_CLEAN=True`; all 8 `audit/v03/` docs/JSON + `15` screenshots complete and verified. |
