# ReefGuard AI v0.3 — Verification & Acceptance Criteria

**Contract:** Every `v0.2.1` baseline check (`T01`–`T25`) MUST continue passing without regression, and every `v0.3` feature integrated into live or research workflows MUST pass its corresponding `V01`–`V20` gate on the target machine with recorded logs and visual artifacts.

---

## 1. Retained `v0.2.1` Regression Gates (`T01`–`T27`)

- **`T01`–`T22` (P0):** Startup/degraded health, EXIF orient+strip upload validation, invalid upload rejection, ROI pixel math, pinned safetensors `M1` load (`trust_remote_code=False`), real inference, `<0.70` review threshold & `hardCoralConfirmed=true`, repeat determinism, NOAA live/schema-drift/offline/no-cache/date logic, provenance separation, PG16 restart persistence, partial survey handling, Leaflet map, Recharts null-gap charts, `1440/1024/390` responsiveness, `ErrorEnvelope`, `T21` Git secrecy, `T22` AGPL-3.0 notices.
- **`T23`–`T25` (P1 Retained):** `M3` SegFormer segmentation (`1024px` cap, 13-class allowlist), ReportLab PDF export (no rerun), external NOAA 4-Month Outlook cache/refresh.
- **`T26` (Auth):** Remains deferred / out of scope for single-user `127.0.0.1` local prototype.
- **`T27` (XAI):** Upgraded to active `v0.3` target in Milestone `M5` (`V14`–`V15`).

---

## 2. `v0.3` Verification Matrix (`V01`–`V20`)

| ID | Milestone | Requirement / Gate | Pass Criterion | Status (`M0`) |
|---|---|---|---|---|
| **V01** | `M1` | Dependency & `.venv` integrity | `pip check` == 0 broken; conflicting packages isolated in `experiments/.venv-train` | `PENDING` |
| **V02** | `M1` | Alembic `0002_v03_extensions` | `upgrade head` -> `downgrade -1` -> `upgrade head` passes on both SQLite and PG16; `v0.2.1` rows intact with `NULL` v0.3 cols | `PENDING` |
| **V03** | `M1` | Capabilities & non-degrading `/health` | `GET /api/v1/capabilities` accurate; disabled optional modules return `503` `ErrorEnvelope` and never degrade core `HealthResponse.status` | `PENDING` |
| **V04** | `M1` | OpenCV underwater preprocessing | Original upload unmutated; lossless `preprocessed_preview` PNG + config saved; UI toggle & Reset to Original work; `404`/`422` expiry/mismatch checks pass | `PENDING` |
| **V05** | `M1` | Preprocessing classifier guardrail | `preprocess_compat.py` records D1 flip rate, `mean |Δp|`, accuracy/F1 delta; `appliedToClassifier=false` unless gate satisfied | `PENDING` |
| **V06** | `M1` | SAM2.1 feasibility & promptable masks | Safe weight check + CPU benchmark (`<30s`, bounded RAM); if integrated, point/box prompts rescale & nearest-neighbor upsample to `(orig_h, orig_w)`, `hardCoralConfirmed=true` still enforced | `PENDING` |
| **V07** | `M2` | NOAA historical audit | All 3 stations audited for row counts, date span, missingness, sentinels, `First Valid DHW/BAA Date` | `PENDING` |
| **V08** | `M2` | LSTM leak-free splits & scaling | Automated tests verify `freq='D'` reindexing, zero target `bfill`, `>=30d` purge gap across splits, and train-only scaler | `PENDING` |
| **V09** | `M2` | LSTM held-out evaluation & serialization | Weights saved (`safetensors`/`weights_only=True`) and reloaded; MAE/RMSE per station × horizon reported honestly vs persistence & DOY climatology; gated if underperforming | `PENDING` |
| **V10** | `M3` | BCO-DMO 773466 audit & leakage check | Same-`(Site_ID, Date)` grouping verified; proxy columns (`Percent_Bleaching`, etc.) excluded from predictors; task & license documented | `PENDING` |
| **V11** | `M3` | XGBoost grouped+chronological eval & `.ubj` reload | Site-grouped AND chronological metrics reported vs Dummy & Logistic baselines; `.ubj`/`.json` reload round-trip passes | `PENDING` |
| **V12** | `M3` | Genuine `shap.TreeExplainer` output | Additivity (`base_value + sum(shap) ≈ margin`) verified on held-out samples; global + per-sample outputs saved; no fabricated live region inputs | `PENDING` |
| **V13** | `M4` | YOLO11 & EfficientNetV2-S audit/gates | Detection & taxonomy datasets audited for boxes, classes, licenses, duplicates, and site/frame leakage; never generic COCO YOLO; `.onnx`/`safetensors` gated on held-out metrics | `PENDING` |
| **V14** | `M5` | ViT XAI eager-vs-sdpa parity | `M1` with `attn_implementation="eager"` matches `sdpa` logits/probabilities within `max |Δp| <= 1e-5` | `PENDING` |
| **V15** | `M5` | Class-conditional ViT attribution | `14x14` patch attribution produces distinct maps for `CORAL` vs `CORAL_BL`, saves `xai_heatmap` PNG, renders in Survey UI & PDF without rerun | `PENDING` |
| **V16** | `M5` | Copernicus Marine feasibility | Access, credentials, variables, resolution, and license documented; remains optional (`enable_copernicus=False`) without fake data | `PENDING` |
| **V17** | `M5` | `evidence-v2` & OpenAPI parity | `RULE_VERSION="evidence-v2"` preserved (no fused health score); `docs/openapi.json` matches `create_app().openapi()` | `PENDING` |
| **V18** | `M6` | Offline / degraded E2E resilience | `MODEL_OFFLINE=true SERVE_FRONTEND=true` runs end-to-end with unavailable/disabled experimental modules cleanly handled | `PENDING` |
| **V19** | `M6` | UI & mobile visual audit | `audit/v03/screenshots/` captured at `1440x900` and `390x844` with `0` console/JS/HTTP errors, `0` dead buttons, and `0` horizontal overflow | `PENDING` |
| **V20** | `M6` | Git hygiene & final `audit/v03/` pack | `T21` clean (`git ls-files` excludes weights, datasets, `.venv*/`, `.env`, `references/`), all 8 `audit/v03/` deliverables & `MODEL-EVALUATION.json` complete | `PENDING` |
