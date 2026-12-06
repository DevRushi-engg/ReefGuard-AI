# ReefGuard AI v0.3 — Modular Monolith Integration Architecture

**Design Principle:** Extend the verified `v0.2.1` modular monolith (`FastAPI + PostgreSQL 16 + React/Vite/TS`) cleanly using capability flags, additive DB migrations, isolated inference modules, and single-worker CPU concurrency guards. Existing `v0.2.1` endpoints, `evidence-v1`/`evidence-v2` records, and offline operation remain 100% backward-compatible.

---

## 1. Capability Flags & Non-Degrading Health Contract

### Settings (`backend/app/config.py`, `.env.example`)
Gate-verified defaults in `backend/app/config.py` (while `.env.example` keeps optional/unconfigured heavy toggles explicit and `backend/app/services/capabilities.py` handles missing weights/artifacts non-fatally):
- `enable_preprocessing: bool = True`
- `enable_sam2_segmentation: bool = True`, `sam2_model_id: str = "facebook/sam2.1-hiera-tiny"`, `sam2_model_revision: str = "de431c4043854a71d8101e17995dfe596bf101a5"`, `sam2_max_dim: int = 1024`
- `enable_sst_forecast: bool = True`, `lstm_model_dir: Path = Path("./models/v03/lstm")`, `lstm_artifact_dir: Path = Path("./artifacts/v03/lstm")`
- `enable_bleaching_risk_model: bool = True`, `xgboost_model_dir: Path = Path("./models/v03/xgboost")`, `xgboost_artifact_dir: Path = Path("./artifacts/v03/xgboost")`
- `enable_coral_detection: bool = False`, `detector_weights_path: Path | None = None` (gated after M4 `mAP50=0.3914 < 0.45`)
- `enable_species_taxonomy: bool = True`, `taxonomy_weights_path: Path | None = Path("./models/v03/taxonomy/efficientnetv2s_coral_morphology.safetensors")`
- `enable_vit_xai: bool = True`
- `enable_copernicus: bool = False` (blocked: `CREDENTIALS_REQUIRED`)

### Readiness & Unified HTTP Surface (`21` OpenAPI Paths in `docs/openapi.json`)
- **`GET /api/v1/capabilities`** -> `CapabilitiesResponse { version, capabilities: dict[str, CapabilityInfo] }` where `CapabilityInfo` exposes `{ id, label, category, status, enabled, liveIntegrated, modelId, revision, license, disclaimer, errorCode }` across all 10 capabilities (`bleaching_classifier`, `semantic_segmentation`, `underwater_preprocessing`, `sam2_segmentation`, `sst_forecast`, `bleaching_risk_xgboost`, `coral_detection`, `species_taxonomy`, `vit_xai`, `copernicus_marine`).
- **`GET /api/v1/health`** -> Preserves all `v0.2.1` fields (`status`, `db`, `model`, `segmentation`, `noaaCache`, `version`) and adds optional `capabilities`. Core `HealthResponse.status` remains `"ok"` iff `db.status == "ok"` and `model.status == "ready"`.
- **v0.3 Endpoints Wired in Unified Router:** `POST /uploads/{upload_id}/preprocess`, `POST /uploads/{upload_id}/segment-sam2`, `POST /uploads/{upload_id}/detect` (`503` while gated), `POST /uploads/{upload_id}/classify-taxonomy`, `GET /regions/{region_id}/forecast`, `GET /research/bleaching-risk/evaluation`, `POST /research/bleaching-risk/explain`, `GET /research/bleaching-risk/plots/{plot_name}`.
- Disabled or unavailable experimental endpoints return HTTP `503` with canonical `ErrorEnvelope` (`{error: {code, message, field, requestId}}`) rather than crashing or returning synthetic data.

---

## 2. Additive Database Migration (`0002_v03_extensions.py`)

Single additive Alembic revision (`revision = "0002_v03_extensions"`, `down_revision = "0001_initial_schema"`), compatible with **both PostgreSQL 16 and SQLite** (via `op.batch_alter_table` on SQLite):

1. **Expand `artifacts.kind` check constraint (`ck_artifacts_kind`):**
   - Existing: `'upload_preview'`, `'survey_crop'`, `'noaa_raw'`, `'seg_mask'`, `'seg_overlay'`
   - Added: `'preprocessed_preview'`, `'sam2_mask'`, `'sam2_overlay'`, `'xai_heatmap'`, `'detection_overlay'`
2. **Additive nullable `JSONB_COMPAT` columns on `analysis_results`:**
   - `preprocessing` (records `preprocessId`, `preprocessedArtifactId`, `config`, `appliedToClassifier`, `compatibilityNote`)
   - `detection` (YOLO11 boxes/metadata if enabled and run)
   - `taxonomy` (EfficientNetV2 genus/morphology output if enabled and run)
   - `xai` (ViT XAI method, target class, heatmap artifact URL, caveats)
   - `environmental_models` (optional experimental LSTM / research metadata, strictly separate from `health` and `climate_evidence`)
3. **Backward Compatibility:** All existing `v0.2.1` `evidence-v1` and `evidence-v2` survey rows keep `NULL` in these 5 columns and deserialize cleanly to `None` in `SurveyRecord`.

---

## 3. Vision & Preprocessing Pipeline Extensions

```text
EXIF-stripped Upload RGB (immutable original)
  ├──► [Optional] OpenCV Preprocessing ──► preprocessed_preview PNG + config JSON (visual aid / alignment; NOT fed to M1 unless compatibility gate passes)
  ├──► [Optional] M3 SegFormer (1024px cap) ──► semantic mask + 13-class allowlist ROI candidates
  ├──► [Optional, Gated] SAM2.1 Hiera Tiny ──► point/box prompt mask (nearest-neighbor upsample to orig_w x orig_h)
  ├──► [Optional, Gated] YOLO11 Coral Detector (.onnx) ──► selectable coral boxes (with manual ROI fallback)
  │
  ▼  User-confirmed ROI + mandatory hardCoralConfirmed=true (cropped strictly from original RGB)
  ├──► M1 NOAA ViT (CORAL vs CORAL_BL, <0.70 reviewRequired)
  ├──► [Optional, Gated] ViT XAI (attn_implementation="eager", 14x14 class-conditional map -> xai_heatmap PNG)
  └──► [Optional, Gated] EfficientNetV2-S Taxonomy (genus/morphology + low-confidence fallback)
```

### Single-Worker CPU Concurrency & Memory Guard
- All heavy PyTorch/ONNX vision services (`VisionClassifier`, `SegmentationService`, `Sam2Service`, `CoralDetectorService`, `TaxonomyService`, `VitXaiService`) share `VisionClassifier.run_exclusive` (`asyncio.Semaphore(1)` + 1-worker `ThreadPoolExecutor`, returning `429 INFERENCE_BUSY` if busy).
- Host RAM budget is `~7.1–7.5 GiB` available. If resident size of simultaneously loaded optional models exceeds `~4.5 GiB`, optional services use bounded lazy loading / LRU unloading under the single-worker lock.

---

## 4. Environmental & Research Evaluation Extensions

- **LSTM SST Forecast (`GET /api/v1/regions/{region_id}/forecast`):** Reads cached `climate_rows` (never extrapolates missing days; returns `status="unavailable"` / `"insufficient_history"` if `< 60` valid calendar days exist). Remains disabled (`enable_sst_forecast=False`) unless M2 held-out evaluation clears persistence/climatology baselines cleanly.
- **XGBoost + SHAP Research Module (`GET /api/v1/research/bleaching-risk/evaluation`, `POST /api/v1/research/bleaching-risk/explain`):** Because live Indian NOAA Virtual Station `.txt` streams lack BCO-DMO site/benthic fields (`Depth_m`, `Exposure`, `Turbidity`, etc.), XGBoost+SHAP is exposed strictly as a **Research Evaluation Module** on audited held-out samples or explicit feature vectors—never fabricating missing site attributes for live regions and never blending LSTM outputs into XGBoost.
- **Copernicus Marine (`enable_copernicus=False`):** Optional feasibility/status probe only; never invents credentials or ocean current values.
- **`evidence-v2` & PDF Invariance:** `backend/app/services/evidence.py` preserves `RULE_VERSION = "evidence-v2"` (`<= 150 km`, `<= 7 days`, no unified reef health score). `backend/app/services/pdf_report.py` renders saved `v0.3` fields (`preprocessing`, `xai`, `taxonomy`, `detection`) strictly from persisted records without rerunning inference.

---

## 5. Frontend Integration & No-Dead-Controls Rule

- **Capability-Driven Rendering & `/research` Route:** `AppContext` fetches `/api/v1/capabilities` (or `health.capabilities`). Frontend panels (`PreprocessingPanel`, `Sam2PromptPanel`, `DetectionOverlayPanel`, `TaxonomyResultPanel`, `VitXaiPanel`, `SstForecastPanel`, `BleachingRiskShapPanel`) render controls **only** when the corresponding capability is ready/enabled; `/research` (`ResearchPage.tsx`) hosts the gated BCO-DMO XGBoost + SHAP research evaluation module, and blocked/gated capabilities appear transparently in `/about` with zero dead/nonfunctional buttons.
- **Responsive Design:** All routes (`/`, `/analysis/new`, `/map`, `/climate`, `/history`, `/history/:id`, `/research`, `/about`) retain `v0.2.1` tokens (`#F4F7FA`, `#102D43`, `#087F83`), `tabular-nums`, WCAG AA contrast, and zero horizontal overflow at `1440x900`, `1024x768`, and `390x844`.
