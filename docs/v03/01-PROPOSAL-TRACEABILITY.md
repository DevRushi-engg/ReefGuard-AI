# ReefGuard AI v0.3 — Proposal Traceability & Contradiction Resolution

**Branch:** `feature/original-model-alignment` (from `v0.2.1-semester1` @ `82eb686`)  
**Scope:** Full traceability from the academic project documents in `references/original-project-documents/` to the verified `v0.2.1` Semester I prototype and the gated `v0.3` alignment roadmap (`M1`–`M6`).  
**Privacy & Truthfulness Policy:** All student personal details (names, emails, phone numbers, roll/seat numbers, institutional identifiers) are omitted. No unrun v0.3 metrics or unverified paper claims are presented as achieved results.

---

## 1. Source Document Register

| Doc ID | File in `references/original-project-documents/` | Key Content Mapped |
|---|---|---|
| `DOC-1` | `ReefGuard_AI_Technical_Report.md` | Module-by-module feasibility review, pipeline risk analysis, 11 identified contradictions (`C1`–`C11`), proposed quantitative targets, 16-month phased roadmap. |
| `DOC-2` | `ReefGuard AI- Intelligent Coral Reef Monitoring System.docx` | High-level workflow (OpenCV → YOLOv11 → SAM2 → EfficientNetV2 → ViT; NOAA CRW + Copernicus → LSTM/XGBoost → Data Fusion Engine → SHAP + Grad-CAM → GIS & Recommendation Engine), expected UI layout (p. 5), tech stack, expected outcomes. |
| `DOC-3` | `ReefGuard AI - SPPU Project Stage-I Review Presentation.pdf` | Goals, SRS, Functional Requirements `FR1`–`FR12`, Non-Functional Requirements, Coralscapes citation, hardware/software stack, limitations. |
| `DOC-4` | `REEFGUARD AI SEM-1 REPORT.pdf` | Dual-pipeline framing, React/FastAPI/PostgreSQL stack, upload/health/risk/species/history/PDF objectives, Stage 1 vs Stage 2 descriptions. |
| `DOC-5` | `Reaseach paper-REEFGUARD AI.pdf` | Abstract and system overview: claims a `"modified ResNet-50"` binary baseline achieving `"87% accuracy"`, proposes 4-class health (`Healthy`, `Bleached`, `Diseased`, `Dead`), colony localization, taxa ID, XAI, forecasting, and digital-twin map. |

---

## 2. Mandatory 7-Category Model Classification Framework

Every model, pipeline component, and research lead in `v0.3` is classified into exactly one of the following seven categories (`SPEC.md` §3.2):

1. **`Production / Baseline Retained (Pretrained Verified)`** — Verified, pinned `v0.2.1` pretrained or external components retained intact.
2. **`Integrated — Custom Trained & Validated`** — Locally trained/fine-tuned on audited leak-free data, passing held-out baseline and CPU resource gates, and integrated into live workflows.
3. **`Integrated — Pretrained / Deterministic Pipeline`** — Verified deterministic or zero-shot/pretrained component integrated cleanly into live workflows.
4. **`Experimental / Research-Only (Gated — Not Live Integrated)`** — Evaluated/trained with genuine reproducible metrics, but kept out of the live production inference path (e.g., exposed via research evaluation endpoints/artifacts only) due to baseline underperformance, domain narrowness, or missing live predictors.
5. **`Substituted (Verified Alternative Adopted)`** — Proposal model/method replaced with a scientifically valid, verified equivalent.
6. **`Blocked / Deferred (Data, Compute, License, or API Constraint)`** — Cannot be verified/integrated within local CPU, public-data, credential, or license constraints.
7. **`Rejected / Unsubstantiated (Excluded for Scientific/Safety Integrity)`** — Explicitly excluded due to unverified provenance, untrusted pickle/code, generic COCO misuse, leakage, or fabricated fusion claims.

*(Note: Components whose v0.3 experiments have not yet run are marked `PENDING (Target: ...)` in Milestone M0 and will be assigned their final empirical category after M1–M6 gate execution.)*

---

## 3. Functional Requirement Traceability (`FR1`–`FR12`)

| Original FR | Proposal Description (`DOC-2`, `DOC-3`, `DOC-4`, `DOC-5`) | `v0.2.1` Semester I Status | `v0.3` Planned Action & Milestone | Target / Current 7-Category Disposition |
|---|---|---|---|---|
| **FR1** User Authentication | Role-based auth / login | **Deferred (`S14`, `T26`)**: single-user `127.0.0.1:8000` local binding only | Preserve single-user `127.0.0.1` security boundary; multi-tenant auth remains out of local prototype scope | `Blocked / Deferred` (single-user local prototype scope) |
| **FR2** Image Upload | Underwater JPEG/PNG upload | **Implemented (`S02`, `T02`–`T03`)**: `POST /api/v1/uploads`, <=10 MiB, <=16 MP, >=64x64, EXIF orient + strip | Preserve unchanged; link additive preprocessing/SAM2/detection artifacts | `Production / Baseline Retained` |
| **FR3** Image Preprocessing | OpenCV underwater enhancement + normalization | **Partial (`S02`)**: Pillow EXIF orientation, RGB conversion, normalized ROI crop + M1 processor | **M1 (R2)**: Add optional OpenCV pipeline (`backend/app/services/preprocessing.py`), original/enhanced toggle & reset, D1 compatibility check (`preprocess_compat.py`) | `PENDING` (Target: `Integrated — Pretrained / Deterministic Pipeline` if gate passes; never auto-fed to M1 without compatibility proof) |
| **FR4** Coral Detection | `"YOLOv11"` coral colony bounding-box detection | **Deferred**: Manual `[0,1]` ROI + SegFormer connected-component candidates only | **M4 (R5)**: Audit `CoralVision-AI-Datasets`, `LibreYOLO/coral-lwptl`, `NMFS-OSI/yolo11m-esa-coral-icra-detector`, Ultralytics `YOLO11`. Never expose generic COCO YOLO | `PENDING` (Target: `Integrated — Custom Trained & Validated` / `Experimental` / `Blocked` / `Rejected` per M4 gate) |
| **FR5** Coral Segmentation | SAM2 coral segmentation | **Substituted (`S11`, `T23`)**: `M3` SegFormer-B2 (`coralscapes-hard-coral-v1` 13-class allowlist, `1024px` cap) | **M1 (R2)**: Inspect, benchmark, and evaluate `facebook/sam2.1-hiera-tiny` (point/box prompts) vs retained SegFormer `M3` | `M3`: `Substituted (Verified Alternative Adopted)` retained; `SAM2.1`: `PENDING` (Target: `Integrated — Pretrained / Deterministic Pipeline` or `Blocked`) |
| **FR6** Species Classification | EfficientNetV2 coral species identification | **Deferred**: No unsupported species labels emitted | **M4 (R5)**: Audit `ReefNet-1.0`, `BobDerBaum/reefnet_species_images`, `CoralNet`/`Coralscapes`; evaluate `EfficientNetV2-S` on genus/morphology if species data unreliable | `PENDING` (Target: `Substituted` genus/morphology or `Experimental` / `Blocked` per M4 gate) |
| **FR7** Health Classification | ViT 4-class (`Healthy`, `Bleached`, `Diseased`, `Dead`) or `87%` ResNet-50 | **Substituted (`S03`–`S04`)**: Pinned `M1` NOAA ViT (`CORAL` vs `CORAL_BL`, `0.70` review threshold, mandatory `hardCoralConfirmed=true`) | **M0–M6**: Retain `M1` ViT intact; reject `"87%"` ResNet-50 claim and unverified 4-class claims | `M1`: `Production / Baseline Retained (Pretrained Verified)`; ResNet-50 87% & unverified 4-class: `Rejected / Unsubstantiated`; `M4`/`prithivMLmods`: `Rejected` |
| **FR8** Environmental Retrieval | NOAA CRW (SST, DHW) + Copernicus Marine (ocean currents) | **Partial (`S05`–`S06`)**: Live + cached NOAA CRW `.txt` for 3 Indian virtual stations (`lakshadweep`, `gulf_of_kutch`, `gulf_of_mannar`); Copernicus deferred | **M2 (R3) & M5 (R6)**: Retain NOAA CRW pipeline; audit full 1985–2026 history (`noaa_historical_audit.py`); audit Copernicus Marine official access/credentials (`copernicus_audit.py`) | NOAA CRW: `Production / Baseline Retained`; Copernicus: `PENDING` (expected `Blocked / Deferred` without credentials) |
| **FR9** Bleaching Risk Prediction | LSTM / XGBoost marine heatwave & 2–6 week bleaching prediction | **Substituted (`S13`, `T25`)**: External NOAA CRW 4-Month CFSv2 v5 Outlook (`0.5°`); current CRW 0–7 alert scale | **M2 (R3) & M3 (R4)**: Retain NOAA Outlook; train/evaluate leak-free CPU PyTorch LSTM (SST forecasting) and BCO-DMO 773466 XGBoost (bleaching classification) against baselines | NOAA Outlook: `Production / Baseline Retained`; LSTM & XGBoost: `PENDING` (gated by M2/M3 held-out metrics & input availability) |
| **FR10** Explainable AI | SHAP (tabular) + Grad-CAM (image) | **Deferred (`S15`, `T27`)**: Rule-based `evidence-v2` statements only; no fake heatmaps | **M3 (R4) & M5 (R6)**: Genuine `shap.TreeExplainer` on XGBoost + genuine class-conditional ViT Attention Rollout / Transformer Grad-CAM (`eager` attention) | `PENDING` (Target: `Integrated — Pretrained / Deterministic Pipeline` for ViT XAI; `Experimental` or `Integrated` for SHAP per M3/M5 gates) |
| **FR11** GIS Visualization | Interactive GIS reef map (`Leaflet`, PostGIS) | **Implemented (`S07`, `T17`)**: Leaflet map of 3 NOAA virtual stations + accessible table fallback | Preserve `/map` + station parity; optionally display audited regional/research context clearly separated from colony coordinates | `Production / Baseline Retained` |
| **FR12** Alerts, Reports & History | Alerts, PDF reports, survey history | **Implemented (`S09`, `S12`, `T24`)**: PostgreSQL history, `evidence-v2` rule recommendations, ReportLab PDF export (no active alert push) | **M5**: Extend `SurveyRecord` and `pdf_report.py` additively with saved `preprocessing`, `xai`, `detection`, `taxonomy` provenance without rerunning inference | `Production / Baseline Retained` |

---

## 4. Architecture & Claim Traceability (`DOC-2`, `DOC-4`, `DOC-5`)

| Proposal Claim / Component | Reality Check & Scientific Validity | `v0.2.1` Disposition | `v0.3` Resolution |
|---|---|---|---|
| **Modified ResNet-50 `"87% accuracy"` (`DOC-5`)** | No weights, dataset, split, or training logs supplied; cannot be verified or reproduced | Excluded; replaced by pinned `M1` NOAA ViT | `Rejected / Unsubstantiated` (permanently barred from presentation as verified local evidence) |
| **4-Class Health (`Healthy/Bleached/Diseased/Dead`) (`DOC-2`, `DOC-5`)** | `M1` supports binary `CORAL` vs `CORAL_BL` only; no audited 4-class Indian reef dataset supplied | Binary `CORAL` / `CORAL_BL` + `reviewRequired` (`<0.70`) | Retain binary hard-coral contract; no unsupported 4-class or disease claims |
| **Data Fusion Engine & `"Reef Health Score"` (`DOC-2`, `DOC-5`)** | Spatial scale mismatch: 1–10 cm colony crop vs 5 km satellite polygon (`C5`); single blended score lacks calibration/validation | Replaced by `evidence-v2` strict separation (`imageOrigin` vs `environmentRegionId`, Haversine <=150 km & <=7 d checks) | Preserve `evidence-v2` separation intact; **never** fabricate a unified Reef Health Score |
| **2–6 Week Bleaching Prediction (`DOC-2`)** | Pure ML SST forecasting without physical coupling has bounded skill; NOAA CRW 4-Month Outlook is an external `0.5°` CFSv2 product (`C9`) | External NOAA 4-Month Outlook (`S13`) | **M2**: Evaluate LSTM SST forecast honestly vs persistence & climatology; **M3**: Evaluate BCO-DMO XGBoost without future/proxy leakage |
| **Real-Time GIS Visualization (`DOC-2`)** | Satellite SST (~1d latency) and DHW (7d/12-week rolling) are daily-refresh products (`C4`) | Labelled as cached/live snapshot with `observationDate` & `fetchedAt` | Retain honest timestamps, `delayed` badge (>3 days), and cache indicators |

---

## 5. Contradiction Resolution Register (`C1`–`C11` from `DOC-1` §6)

| ID | Contradiction Summary (`DOC-1` §6) | Severity | `v0.2.1` Status | `v0.3` Engineering Resolution |
|---|---|---|---|---|
| **C1** | Claims no existing system integrates SST (ignores NOAA CRW since 1997) | High | Corrected in `docs/` & `/about` | Position ReefGuard AI accurately as an academic prototype pairing local patch analysis with NOAA CRW regional indicators |
| **C2** | Uses `"YOLOv11"` naming instead of Ultralytics `"YOLO11"` (2024) | Medium | Noted in `docs/01` | Standardize naming as **YOLO11** (`Ultralytics YOLO11`) across all `docs/v03/` and `M4` evaluations |
| **C3** | Treats `"LSTM or XGBoost"` as interchangeable alternatives without selection logic | High | Both deferred in v0.2.1 | Separate completely: **M2** trains PyTorch LSTM strictly on continuous daily NOAA SST sequences (`freq='D'`); **M3** trains XGBoost strictly on tabular BCO-DMO 773466 bleaching features. Never improperly chain/merge them |
| **C4** | Claims `"real-time"` GIS visualization despite 24h–7d satellite latency | High | Resolved (`observationDate`, `fetchedAt`, `delayed` flag) | Preserve daily-refresh / cached snapshot terminology across all v0.3 UI & docs |
| **C5** | `"Data Fusion Engine"` undesigned; 5 km satellite vs cm-scale colony mismatch | High | Replaced by `evidence-v2` separate provenance | Retain `evidence-v2` (`RULE_VERSION = "evidence-v2"`) unchanged; store any v0.3 modules in separate `analysis_results` JSON columns with zero score fusion |
| **C6** | ViT health classifier placed after EfficientNetV2 species ID with no conditioning mechanism | Medium | Decoupled (ViT runs directly on confirmed ROI) | Keep `M1` ViT independent on confirmed hard-coral ROI; if **M4 Phase 5** EfficientNetV2-S passes gate, run it in parallel on the same confirmed ROI without modifying M1 outputs |
| **C7** | SAM2 deployed on underwater imagery without domain adaptation justification | Medium | Substituted by `M3` SegFormer fine-tuned on Coralscapes | **M1**: Benchmark `facebook/sam2.1-hiera-tiny` zero-shot promptable masks directly against `M3` SegFormer; keep `M3` as primary semantic segmentation and gate SAM2 strictly as user-prompted (points/box) assistance |
| **C8** | Standard CNN Grad-CAM specified for ViT architecture | Medium | Deferred (`S15` / `T27`) | **M5**: Implement ViT-compatible **Gradient-weighted Attention Rollout** or **Transformer Grad-CAM** over `14x14` patch tokens using `attn_implementation="eager"` |
| **C9** | `"2–6 weeks advance bleaching prediction"` lacks accuracy target or baseline | Low | Replaced by external NOAA 4-Month Outlook | **M2**: Pre-register MAE/RMSE baselines (last-value persistence & train-only DOY climatology) at `7, 14, 30`-day horizons before any live claim |
| **C10** | Missing serving/queue/storage/monitoring stack components | Medium | Modular monolith (`Semaphore(1)` + 1-worker `ThreadPoolExecutor` + local disk artifacts) | Retain lightweight single-user modular monolith (`429 INFERENCE_BUSY` guard, bounded lazy-load/memory check); avoid unnecessary Redis/Celery/K8s |
| **C11** | Species ID claimed without taxonomy scope, dataset, or accuracy target | Medium | Deferred (`FR6`) | **M4 Phase 5**: Audit `ReefNet-1.0` / `CoralNet` / `Coralscapes`; constrain to **genus or morphology level** with an explicit `"Unresolved / low confidence"` threshold if species labels are unreliable |
