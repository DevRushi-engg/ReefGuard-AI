# ReefGuard AI v0.3 — Original Proposal Comparison & 7-Category Model Disposition

**Audit Date:** 2026-12-06  
**Branch:** `feature/original-model-alignment` (from `v0.2.1-semester1` @ `82eb686`)  
**Scope:** Systematic comparison of the academic project proposal (`references/original-project-documents/`) against the `v0.2.1` Semester I baseline and the empirical `v0.3` alignment (`M1`–`M5`).  
**Privacy Policy:** Student personal details, contact information, and institutional identifiers are strictly omitted.

---

## 1. Mandatory 7-Category Classification Framework (`SPEC.md` §3.2)

Every model, pipeline component, and research lead evaluated in ReefGuard AI v0.3 is assigned to exactly one of the seven categories below:

1. **`Production / Baseline Retained (Pretrained Verified)`** — Verified, pinned `v0.2.1` pretrained or external components retained intact.
2. **`Integrated — Custom Trained & Validated`** — Locally trained/fine-tuned on audited leak-free data, passing held-out baseline and CPU resource gates, and integrated into live workflows.
3. **`Integrated — Pretrained / Deterministic Pipeline`** — Verified deterministic or zero-shot/pretrained component integrated cleanly into live workflows.
4. **`Experimental / Research-Only (Gated — Not Live Integrated)`** — Evaluated/trained with genuine reproducible metrics, but kept out of the live production inference path due to baseline underperformance, domain narrowness, or missing live predictors.
5. **`Substituted (Verified Alternative Adopted)`** — Proposal model/method replaced with a scientifically valid, verified equivalent.
6. **`Blocked / Deferred (Data, Compute, License, or API Constraint)`** — Cannot be verified/integrated within local CPU, public-data, credential, or license constraints.
7. **`Rejected / Unsubstantiated (Excluded for Scientific/Safety Integrity)`** — Explicitly excluded due to unverified provenance, untrusted pickle/code, generic COCO misuse, leakage, or fabricated fusion claims.

---

## 2. Master Model & Module Classification Matrix

| ID | Proposal Component / Model | `v0.2.1` Status | `v0.3` Empirical Implementation & Evidence | Exact 7-Category Classification |
|---|---|---|---|---|
| **M1** | Health Classifier (`ViT` / `"ResNet-50 87%"`) | Active binary `NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1` (`678da240...`, `AGPL-3.0`) | Retained intact with `attn_implementation="eager"` (`max |Δp| = 4.1723e-07 <= 1e-5`); 20-patch D1 smoke `0.9000` (`18/20`); `hardCoralConfirmed=true` mandatory | **`Production / Baseline Retained (Pretrained Verified)`** |
| **M3** | Semantic Segmentation (`SegFormer-B2`) | Active P1 substitute (`EPFL-ECEO/segformer-b2-finetuned-coralscapes-1024-1024`, `c4bf10da...`, `Apache-2.0`, 13-class allowlist) | Retained intact alongside SAM2.1 (`1024px` cap, `~2.0–4.3 s` CPU, `~1.97 GiB` RSS); semantic hard-coral class filtering | **`Substituted (Verified Alternative Adopted)`** *(also baseline retained)* |
| **NOAA-OUT** | Bleaching Outlook (`NOAA CRW 4-Month Outlook`) | Active P1 external CFSv2 v5 90% GIF (`0.5°`) | Retained intact on `/climate` with explicit external attribution | **`Production / Baseline Retained (Pretrained Verified)`** |
| **V03-PREP** | OpenCV Underwater Preprocessing (`FR3`) | Pillow EXIF orient + strip only | `opencv-python-headless==5.1.0.95` WB + LAB-L CLAHE + contrast + denoise (`POST /uploads/{id}/preprocess`); D1 20-patch compat gate failed (`gray_world`: 4 flips, acc `0.90->0.70`; `clahe_only`: `mean |Δp|=0.06651 > 0.05`) -> `appliedToClassifier=false` (visual aid only) | **`Integrated — Pretrained / Deterministic Pipeline`** |
| **V03-SAM2** | `SAM2` Segmentation (`facebook/sam2.1-hiera-tiny`, `FR5`) | Deferred / substituted by M3 | Audited `de431c4043854a71d8101e17995dfe596bf101a5` (`model.safetensors`, `48c14467...`, `apache-2.0`); warm `~1.2 s` (`site23`), peak RSS `1,847.59 MB`; promptable point/box foreground mask (`POST /uploads/{id}/segment-sam2`) | **`Integrated — Pretrained / Deterministic Pipeline`** |
| **V03-LSTM** | `LSTM` SST Forecasting (`FR9`) | Deferred (`S13` external outlook only) | Audited 3 NOAA stations (`15,312`–`15,313` days, `100%` cover); 60-day purge gaps; 2-layer `hidden=64` LSTM (`model.safetensors` `394ad282...`) beats persistence & DOY clim on `8/9` station-horizons (mean MAE `0.3737°C` vs `0.6058°C` / `0.6778°C`); SST trajectory only (`GET /regions/{id}/forecast`) | **`Integrated — Custom Trained & Validated`** |
| **V03-TAX** | Species Identification (`EfficientNetV2`, `FR6`) | Deferred (no species labels) | Audited `ReefNet` (rejected: `CC-BY-NC-SA-4.0`, `41/42` leakage, 100% null Growthform); trained `EfficientNetV2-S` on `EPFL-ECEO/coralscapes` (`27`/`3`/`5` dive-site-disjoint splits) at **4-class morphology level** (`d5105b05...`): Test Acc `0.7599`, Macro F1 `0.6586` (`37.26 ms` CPU) | **`Integrated — Custom Trained & Validated`** *(with `Substituted` scope: morphology-level instead of unsupported 800-species claims)* |
| **V03-XAI** | Image XAI (`"Grad-CAM"` on ViT, `FR10`) | Deferred (`S15`, `T27`) | Replaced CNN Grad-CAM with ViT **Gradient-Weighted Attention Rollout** (`14x14` tokens, `12x12` heads, `eager` parity `4.1723e-07`, distinct across `CORAL` vs `CORAL_BL` on `20/20` D1 samples, `446.32 ms` mean CPU) | **`Integrated — Pretrained / Deterministic Pipeline`** *(methodologically `Substituted` over CNN Grad-CAM)* |
| **V03-XGB** | `XGBoost` Bleaching Risk + `SHAP` (`FR9`, `FR10`) | Deferred | BCO-DMO 773466 v2 (`17,368` `(Site_ID, Date)` events, excluded 24 archive summary cols + proxies): site-grouped ROC-AUC `0.8968` (5-fold `0.9042±0.0088`), site-disjoint `>=2016` ROC-AUC `0.8294`, `model.ubj` + `TreeExplainer` (`8.66e-06` max additivity error). **Blocked for live Indian stations** due to missing benthic predictors (`Depth_m`, `Exposure`, `Turbidity`, etc.) -> `/research` module only | **`Experimental / Research-Only (Gated — Not Live Integrated)`** |
| **V03-YOLO** | `"YOLOv11"` Coral Detection (`YOLO11n`, `FR4`) | Deferred (manual ROI + M3 candidates) | `LibreYOLO/coral-lwptl` re-split into 11 sequence-disjoint clusters (1-class `hard_coral`); `YOLO11n` `.onnx` (`c243226e...`, `45.98 ms` CPU) scored `P=0.5097`, `R=0.3879`, `mAP50=0.3914`, `mAP50-95=0.2482` (< `0.45` gate) -> `enable_coral_detection=False` | **`Experimental / Research-Only (Gated — Not Live Integrated)`** |
| **V03-YOLO-ICRA** | `NMFS-OSI/yolo11m-esa-coral-icra-detector` | Not evaluated | `cbef406b...` (`agpl-3.0`, `.onnx` `3c1e73f8...`, `1,035 ms` CPU): single-species *Isopora crateriformis* (`nc=1`, American Samoa); `0` detections `>=0.25` on `site23` | **`Blocked / Deferred (Data, Compute, License, or API Constraint)`** |
| **V03-COP** | Copernicus Marine Ocean Currents (`FR8`) | Deferred | Audited `GLOBAL_ANALYSISFORECAST_PHY_001_024` (STAC `200`, `copernicusmarine==2.5.2` dry-run OK); blocked by missing Copernicus account credentials (`CREDENTIALS_REQUIRED`) | **`Blocked / Deferred (Data, Compute, License, or API Constraint)`** |
| **AUTH-FR1** | User Authentication / RBAC (`FR1`) | Deferred (`S14`, `T26`) | Intentionally preserved as single-user local `127.0.0.1:8000` prototype | **`Blocked / Deferred (Data, Compute, License, or API Constraint)`** |
| **M2-CLS** | `NMFS-OSI/yolo11n-cls-noaa-esd-coral-bleaching` | Inspected, not wired | Redundant 224x224 binary classifier (`AGPL-3.0`, `.pt`/`.onnx`, not detector); M1 warm `<0.2 s` | **`Blocked / Deferred (Data, Compute, License, or API Constraint)`** |
| **RESNET-REJ** | `"Modified ResNet-50 (87%)"` (`DOC-5`) | Excluded | No weights, dataset, splits, or training logs provided | **`Rejected / Unsubstantiated (Excluded for Scientific/Safety Integrity)`** |
| **4CLASS-REJ** | 4-Class Health (`Healthy/Bleached/Diseased/Dead`) | Excluded | `M1` is binary (`CORAL`/`CORAL_BL`); no verified 4-class Indian dataset supplied | **`Rejected / Unsubstantiated (Excluded for Scientific/Safety Integrity)`** |
| **FUSION-REJ** | Data Fusion Engine & `"Reef Health Score"` | Replaced by `evidence-v2` | Spatial scale mismatch (cm colony crop vs 5 km satellite pixel); `evidence-v2` keeps visual & environmental provenance strictly separate | **`Rejected / Unsubstantiated (Excluded for Scientific/Safety Integrity)`** |
| **V03-COCO-REJ** | Generic COCO `yolo11n.pt` & `CoralVision-AI-Datasets` | Excluded | COCO has zero coral classes; `CoralVision` has no images, 3x Roboflow augmentation, cross-split leakage (`115`/`64`/`20`) | **`Rejected / Unsubstantiated (Excluded for Scientific/Safety Integrity)`** |
| **EXT-REJ** | `ArniGoyal` `.pth`, `prithivMLmods/Coral-Health`, `ReefNet` live use | Excluded | Unvetted `.pth` pickle / uncurated `odbl` zip / `ReefNet` `CC-BY-NC-SA-4.0` NonCommercial + `41/42` source leakage + 100% null Growthform | **`Rejected / Unsubstantiated (Excluded for Scientific/Safety Integrity)`** |

---

## 3. Contradiction Resolution Summary (`C1`–`C11`)

All 11 contradictions identified in `ReefGuard_AI_Technical_Report.md` (`DOC-1` §6) are resolved cleanly in `v0.3`:
- **`C1` (SST gap claim):** Corrected; ReefGuard AI pairs local patch inference with NOAA CRW regional indicators rather than claiming NOAA lacks SST products.
- **`C2` (`"YOLOv11"` naming):** Standardized as Ultralytics **YOLO11** (`YOLO11n`), with generic COCO weights rejected and `LibreYOLO/coral-lwptl` gated below threshold.
- **`C3` (LSTM vs XGBoost ambiguity):** Decoupled completely—PyTorch LSTM forecasts daily NOAA Virtual Station SST (`M2`); XGBoost classifies retrospective BCO-DMO 773466 bleaching risk (`M3`). Neither feeds the other.
- **`C4` (`"Real-time"` GIS claim):** Replaced with explicit `observationDate`, `fetchedAt`, `cached`/`cached_stale`, and `delayed` (>3 days) badges.
- **`C5` (Undesigned Data Fusion Engine):** `evidence-v2` preserves strict spatial/temporal separation (`<=150 km`, `<=7 d`) with zero fused reef health score.
- **`C6` (Species -> ViT conditioning):** `M1` ViT and `V03-TAX` (`EfficientNetV2-S` morphology) run independently on the same user-confirmed hard-coral ROI without mutating `M1` outputs.
- **`C7` (SAM2 domain mismatch):** Benchmarked `SAM2.1 Hiera Tiny` zero-shot promptable masks alongside `M3` Coralscapes-finetuned SegFormer; both remain available without conflating foreground masks with taxonomic classes.
- **`C8` (CNN Grad-CAM on ViT):** Implemented ViT-native **Gradient-Weighted Attention Rollout** over `14x14` tokens (`attn_implementation="eager"`).
- **`C9` (`"2–6 week"` forecast accuracy claim):** Benchmarked `7/14/30`-day SST LSTM against persistence & DOY climatology (`0.3737°C` mean MAE) and retained NOAA's external CFSv2 v5 4-month outlook separately.
- **`C10` (Serving/queue/storage):** Modular monolith using `VisionClassifier.run_exclusive` (`Semaphore(1)` + 1-worker `ThreadPoolExecutor` + `429 INFERENCE_BUSY`), avoiding heavyweight Redis/Celery/Kubernetes for single-user local execution.
- **`C11` (Unbounded species ID):** Scoped strictly to **4-class coral morphology** (`branching`, `massive_meandering`, `table_acropora`, `other_coral`) on dive-site-disjoint `EPFL-ECEO/coralscapes` crops with a `0.55` `"Unresolved / low confidence"` threshold.
