# ReefGuard AI v0.3 — Model & Pipeline Registry

**Updated:** 2026-12-06 (Milestone M0 Baseline & Milestone M1 Verified; M2–M5 slots remain `PENDING` until empirical gates execute)  
**Security Policy:** `trust_remote_code=False` across all Hugging Face loads. Only `safetensors`, `.ubj`/`.json`, `.onnx`, or audited `weights_only=True` state dicts are permitted. Generic COCO models and unvetted pickle checkpoints are excluded.

---

## 1. Verified `v0.2.1` Baseline Models & External Products

| Registry ID | Component / Model ID | Revision / Version | Weight Format & SHA-256 | License | Capability Flag | 7-Category Disposition |
|---|---|---|---|---|---|---|
| **M1** | `NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1` | `678da240bd46d5a00d5d0f26cd5e4e129685ca71` | `model.safetensors` (`343,223,968` B) `a0f055483ce001e14a031812e841e256cad5dac40dd1a21b7872d4b7cdc8d433` | `AGPL-3.0` | Always active (`health_model_id`) | **`Production / Baseline Retained (Pretrained Verified)`** |
| **M3** | `EPFL-ECEO/segformer-b2-finetuned-coralscapes-1024-1024` | `c4bf10da31d01e6d628da7febec9dc52f8c708e4` | `model.safetensors` (`109,560,912` B) `853d082141c43113cafe81b90aeb9c730a6f3f7c017293efb628f5e3a7ddebe4` | `Apache-2.0` | `enable_segmentation=True` | **`Substituted (Verified Alternative Adopted)`** (retained alongside SAM2 evaluation) |
| **NOAA-OUT** | NOAA CRW 4-Month Outlook (`CFSv2 v5` 90% GIF) | `CFSv2 v5 (0.5°)` | External GIF (`9d62e8a557d19ebc1c1ee7c684fccb2d13c83080b49278ce40c1a00212a300a0`, 2026-12-01) | U.S. Gov / NOAA Open Data | Always active (`/api/v1/outlook`) | **`Production / Baseline Retained (Pretrained Verified)`** |
| **M2-CLS** | `NMFS-OSI/yolo11n-cls-noaa-esd-coral-bleaching` | `56a5d866f49def36c12f2f0b8af9b7af63968de0` | `.pt` (`83b646f9...`), `.onnx` (`62ad3a89...`) | `AGPL-3.0` | Not wired | **`Blocked / Deferred`** (redundant classifier fallback; M1 warm <0.2s) |
| **M4-REJ** | `ArniGoyal/Coral-Reef-Health-Monitoring` | `main` | Raw `.pth` pickle (`coral_mobilenet_ckpt.pth`) | MIT code only (weights/data unverified) | Never wired | **`Rejected / Unsubstantiated (Excluded for Scientific/Safety Integrity)`** |
| **SIGLIP-REJ** | `prithivMLmods/Coral-Health` | `097d5dada2dcd7fc8d43274c47a1131b75f39b20` | `model.safetensors` | `Apache-2.0` on uncurated `odbl` zip | Never wired | **`Rejected / Unsubstantiated (Excluded for Scientific/Safety Integrity)`** |
| **RESNET-REJ** | Proposal `"Modified ResNet-50 (87%)"` (`DOC-5`) | None supplied | None | None | Never wired | **`Rejected / Unsubstantiated (Excluded for Scientific/Safety Integrity)`** |

---

## 2. `v0.3` Candidate & Target Models (`PENDING` Empirical Gates `M1`–`M5`)

| Registry ID | Target Module & Candidate Source | Milestone | Target Revision / SHA-256 | Target Format | Target License Check | Capability Flag | Current Disposition (`M0`) |
|---|---|---|---|---|---|---|---|
| **V03-PREP** | OpenCV Underwater Preprocessing (`backend/app/services/preprocessing.py`) | `M1` | `opencv-python-headless==5.1.0.95` (`opencv-lab-clahe-wb-v1`) | Deterministic CV pipeline (JSON config + lossless PNG) | Apache-2.0 (`opencv-python-headless`) | `enable_preprocessing=True` (visual aid only; `appliedToClassifier=false`) | **`Integrated — Pretrained / Deterministic Pipeline`** |
| **V03-SAM2** | `facebook/sam2.1-hiera-tiny` | `M1` | `de431c4043854a71d8101e17995dfe596bf101a5` | `model.safetensors` (SHA-256 `48c14467e5cf9e51870511feb72c89688e82dd74523142c0538b663e193ac2a7`, `trust_remote_code=False`) | `apache-2.0` | `enable_sam2_segmentation` (defaults `False` safely until weights cached/enabled) | **`Integrated — Pretrained / Deterministic Pipeline`** |
| **V03-LSTM** | Custom PyTorch LSTM SST Forecaster (`models/v03/lstm/`) | `M2` | `PENDING` (local training hash & split manifest) | `safetensors` / `weights_only=True` `state_dict` | AGPL-3.0 (project source) | `enable_sst_forecast` (`False` until gate passes) | **`PENDING`** (Target: `Integrated — Custom Trained & Validated` or `Experimental / Research-Only`) |
| **V03-XGB** | Custom XGBoost Bleaching Classifier + `shap.TreeExplainer` (`models/v03/xgboost/`) | `M3` | `PENDING` (BCO-DMO 773466 audit + model hash) | `.ubj` or `.json` (no pickle) | Apache-2.0 (`xgboost`) / MIT (`shap`) + BCO-DMO terms | `enable_bleaching_risk_model` (`False` until gate passes) | **`PENDING`** (Target: `Experimental / Research-Only (Gated — Not Live Integrated)` if live predictors absent) |
| **V03-YOLO** | Coral Object Detector (`CoralVision` / `LibreYOLO` / `NMFS-OSI ICRA` / `YOLO11n`) | `M4` | `PENDING` (verified dataset & weight SHA-256) | `.onnx` (ONNX Runtime export; `.pt` isolated) | Verify dataset + AGPL-3.0 (`ultralytics`) | `enable_coral_detection` (`False` until gate passes) | **`PENDING`** (Never generic COCO YOLO -> `Rejected` if unverified) |
| **V03-TAX** | `torchvision` `EfficientNetV2-S` Coral Taxonomy (`models/v03/taxonomy/`) | `M4` | `PENDING` (`ReefNet`/`CoralNet`/`Coralscapes` grouped split) | `safetensors` / `weights_only=True` | BSD-3 (`torchvision`) + dataset terms | `enable_species_taxonomy` (`False` until gate passes) | **`PENDING`** (Target: `Substituted` genus/morphology or `Experimental` / `Blocked`) |
| **V03-XAI** | ViT Visual XAI (`Attention Rollout` / `Transformer Grad-CAM` on `M1`) | `M5` | Uses pinned `M1` (`678da240bd46d5a00d5d0f26cd5e4e129685ca71`) | Deterministic attribution on `eager` attention | AGPL-3.0 (inherits `M1`) | `enable_vit_xai` (`False` until gate passes) | **`PENDING`** (Target: `Integrated — Pretrained / Deterministic Pipeline`) |
| **V03-COP** | Copernicus Marine Service (`copernicusmarine`) | `M5` | `PENDING` (official API/credential audit) | External NetCDF/API | Copernicus Marine License | `enable_copernicus` (`False`) | **`PENDING`** (Expected `Blocked / Deferred` without credentials) |
