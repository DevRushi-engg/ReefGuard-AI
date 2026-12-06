# ReefGuard AI v0.3 — Research Resources & Dependency Registry

**Baseline Verification Date:** 2026-12-06 (from `v0.2.1-semester1` @ `82eb686`)  
**Policy:** Every external model, dataset, service, and package must have verified provenance, license compatibility, and safe serialization (`safetensors`, `.ubj`/`.json`, `.onnx`, or `weights_only=True` after hash verification). `trust_remote_code=True` and untrusted pickle checkpoints are strictly prohibited.

---

## 1. Verified `v0.2.1` Baseline Resources (Retained / Reference)

| ID | Resource / Identifier | Pinned Revision / Version | Format & Verified SHA-256 | License | Status / Role |
|---|---|---|---|---|---|
| **M1** | [`NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1`](https://huggingface.co/NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1) | `678da240bd46d5a00d5d0f26cd5e4e129685ca71` | `model.safetensors` (`343,223,968` B) `a0f055483ce001e14a031812e841e256cad5dac40dd1a21b7872d4b7cdc8d433` | `AGPL-3.0` | **Verified & Retained** (`CORAL` / `CORAL_BL`, 224x224 ViT) |
| **M2** | [`NMFS-OSI/yolo11n-cls-noaa-esd-coral-bleaching`](https://huggingface.co/NMFS-OSI/yolo11n-cls-noaa-esd-coral-bleaching) | `56a5d866f49def36c12f2f0b8af9b7af63968de0` | `.pt` (`83b646f9...`), `.onnx` (`62ad3a89...`); no safetensors | `AGPL-3.0` | **Inspected, Not Needed** (classifier only, not detector) |
| **M3** | [`EPFL-ECEO/segformer-b2-finetuned-coralscapes-1024-1024`](https://huggingface.co/EPFL-ECEO/segformer-b2-finetuned-coralscapes-1024-1024) | `c4bf10da31d01e6d628da7febec9dc52f8c708e4` | `model.safetensors` (`109,560,912` B) `853d082141c43113cafe81b90aeb9c730a6f3f7c017293efb628f5e3a7ddebe4` | `Apache-2.0` | **Verified & Retained** (semantic segmentation, 13-class allowlist) |
| **D1** | [`NMFS-OSI/NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset`](https://huggingface.co/datasets/NMFS-OSI/NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset) | `8175d66ef0346795ace415b8b3950ee612ae1463` | 10,419 PNG patches (`7,292` train / `1,562` val / `1,565` test); local 20-patch `artifacts/samples/manifest.csv` | Public Domain (`NOAA Open Data`) | **Verified Smoke/Compat Fixture** (Hawaiian 2014–2019) |
| **D2** | [`EPFL-ECEO/coralscapes`](https://huggingface.co/datasets/EPFL-ECEO/coralscapes) & `coralscapes_demo` | `ce6fa7f56460e1a8f683e4d73b2858145cf70020` / `7d12746c8c7fcc6507460d824967d5340cee5cd7` | `id2label.json` (`coralscapes-hard-coral-v1`); `coralscapes_demo_site23.png` (`f593854d...`) | `Apache-2.0` | **Verified Allowlist & Demo Scene** |
| **NOAA-VS** | NOAA CRW 5 km Virtual Stations (`lakshadweep`, `gulf_of_kutch`, `gulf_of_mannar`) | CRW v3.1 (`noaa-crw-v1`) | `.txt` (`15,312` daily rows `1985-01-01`..`2026-12-03` at baseline) | U.S. Gov / NOAA Open Data | **Verified & Retained** (live + cached) |
| **NOAA-OUT** | NOAA CRW 4-Month Outlook (`CFSv2 v5` 90% GIF) | `CFSv2 v5 (0.5°)` | `9d62e8a557d19ebc...` (2026-12-01) | U.S. Gov / NOAA Open Data | **Verified & Retained** (external forecast) |
| **REJ-1** | `ArniGoyal/Coral-Reef-Health-Monitoring` & `prithivMLmods/Coral-Health` | `main` / `097d5dad...` | Raw `.pth` pickle / uncurated `odbl` zip | MIT code only / `odbl` data | **Rejected** (`docs/PROVENANCE.md` §2) |

---

## 2. v0.3 Candidate Models, Datasets & Services (Audited in `M1`–`M4`; `M5` `PENDING`)

| Target Phase | Candidate Resource | Source / URL | Intended Role in v0.3 | Audit Status | Key Constraints & Verified Findings |
|---|---|---|---|---|---|
| **M1 (R2)** | `OpenCV` (`opencv-python-headless==5.1.0.95`) | PyPI (`cv2`) | Optional underwater preprocessing (WB, LAB CLAHE, contrast, denoise) | **VERIFIED (`M1`)** | `pip check` = 0 broken with `numpy==2.4.6`; D1 compat gate failed for classifier input -> `appliedToClassifier=false` (visual aid only) |
| **M1 (R2)** | [`facebook/sam2.1-hiera-tiny`](https://huggingface.co/facebook/sam2.1-hiera-tiny) | Hugging Face (`de431c4043854a71d8101e17995dfe596bf101a5`) | Zero-shot promptable segmentation (points/box) alongside `M3` | **VERIFIED (`M1`)** | `model.safetensors` (`48c14467...`), `apache-2.0`, `trust_remote_code=False`, `transformers==4.57.6`; warm `~1.2s` (`site23`), peak RSS `1,847.59 MB` |
| **M2 (R3)** | Historical NOAA CRW Virtual Station Series | `lakshadweep.txt`, `gulf_of_kutch.txt`, `gulf_of_mannar.txt` | Leak-free daily SST forecasting dataset (`L=60`, `H=7,14,30`) | **VERIFIED (`M2`)** | `15,312`–`15,313` daily rows (`1985-01-01`..`2026-12-03`/`04`), `100.0%` calendar coverage, `0` gaps/duplicates/sentinels; `First Valid DHW/BAA Date` `1985-03-25`/`31` respected |
| **M2 (R3)** | Custom PyTorch LSTM (`reefguard-lstm-sst-v03`) | Local CPU training (`experiments/v03/lstm_sst.py`) | 2-layer `hidden=64` LSTM (`L=60`, `H=7,14,30` SST) | **VERIFIED (`M2`)** | `models/v03/lstm/model.safetensors` (`394ad282...`, `agpl-3.0`); beats persistence & DOY climatology on `8/9` station-horizons (`0.3737°C` mean MAE); SST trajectory only |
| **M3 (R4)** | [BCO-DMO Dataset 773466 v2](https://www.bco-dmo.org/dataset/773466) / [ERDDAP](https://erddap.bco-dmo.org/) | BCO-DMO (`10.26008/1912/bco-dmo.773466.2`, `CC-BY-4.0`) | Global coral bleaching & CoRTAD environmental observations (`1980`–`2020`) | **VERIFIED (`M3`)** | ERDDAP serves v1; official v2 CSV (`78cc014b...`, `16,772,400` B) has `41,361` raw rows -> `17,368` labeled `(Site_ID, Date)` events (`11,068` sites). Excluded 24 full-archive CoRTAD summary cols + proxies. Missing benthic fields block live Indian station use |
| **M3 (R4)** | `xgboost==3.2.0` + `shap==0.51.0` (`TreeExplainer`) | PyPI + `models/v03/xgboost/model.ubj` | Retrospective bleaching classification (`>=10%`) + SHAP explanations | **VERIFIED (`M3`)** | Installed cleanly (`pandas==3.1.2`, `numpy==2.4.6`); `.ubj` reload delta `0.0`, `TreeExplainer` max additivity error `8.66e-06`; **Research-Only** (`live_integration_allowed=false`) |
| **M4 (R5)** | `USTP-CoralVision/CoralVision-AI-Datasets` | GitHub (`CoralVision-AI-v1/v2`) | Candidate coral detection dataset | **REJECTED (`M4`)** | Images gitignored/absent; ~3x Roboflow pre-augmented leakage (`115` train∩valid, `64` train∩test, `20` valid∩test in v2); duplicate class concepts |
| **M4 (R5)** | [`LibreYOLO/coral-lwptl`](https://huggingface.co/datasets/LibreYOLO/coral-lwptl) | Hugging Face (`e31fb6baf7481f11ce7abfea7826903f22ce285f`, `CC-BY-4.0`) | Coral detection dataset (`594` imgs `640x640`, 14 growth forms) | **AUDITED (`M4`)** | `118` adjacent `IMG_xxxx` frames leaked across default splits -> re-split into 11 sequence-disjoint clusters (`437`/`60`/`97` imgs), collapsed to 1-class `hard_coral` |
| **M4 (R5)** | [`NMFS-OSI/yolo11m-esa-coral-icra-detector`](https://huggingface.co/NMFS-OSI/yolo11m-esa-coral-icra-detector) | Hugging Face (`cbef406b4057be578c5f0d18a9690d35c3e40df4`, `agpl-3.0`) | ESA coral detector (*Isopora crateriformis*) | **VERIFIED SPECIALIST (`M4`)** | `.onnx` (`80,914,628` B, SHA-256 `3c1e73f8...`, `1035 ms` CPU); single-species specialist (`nc=1`, American Samoa), `0` detections `>=0.25` on `site23` -> NOT general coral detector |
| **M4 (R5)** | Ultralytics `YOLO11` (`YOLO11n` `.onnx` in `experiments/.venv-train`) | Isolated `experiments/.venv-train` (`AGPL-3.0`) + `onnxruntime` | Bounded CPU transfer learning on `LibreYOLO/coral-lwptl` (`hard_coral`) | **VERIFIED — GATED (`M4`)** | Exported to `yolo11n_coral_grouped.onnx` (`c243226e...`, `45.98 ms` CPU); sequence-grouped `mAP50=0.3914`, `R=0.3879` (< `0.45` gate) -> `enable_coral_detection=False`; COCO `yolo11n.pt` prohibited |
| **M4 (R5)** | [`ReefNet/ReefNet-1.0`](https://huggingface.co/datasets/ReefNet/ReefNet-1.0) & [`BobDerBaum/reefnet_species_images`](https://huggingface.co/datasets/BobDerBaum/reefnet_species_images) | HF (`2a9c3f1f...` / `924117ab...`, `CC-BY-NC-SA-4.0`) | Candidate taxonomic classification datasets (`365,030` patches) | **REJECTED FOR LIVE (`M4`)** | `Growthform` 100% null (`0/365,030`); `41/42` CoralNet source leakage across default splits; `CC-BY-NC-SA-4.0` NonCommercial license conflicts with AGPL-3.0 |
| **M4 (R5)** | [`EPFL-ECEO/coralscapes`](https://huggingface.co/datasets/EPFL-ECEO/coralscapes) + `torchvision` `EfficientNetV2-S` | HF (`ce6fa7f56460e1a8f683e4d73b2858145cf70020`, `Apache-2.0`) + `torchvision==0.29.2+cpu` | 4-class morphology classifier on dive-site-disjoint coral crops (`27`/`3`/`5` sites) | **VERIFIED (`M4`)** | `efficientnetv2s_coral_morphology.safetensors` (`d5105b05...`, `37.26 ms` CPU); test Acc `0.7599`, Macro F1 `0.6586` vs Majority (`0.3238`/`0.1223`) & Linear Probe (`0.6725`/`0.5698`); **PASSED** |
| **M5 (R6)** | ViT Attention Rollout / Transformer Grad-CAM | `M1` (`ViTForImageClassification`) | Class-conditional visual XAI on `14x14` patch tokens | `PENDING` | Requires `attn_implementation="eager"` (`sdpa` returns `attentions=None`) + parity check (`max |Δp| <= 1e-5`) |
| **M5 (R6)** | [Copernicus Marine Service](https://marine.copernicus.eu/) (`copernicusmarine`) | Official Copernicus Marine API | Ocean currents & biogeochemical context feasibility | `PENDING` | Check account/credential requirements, dataset IDs, resolution, latency, and license; do not fabricate credentials |

---

## 3. Python & Node Dependency Isolation Contract

### Verified Baseline `.venv` (`Python 3.11.4`, `pip check` = 0 broken)
Key pinned packages in baseline:
`fastapi==0.165.1`, `uvicorn==0.55.0`, `SQLAlchemy==2.1.10`, `alembic==1.20.1`, `psycopg==3.3.9`, `pydantic==2.14.4`, `pydantic-settings==2.16.4`, `reportlab==4.5.1`, `pillow==12.3.0`, `numpy==2.4.6`, `torch==2.15.0+cpu`, `torchvision==0.29.2+cpu`, `transformers==4.57.6`, `huggingface_hub==0.36.2`, `safetensors==0.8.0`, `pytest==8.4.2`, `httpx==0.29.0`, `requests==2.34.2`.

### Isolation Rule for v0.3 Packages
1. Before installing any new package (`opencv-python-headless`, `pandas`, `scikit-learn`, `xgboost`, `shap`, `matplotlib`, `scipy`, `ultralytics`, `onnxruntime`), run `.venv/bin/python -m pip install --dry-run <pkg>` and inspect whether it downgrades `numpy==2.4.6` or `torch==2.15.0+cpu` or breaks `pip check`.
2. Any package that conflicts with root `.venv` pins (expected risk: `shap` or `ultralytics` requiring `numpy < 2.x` or conflicting `torch` pins) MUST be installed strictly inside an isolated `experiments/.venv-train` environment, exporting verified, portable artifacts (`.ubj`/`.json`, `.onnx`, `safetensors`, precomputed evaluation JSON/PNGs) for the runtime backend.
3. All runtime additions go into `backend/requirements.txt` (or `experiments/requirements-v03.txt`), and training-only pins go into `experiments/requirements-v03-train.txt`.
