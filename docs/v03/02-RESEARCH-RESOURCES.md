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

## 2. v0.3 Candidate Models, Datasets & Services (To Be Audited in `M1`–`M5`)

| Target Phase | Candidate Resource | Source / URL | Intended Role in v0.3 | Audit Status | Key Constraints & Risks to Verify |
|---|---|---|---|---|---|
| **M1 (R2)** | `OpenCV` (`opencv-python-headless`) | PyPI (`cv2`) | Optional underwater preprocessing (WB, LAB CLAHE, contrast, denoise) | `PENDING` | Check PyPI install parity against `numpy==2.4.6` via `pip install --dry-run`; keep original RGB intact |
| **M1 (R2)** | [`facebook/sam2.1-hiera-tiny`](https://huggingface.co/facebook/sam2.1-hiera-tiny) | Hugging Face | Zero-shot promptable segmentation (points/box) alongside `M3` | `PENDING` | Verify `transformers==4.57.6` `Sam2Model`/`Sam2Processor` support, `safetensors` availability (reject unsafe `.pt` pickle), CPU latency (`<30s`), and RAM alongside `M1`+`M3` |
| **M2 (R3)** | Historical NOAA CRW Virtual Station Series | `lakshadweep.txt`, `gulf_of_kutch.txt`, `gulf_of_mannar.txt` | Leak-free daily SST forecasting dataset (`L=60`, `H=7,14,30`) | `PENDING` | Check `First Valid DHW/BAA Date` (`1985 25/31 03`), date gaps, duplicates, sentinels, and station parity |
| **M2 (R3)** | Custom PyTorch LSTM (`torch.nn.LSTM`) | Local training (`experiments/v03/lstm_sst.py`) | CPU SST time-series baseline (`32`/`64` hidden, 1–2 layers) | `PENDING` | Must beat or compare honestly against persistence and train-only DOY climatology; save via `safetensors` or `weights_only=True` `state_dict` |
| **M3 (R4)** | [BCO-DMO Dataset 773466](https://www.bco-dmo.org/dataset/773466) / [ERDDAP](https://erddap.bco-dmo.org/) | BCO-DMO / van Woesik & Kratochwill (2022) | Global coral bleaching & CoRTAD environmental observations | `PENDING` | Inspect license, schema, missingness, same-`(Site_ID, Date)` duplicates, proxy columns (`Percent_Bleaching`), and live predictor parity vs NOAA `.txt` |
| **M3 (R4)** | `XGBoost` + `shap.TreeExplainer` | PyPI (`xgboost`, `shap`, `scikit-learn`, `pandas`) | Retrospective bleaching classification + genuine SHAP attributions | `PENDING` | Check `.venv` compatibility; save strictly as `.ubj`/`.json`; test `.ubj` reload + `TreeExplainer` `base_score` compatibility |
| **M4 (R5)** | `CoralVision-AI-Datasets` | Public repository / HF / GitHub | Candidate coral detection dataset | `PENDING` | Verify existence, public access, box annotations, license, duplicates, and video-frame leakage |
| **M4 (R5)** | `LibreYOLO/coral-lwptl` | GitHub / HF | Candidate coral detection dataset/model | `PENDING` | Verify license, box schema, classes, and weight provenance |
| **M4 (R5)** | [`NMFS-OSI/yolo11m-esa-coral-icra-detector`](https://huggingface.co/NMFS-OSI/yolo11m-esa-coral-icra-detector) | Hugging Face | ESA coral detector (*Isopora crateriformis*) | `PENDING` | **Domain warning:** single-species specialist (`Isopora crateriformis`), AGPL/GPL check, `.pt` pickle safety; cannot be presented as general coral detector |
| **M4 (R5)** | Ultralytics `YOLO11` (`YOLO11n`) | PyPI (`ultralytics`) / ONNX Runtime | Bounded CPU transfer learning for coral detection (if audited dataset permits) | `PENDING` | Check AGPL-3.0 alignment; isolate `ultralytics` in `experiments/.venv-train` if conflicts; export verified weights to `.onnx` for runtime inference; **never** expose COCO `yolo11n.pt` |
| **M4 (R5)** | `ReefNet-1.0` & [`BobDerBaum/reefnet_species_images`](https://huggingface.co/datasets/BobDerBaum/reefnet_species_images) | HF / ReefNet | Candidate taxonomic classification datasets | `PENDING` | Audit class counts, label reliability (genus/morphology vs species), license, image sizes, and site/survey grouping |
| **M4 (R5)** | `CoralNet` / `Coralscapes` + `torchvision` `EfficientNetV2-S` | `torchvision.models.efficientnet_v2_s` | Genus/morphology coral patch classifier | `PENDING` | Train classification head on audited crops with grouped splits; save via `safetensors` / `weights_only=True` |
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
