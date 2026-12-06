# ReefGuard AI — Provenance, Licensing Review & Resource Manifest

**Updated:** 2026-12-05 (Phase 5 Handover — synchronized with `LICENSE`, `NOTICE`, `README.md`, and `docs/DEPLOY.md`)  
**Scope:** Local Semester I prototype verification ledger. All hashes, revisions, file sizes, and measurements below were captured directly on the target machine on 2026-12-05.

---

## 1. Environment & Pinned Vision Runtime

| Item | Verified Value |
|---|---|
| **OS / Kernel** | Linux `6.2.0-39-generic` (`x86_64`, Ubuntu SMP) |
| **CPU / GPU** | 12th Gen Intel(R) Core(TM) i5-12500H (16 logical CPUs), no GPU (`nvidia-smi` absent, `MODEL_DEVICE=cpu`) |
| **RAM / Disk** | 15 GiB RAM (8.9 GiB available at inspection), 4.0 GiB swap; 101 GiB free on `/dev/nvme0n1p6` |
| **Python / Node / Docker / Git** | Python `3.11.4`, Node `v22.14.0` (`npm 10.9.2`), Docker `25.0.2`, Git `2.46.2` |
| **Pinned Python Vision Packages** | `torch==2.15.0+cpu`, `torchvision==0.29.2+cpu`, `transformers==4.57.6`, `huggingface_hub==0.36.2`, `safetensors==0.8.0`, `pillow==12.3.0`, `numpy==2.4.6` (full freeze in `artifacts/pip-freeze.txt`; `pip check`: no broken requirements) |

---

## 2. Model Registry & Pinned Revisions

### M1 — Primary Hard-Coral Bleaching Classifier (`NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1`)
- **Upstream URL:** `https://huggingface.co/NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1`
- **Pinned 40-char Commit SHA:** `678da240bd46d5a00d5d0f26cd5e4e129685ca71`
- **Architecture:** `ViTForImageClassification` (base: `google/vit-base-patch16-224`, 224×224 RGB)
- **Validated `config.json` `id2label`:** `{"0": "CORAL", "1": "CORAL_BL"}`
- **Safe Weight Format:** `model.safetensors` (`343,223,968` bytes; verified local SHA-256 `a0f055483ce001e14a031812e841e256cad5dac40dd1a21b7872d4b7cdc8d433`). Also contains `.onnx` (`343,498,732` bytes) and TorchScript `.pt` (`343,669,032` bytes); Phase 1 uses `model.safetensors` only with `trust_remote_code=False`, `use_safetensors=True`.
- **Stated License:** `agpl-3.0` (HF model card YAML metadata; no separate `LICENSE` file in repository).
- **Attribution & Disclaimer:** Pacific Islands Fisheries Science Center (2025), Ecosystem Sciences Division (ESD), NOAA. Scientific product, not official NOAA/DOC communication; no endorsement implied.
- **Local Smoke Status:** Loaded online & offline (`HF_HOME=./models/hf-cache`), deterministic (`0.0` max score delta across repeat runs), `191.17 ms` mean warm latency (~`136–152 ms` steady state), `~722–747 MiB` peak RSS.

### M2 — Lightweight Classifier Fallback (`NMFS-OSI/yolo11n-cls-noaa-esd-coral-bleaching`)
- **Upstream URL:** `https://huggingface.co/NMFS-OSI/yolo11n-cls-noaa-esd-coral-bleaching`
- **Pinned 40-char Commit SHA:** `56a5d866f49def36c12f2f0b8af9b7af63968de0`
- **Architecture:** Ultralytics `YOLO11n-cls` (224×224 binary image classifier, **not** an object detector).
- **Weight Files Inspected:** `yolov11n-cls-noaa-esd-coral-bleaching-classifier.pt` (`3,212,543` bytes, LFS SHA-256 `83b646f93db1f36e53f6e3c9a231fc32520d56c6aff4b1ac1250adb87e1e29ed`), `yolov11n-cls-noaa-esd-coral-bleaching-classifier.onnx` (`6,151,791` bytes, LFS SHA-256 `62ad3a89f56e2be20051f4a285b0baf0fcb43ee64585bc816ddcb8744e647ea9`). **No `safetensors` weights available.**
- **Stated License:** `agpl-3.0` (inherits Ultralytics YOLO11 AGPL-3.0).
- **Phase 1 Disposition:** Not needed as a runtime fallback because M1 runs at `~0.14–0.19s` per patch on CPU (well below the 30s threshold), uses `safetensors` without pickle risks, and M2 shares the identical `agpl-3.0` license constraint.

### M3 — Optional P1 Semantic Segmentation (`EPFL-ECEO/segformer-b2-finetuned-coralscapes-1024-1024`)
- **Upstream URL:** `https://huggingface.co/EPFL-ECEO/segformer-b2-finetuned-coralscapes-1024-1024`
- **Pinned 40-char Commit SHA:** `c4bf10da31d01e6d628da7febec9dc52f8c708e4`
- **Architecture:** `SegformerForSemanticSegmentation` (`nvidia/mit-b2` backbone fine-tuned on Coralscapes at 1024×1024; `preprocessor_config.json` has `do_resize: false`).
- **Safe Weight Format:** `model.safetensors` (`109,560,912` bytes; verified local SHA-256 `853d082141c43113cafe81b90aeb9c730a6f3f7c017293efb628f5e3a7ddebe4`).
- **Stated License:** `apache-2.0`
- **CRITICAL `config.json` FINDING:** M3's `config.json` sets `"id2label": {"0": 0, ..., "39": 39}` (numeric IDs only) and retains stale ImageNet-1k labels in `"label2id"`. The authoritative 39 semantic class names (`1`..`39`, with `0` = `semantic_loss_ignore_index`) reside in the Coralscapes dataset repository `EPFL-ECEO/coralscapes` (`id2label.json`, SHA `ce6fa7f56460e1a8f683e4d73b2858145cf70020`, `apache-2.0`).
- **Reviewed Hard-Coral ID Allowlist (13 live/bleached Scleractinian hard-coral classes from Coralscapes `id2label.json`):**
  - `4`: `other coral bleached`
  - `6`: `other coral alive`
  - `16`: `massive/meandering bleached`
  - `17`: `massive/meandering alive`
  - `19`: `branching bleached`
  - `22`: `branching alive`
  - `25`: `acropora alive`
  - `27`: `turbinaria`
  - `28`: `table acropora alive`
  - `31`: `pocillopora alive`
  - `33`: `meandering bleached`
  - `34`: `stylophora alive`
  - `36`: `meandering alive`
  - *Explicitly excluded:* Dead coral classes (`3`, `20`, `23`, `32`, `37`), hydrocoral/fire coral (`21`: `millepora`), algae/rubble/sand/unknown hard substrate (`5`, `10`, `12`, `18`), background/dark/fauna/transect (`1`, `2`, `7`, `8`, `9`, `11`, `13`, `14`, `15`, `24`, `26`, `29`, `30`, `35`, `38`, `39`).
- **Local Smoke Status:** Tested on `artifacts/samples/coralscapes_demo_site23.png` (`2048×1024`, `EPFL-ECEO/coralscapes_demo` SHA `7d12746c8c7fcc6507460d824967d5340cee5cd7`): `loadMs=30,403.84 ms` (cold download), `elapsedMs=15,219.07 ms` (15.22s), **peak RSS `5,844,220 KiB` (~5.57 GiB)** at native `2048×1024`. With Phase 4B `SEGMENTATION_MAX_DIM=1024` (`1024×512` input resize + upsample to `2048×1024` mask), runtime is **`~3.29–4.33 s`** and peak RSS is **`~1.97 GiB`**. Runtime allowlist manifest stored in `backend/app/data/coralscapes_hard_coral_allowlist.json` (`coralscapes-hard-coral-v1`).

### M4 & Other Permissive Classifier Candidates Investigated (Rejected)
| Candidate | Source & SHA/Branch | Stated License | Evaluation & Reason for Rejection |
|---|---|---|---|
| **M4** `ArniGoyal/Coral-Reef-Health-Monitoring` | GitHub `main` | `MIT` (repo code only) | Only code (`app.py`) has MIT `LICENSE`. Weights (`coral_mobilenet_ckpt.pth`, 9.15 MB) are raw PyTorch pickle (`torch.load` without `weights_only=True`), trained on Kaggle `sonainjamil/bhd-corals` with unverified image licensing/provenance, and output 3 classes (`Bleached`, `Dead`, `Healthy`) incompatible with P0 binary hard-coral contract. |
| `prithivMLmods/Coral-Health` | HF `097d5dada2dcd7fc8d43274c47a1131b75f39b20` | `apache-2.0` (`SiglipForImageClassification`, `model.safetensors` 371.6 MB) | Fine-tuned from `google/siglip2-base-patch16-224` on `aneeshd27/Corals-Classification` (SHA `b174c32b24aed94c4b933baa9db52463b922d298`, `license: odbl`). Dataset consists of 3 uncurated `.zip` archives with zero taxonomic, geographic, annotation, or scientific provenance documentation; model itself lacks agency/peer-reviewed validation. Rejected due to unverified dataset/scientific provenance and ODbL share-alike ambiguity. |
| `aprlkhrnss/healthy_bleached_coral_classification`, `coralgables/health`, `janvi-rajesh/coral-health-models` | Hugging Face | None specified | No license metadata, no model card provenance, 0 downloads. Rejected. |

---

## 3. AGPL-3.0 Licensing Review (M1 / M2)

*Note: Engineering compliance analysis, not formal legal counsel.*

1. **Applicable License:** Both **M1** (`NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1`) and **M2** (`NMFS-OSI/yolo11n-cls-noaa-esd-coral-bleaching`) specify `license: agpl-3.0` in their Hugging Face model cards. Although M1 is fine-tuned from `google/vit-base-patch16-224` (Apache-2.0) on NOAA PIFSC ESD imagery (Public Domain), the model weights themselves are published under **GNU Affero General Public License v3.0 (AGPL-3.0)**.
2. **Core Obligations for Distribution & Network Deployment:**
   - **Notice & License Preservation (Sections 4–6):** Any redistribution or deployment of covered software/weights must retain original copyright/provenance notices, disclaimers of warranty, and include the full AGPL-3.0 license text.
   - **Remote Network Interaction (Section 13):** Unlike standard GPLv3, AGPL-3.0 explicitly triggers copyleft obligations when users interact with a modified or combined covered program **remotely over a computer network** (e.g., if the FastAPI backend + web UI serves M1 inference over HTTP beyond local single-user execution). In that scenario, every network user must be given a **prominent opportunity to receive the Corresponding Source** of the combined/modified covered work from a network server at no charge under AGPL-3.0.
   - **Commercial / Academic Use:** Academic or paid delivery is **not** exempt from AGPL-3.0 source-availability obligations.
3. **Permissive Alternative Check:** As documented in Section 2, **no verified, scientifically documented permissive-license (MIT/Apache-2.0/BSD/CC0) hard-coral bleaching patch classifier exists** on Hugging Face or GitHub as of 2026-12-05.
4. **Gate Disposition Options for Stakeholder Signoff:**
   - **Option A (Recommended for Semester I Prototype):** Proceed with **M1** under AGPL-3.0 compliance by: (i) licensing/offering the ReefGuard AI application Corresponding Source under AGPL-3.0-compatible terms (including an explicit `LICENSE` and prominent source-offer notice in `/about` and README), (ii) preserving all NOAA PIFSC ESD citations and non-endorsement disclaimers, and (iii) defaulting to local single-user binding (`127.0.0.1`) while keeping full source available if deployed on a lab/demo network.
   - **Option B (If AGPL-3.0 Cannot Be Met):** Per `docs/02-SEMESTER-1-SCOPE.md`, if stakeholders prohibit AGPL-3.0 source-sharing for the target deployment, **halt release of the AI classification feature** rather than substituting unvetted weights (`M4` or `prithivMLmods/Coral-Health`).

---

## 4. Datasets & Deterministic Sample Fixtures

### D1 — `NMFS-OSI/NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset`
- **Upstream URL:** `https://huggingface.co/datasets/NMFS-OSI/NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset`
- **Pinned Commit SHA:** `8175d66ef0346795ace415b8b3950ee612ae1463`
- **Stated License:** Public Domain (`NOAA Open Data | Public Access`, `https://data.noaa.gov/`)
- **Structure & Counts Verified:** `10,419` 224×224 PNG patches across `train` (`4,541 CORAL + 2,751 CORAL_BL = 7,292`), `val` (`973 CORAL + 589 CORAL_BL = 1,562`), and `test` (`974 CORAL + 591 CORAL_BL = 1,565`). Origin: Hawaiian Archipelago benthic surveys (2014–2019).
- **Local Phase 1 Manifest (`artifacts/samples/manifest.csv`):** 20 deterministically sampled `test/` patches (uniform stride across sorted filenames: 10 `CORAL`, 10 `CORAL_BL`), never committed to Git.

### D2 — Coralscapes Scene Fixture (`EPFL-ECEO/coralscapes` & `coralscapes_demo`)
- **Dataset SHA:** `ce6fa7f56460e1a8f683e4d73b2858145cf70020` (`apache-2.0`; `id2label.json` used for M3 taxonomy mapping).
- **Demo Space Fixture:** `EPFL-ECEO/coralscapes_demo` SHA `7d12746c8c7fcc6507460d824967d5340cee5cd7`, file `assets/examples/site23_000055_008700_leftImg8bit.png` (`2048×1024`, SHA-256 `f593854d5cbb0f65911bc56db8912b1082be13da054883dc0986d75fff2ed87b`), stored locally at `artifacts/samples/coralscapes_demo_site23.png` (ignored by Git).

---

## 5. NOAA Coral Reef Watch Virtual Station Data

Live snapshots fetched 2026-12-05 UTC via `experiments/noaa_station.py` (all 3 files contain `15,334` lines / `15,312` daily rows from `1985-01-01` to `2026-12-03`):

| Region ID | Station Name | Marker (`lat, lon`) | `rawSha256` | Latest Obs Date | Latest `BAA_7day_max` |
|---|---|---|---|---|---|
| `lakshadweep` | `Lakshadweep, India` | `10.325, 72.875` | `dbed6d982c1fa42b6e50929743d81c0c279221b740c20df4b4c2bbeaa8375d36` | `2026-12-03` | `1` (Bleaching Watch; SST 30.35 °C, SSTA +1.96 °C, HS 0.43 °C, DHW 0.0) |
| `gulf_of_kutch` | `Gulf of Kutch, India` | `22.225, 69.575` | `448d7288e7ee03f65fbffbffb9681a369a367895c6ec733f62e980bff52b0f9d` | `2026-12-03` | `0` (No Stress; SST 26.56 °C, SSTA +0.856 °C, HS 0.0, DHW 0.0) |
| `gulf_of_mannar` | `Gulf of Mannar` | `8.85, 78.975` | `774b2019ba8091c3f804116d7182ba4038f07bbe0c4eba8e9f4919084d27ac1c` | `2026-12-03` | `0` (No Stress; SST 28.84 °C, SSTA +1.086 °C, HS 0.0, DHW 0.0) |

### Verified Parser & Methodology Findings (`docs/05`)
1. **Header Date Order (`YYYY DD MM`):** Raw headers report `First Valid DHW Date: 1985 25 03` (1985-03-25) and `First Valid BAA Date: 1985 31 03` (1985-03-31). Rows from `1985-01-01` to `1985-03-30` exist in the table with `0.0000` / `0` values, so historical queries must respect NOAA's indicated first-valid dates rather than treating pre-Apr 1985 DHW/BAA zeros as valid observations.
2. **Sentinels:** Zero sentinel values (`<= -99` or `>= 999`) were present in the 3 downloaded files, though the conservative sentinel-to-`null` guard in `experiments/noaa_station.py` must be preserved in production.
3. **Alert Scale (`BAA_7day_max` 0–7):** Empirical scan of `gulf_of_kutch.txt` found codes `{0, 1, 2, 3, 4, 5, 6}` (including 54 rows at code `5` and 19 rows at code `6` in 2020), confirming NOAA CRW v3.1 (Dec 2023) expanded 0–7 scale verified against `https://coralreefwatch.noaa.gov/product/5km/index_5km_baa.php`:
   - `0`: No Stress (`HS <= 0`)
   - `1`: Bleaching Watch (`0 < HS < 1`)
   - `2`: Bleaching Warning (`HS >= 1`, `DHW < 4`)
   - `3`: Bleaching Alert Level 1 (`4 <= DHW < 8`)
   - `4`: Bleaching Alert Level 2 (`8 <= DHW < 12`)
   - `5`: Bleaching Alert Level 3 (`12 <= DHW < 16`)
   - `6`: Bleaching Alert Level 4 (`16 <= DHW < 20`)
   - `7`: Bleaching Alert Level 5 (`DHW >= 20`)
4. **Spatial Caveat:** Polygon middle coordinates represent 5 km regional satellite virtual stations, **not** point colony sensors.

### External NOAA 4-Month Coral Bleaching Outlook (P1 S13)
- **Product:** NOAA Coral Reef Watch 4-Month Coral Bleaching Outlook (CFSv2 v5, 90% probabilistic, `0.5 degree` global resolution)
- **Product Page:** `https://coralreefwatch.noaa.gov/satellite/bleachingoutlook_cfs/index_all.php`
- **90%-Probability CFSv2 v5 Map URL:** `https://coralreefwatch.noaa.gov/satellite/bleachingoutlook_cfs/current_image/090pct/cur_web_cfsv2_outlook-4mon_v5_090pct_45ns.gif`
- **Verified Snapshot (2026-12-05 UTC):** `issuedAt = 2026-12-01T15:04:10+00:00` (`Last-Modified`), `rawSha256 = 9d62e8a557d19ebc1c1ee7c684fccb2d13c83080b49278ce40c1a00212a300a0` (`9,230` B). Explicitly labelled as an external NOAA CFSv2 v5 experimental outlook—never presented as an original ReefGuard LSTM/XGBoost forecast.
