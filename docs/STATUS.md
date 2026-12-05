# Implementation status ledger
Updated 2026-12-05 (Phase 1 Feasibility Gate completed on target machine). Phase 1 verified environment, Git hygiene, Python `.venv`, AGPL-3.0 licensing & permissive alternatives, NOAA live/offline fetch & schema/alert verification, M1 ViT online/offline classification on 20 deterministic D1 test-split patches, and optional M3 SegFormer feasibility. Backend and frontend are not yet built (awaiting Phase 1 Gate signoff).

| Gate | Status | Evidence / owner |
|---|---|---|
| Model license decision | **pending stakeholder signoff** (engineering review complete) | `docs/PROVENANCE.md` §2–3: M1 (`agpl-3.0`) viable if full Corresponding Source + AGPL-3.0 notices/UI offer are maintained; no verified permissive-license alternative exists (M4 & `prithivMLmods/Coral-Health` rejected). |
| Environment inventory | **passed** | `scripts/bootstrap_env.sh`, `artifacts/pip-freeze.txt`, `python -m pip check` (0 broken), `python -m unittest discover -s tests -v` (7/7 OK). |
| Health POC | **passed** (T05/T06/T08 baseline) | `artifacts/health.json`, `artifacts/health-offline.json`, `artifacts/samples/manifest.csv`, `artifacts/health-{online,offline}.time.txt`. |
| NOAA live/cache POC | **passed** (T09/T11 baseline) | `artifacts/noaa/{lakshadweep,gulf_of_kutch,gulf_of_mannar}.{json,snapshot.json}` + raw `.txt` snapshots. |
| Segmentation POC | **passed (timeboxed feasibility)** | `artifacts/segmentation/{result.json,semantic-mask.png,overlay.png,hard-coral-mask.png}`, `artifacts/segment.time.txt`. Peak RSS ~5.57 GiB at 2048×1024 (`do_resize: false`). |
| API + DB | pending | Phase 2 |
| Frontend end-to-end | pending | Phase 3 |
| P0 acceptance | pending | Phase 4 |
| P1 feature decision | **recommended** | Recommend S12 (PDF export) + S13 (NOAA 4-month outlook link/reference); S11 (SegFormer) conditional on strict <=1024px resize/memory cap. |
| Handover and guide signoff | pending | Phase 5 |

## Phase 1 Execution Log (2026-12-05 UTC)

### 1. Repo & Hygiene Check
- Verified `.gitignore` excludes `.venv/`, `.env`, `.env.*` (`!.env.example`), `artifacts/`, `models/`, `datasets/`, `uploads/`, `cache/`, `reports/`, `*.pt`, `*.pth`, `*.onnx`, `*.safetensors`, `*.sqlite3`, `references/original-project-documents/`.
- Initialized Git repository (`git init`) and created baseline commit `560d93b` (`27` starter files; `references/` and `.agents/` excluded). Verified via `git status --short --ignored` and `git ls-files`.

### 2. Target Machine & Python `.venv`
- **Host:** Linux `6.2.0-39-generic` x86_64, 12th Gen Intel Core i5-12500H (16 logical CPUs), 15 GiB RAM (8.9 GiB available), 101 GiB disk free, no GPU (`MODEL_DEVICE=cpu`), Python `3.11.4`, Node `v22.14.0`, npm `10.9.2`, Docker `25.0.2`, Git `2.46.2`.
- **Commands (exit 0):**
  - `bash scripts/bootstrap_env.sh` (creates `.venv`, installs `torch==2.15.0+cpu`, `torchvision==0.29.2+cpu`, `-r experiments/requirements-vision.txt`, runs `python -m pip check` -> `No broken requirements found.`, freezes `artifacts/pip-freeze.txt`, runs `python -m unittest discover -s tests -v` -> `Ran 7 tests in 0.000s OK`).

### 3. Upstream Model & Licensing Inspection
- **M1:** `NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1` | SHA `678da240bd46d5a00d5d0f26cd5e4e129685ca71` | `agpl-3.0` | `model.safetensors` (`343,223,968` B, SHA-256 `a0f055483ce001e14a031812e841e256cad5dac40dd1a21b7872d4b7cdc8d433`) | `id2label={"0":"CORAL","1":"CORAL_BL"}`.
- **M2:** `NMFS-OSI/yolo11n-cls-noaa-esd-coral-bleaching` | SHA `56a5d866f49def36c12f2f0b8af9b7af63968de0` | `agpl-3.0` | `.pt`/`.onnx` only (no safetensors); fallback unnecessary since M1 warm latency is <0.2s.
- **M3:** `EPFL-ECEO/segformer-b2-finetuned-coralscapes-1024-1024` | SHA `c4bf10da31d01e6d628da7febec9dc52f8c708e4` | `apache-2.0` | `model.safetensors` (`109,560,912` B, SHA-256 `853d082141c43113cafe81b90aeb9c730a6f3f7c017293efb628f5e3a7ddebe4`). **Note:** `config.json` `id2label` contains numeric strings `0..39` and stale ImageNet `label2id`; authoritative class names live in `EPFL-ECEO/coralscapes/id2label.json` (SHA `ce6fa7f56460e1a8f683e4d73b2858145cf70020`).
- **M4 & HF Permissive Search:** `ArniGoyal/Coral-Reef-Health-Monitoring` (MIT code only; unvetted `.pth` pickle weights, 3-class taxonomy) and `prithivMLmods/Coral-Health` (Apache-2.0 SigLIP2 weights trained on uncurated `odbl` `aneeshd27/Corals-Classification` zip dataset) lack scientific/provenance validation and are rejected. See `docs/PROVENANCE.md` §2–3.

### 4. NOAA Live & Offline POC
- **Commands (all exit 0):**
  - `python3 experiments/noaa_station.py --region lakshadweep --days 90 --out artifacts/noaa`
  - `python3 experiments/noaa_station.py --region gulf_of_kutch --days 90 --out artifacts/noaa`
  - `python3 experiments/noaa_station.py --region gulf_of_mannar --days 90 --out artifacts/noaa`
  - `python3 experiments/noaa_station.py --region lakshadweep --days 30 --out artifacts/noaa --offline`
- **Observations:** All 3 files have 15,334 lines / 15,312 daily rows (`1985-01-01` to `2026-12-03`). Latest observation date `2026-12-03` (`delayed: false`):
  - `lakshadweep` (`10.325, 72.875`), SHA-256 `dbed6d982c1fa42b6e50929743d81c0c279221b740c20df4b4c2bbeaa8375d36`: `sst_c=30.35`, `anomaly_c=1.96`, `hotspot_c=0.43`, `dhw_c_weeks=0.0`, `alert_code=1` (Bleaching Watch); offline re-read returned `status="cached"`, 30 rows.
  - `gulf_of_kutch` (`22.225, 69.575`), SHA-256 `448d7288e7ee03f65fbffbffb9681a369a367895c6ec733f62e980bff52b0f9d`: `sst_c=26.56`, `anomaly_c=0.856`, `hotspot_c=0.0`, `dhw_c_weeks=0.0`, `alert_code=0` (No Stress). Historical scan confirmed codes `0..6` matching NOAA CRW v3.1 (Dec 2023) 0–7 alert scale.
  - `gulf_of_mannar` (`8.85, 78.975`), SHA-256 `774b2019ba8091c3f804116d7182ba4038f07bbe0c4eba8e9f4919084d27ac1c`: `sst_c=28.84`, `anomaly_c=1.086`, `hotspot_c=0.0`, `dhw_c_weeks=0.0`, `alert_code=0` (No Stress).
  - Headers record `First Valid DHW Date: 1985 25 03` and `First Valid BAA Date: 1985 31 03` (`YYYY DD MM`); zero sentinel values (`<= -99` / `>= 999`) found in current rows.

### 5. Health Classifier Functional Smoke Test (M1 on 20 D1 Test Patches)
- **Dataset:** `NMFS-OSI/NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset` (SHA `8175d66ef0346795ace415b8b3950ee612ae1463`, Public Domain, Hawaiian Archipelago 2014–2019). Deterministically sampled 10 `CORAL` + 10 `CORAL_BL` test-split patches (`artifacts/samples/manifest.csv`).
- **Commands (exit 0):**
  - Online: `HF_HOME="$PWD/models/hf-cache" /usr/bin/time -v .venv/bin/python experiments/health_smoke.py --revision 678da240bd46d5a00d5d0f26cd5e4e129685ca71 ... --out artifacts/health.json`
  - Offline: `HF_HOME="$PWD/models/hf-cache" /usr/bin/time -v .venv/bin/python experiments/health_smoke.py --revision 678da240bd46d5a00d5d0f26cd5e4e129685ca71 ... --out artifacts/health-offline.json --offline`
- **Measured Performance & Determinism:**
  - Online load (incl. download): `87,205.78 ms`, Peak RSS `765,328 KiB` (~747 MiB).
  - Offline cached load: `52.85 ms`, Peak RSS `739,540 KiB` (~722 MiB).
  - Offline inference latency: first image `561.53 ms`, warm mean (images 2–20) `191.17 ms` (steady state `135.91–151.65 ms`; well `< 30s` -> synchronous `201` POST `/api/v1/surveys` recommended).
  - Repeat-run consistency (T08): max absolute score delta `0.0`; max `|sum(scores)-1.0|` = `8.94e-08`.
- **Functional Smoke Test Outcomes (20-patch deterministic subset; NOT validated generalization accuracy):**
  - Confusion matrix: `CORAL`->`CORAL`: `10`, `CORAL`->`CORAL_BL`: `0`; `CORAL_BL`->`CORAL_BL`: `8`, `CORAL_BL`->`CORAL`: `2` (`MAI-B4005_2019_01_20316` at `0.533` CORAL, `MAI-B4036_2019_05_27786` at `0.688` CORAL).
  - Sample accuracy `0.90` (18/20); `CORAL` recall `1.00` (10/10); `CORAL_BL` recall `0.80` (8/10); `reviewRequired` (`<0.70`) flagged `4/20` (catching both misclassifications).

### 6. Optional Segmentation Smoke Test (M3)
- **Command (exit 0):** `HF_HOME="$PWD/models/hf-cache" /usr/bin/time -v .venv/bin/python experiments/segment_smoke.py --revision c4bf10da31d01e6d628da7febec9dc52f8c708e4 --image artifacts/samples/coralscapes_demo_site23.png --out artifacts/segmentation --hard-coral-id 4 --hard-coral-id 6 --hard-coral-id 16 --hard-coral-id 17 --hard-coral-id 19 --hard-coral-id 22 --hard-coral-id 25 --hard-coral-id 27 --hard-coral-id 28 --hard-coral-id 31 --hard-coral-id 33 --hard-coral-id 34 --hard-coral-id 36`
- **Measured Metrics (`2048×1024` input):** `loadMs=30,403.84 ms`, `elapsedMs=15,219.07 ms` (15.22s), Peak RSS **`5,844,220 KiB` (~5.57 GiB)**, `visibleHardCoralFraction=0.0898`. Note high RAM due to `do_resize: false` in M3 preprocessor.

## Decisions and deviations
- 2026-12-05 (Phase 1): Confirmed `M1` (`NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1`, SHA `678da240bd46d5a00d5d0f26cd5e4e129685ca71`) meets runtime/memory/determinism criteria (`~0.14–0.19s` warm, `~722 MiB` RSS) and supports synchronous `201` `POST /api/v1/surveys`. Awaiting stakeholder Gate 1 confirmation of AGPL-3.0 compliance (full source + AGPL-3.0 notices/UI offer) before Phase 2.
- 2026-12-05 (Phase 1): Documented `NOAA CRW v3.1` 0–7 alert code mapping (`0..6` observed in `gulf_of_kutch.txt`) and `First Valid DHW/BAA Date` (`YYYY DD MM`) header convention for Phase 2 backend parser.
- 2026-12-05 (Phase 1): Identified M3 `config.json` `id2label` limitation (`0..39` integers only) and `5.57 GiB` peak RSS at `2048×1024`; if S11 is included in P1, backend must use pinned `EPFL-ECEO/coralscapes/id2label.json` + input dimension cap (`<=1024px`) / on-demand memory guard.

## Contributors and acknowledgement
- Record actual contributions and permitted third-party source/model reuse. Do not invent training, results, dates or contribution history.
- Third-party resources documented in `docs/PROVENANCE.md` (NOAA PIFSC ESD ViT M1 & Dataset D1, NOAA Coral Reef Watch Virtual Stations, EPFL ECEO Coralscapes / SegFormer M3).
