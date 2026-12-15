# 03 | Research resources and dependency registry
**Verification date:** 2026-12-05. Status “listing verified” means the web page or metadata was accessible, not that weights were downloaded or inference was executed. Preserve citations in About, README and final report. Record exact immutable revision and SHA-256 locally after download.

## Approved candidate models
| ID | Source and task | Status / license | Decision |
|---|---|---|---|
| M1 | [NOAA ESD Coral Bleaching ViT](https://huggingface.co/NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1) · 224px patch classification | Listing, config and card verified; AGPL-3.0 | Primary subject to license/runtime gate |
| M2 | [NOAA YOLO11n-cls](https://huggingface.co/NMFS-OSI/yolo11n-cls-noaa-esd-coral-bleaching) · 224px patch classification | Listing verified; AGPL-3.0 | Lightweight alternative; NOT detector |
| M3 | [EPFL SegFormer B2](https://huggingface.co/EPFL-ECEO/segformer-b2-finetuned-coralscapes-1024-1024) · semantic segmentation | Listing verified; Apache-2.0 | P1 auto ROI; model configuration must be inspected locally |
| M4 | [MobileNetV2 project](https://github.com/ArniGoyal/Coral-Reef-Health-Monitoring) · 3-class health | Repository verified; MIT code, weight/dataset terms and evaluation not established | Investigate only if needed; do not unpickle arbitrary weights |
| M5 | [CoralSCOP code](https://github.com/zhengziqiang/CoralSCOP), [checkpoint lead](https://huggingface.co/reefsupport/CoralSCOP) | Prior research lead; license/runtime not revalidated | Semester II or experimental P1 |

M1 source config: `id2label={0:CORAL,1:CORAL_BL}`, architecture ViTForImageClassification. Published withheld-test accuracy 0.85; class recall 0.91 and 0.75 respectively. These are original model-card figures, not our results. [Config](https://huggingface.co/NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1/raw/main/config.json). M2 card reports 89.8% top-1 on source evaluation; reported timing is not a CPU promise. M3 card describes 1024-square training and recommends tiling for other scales. Use model's own processor, not hand-guessed normalization. No need for paid HF Jobs or remote inference.

## Dataset registry
| ID | Source | Use / caution |
|---|---|---|
| D1 | [NMFS-OSI NOAA ESD dataset](https://huggingface.co/datasets/NMFS-OSI/NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset) | Verified card: 10,419 patches; 7,292 train + 1,562 validation + 1,565 test; Hawaiian imagery 2014–19. Dataset license field not clearly specified; verify terms before redistributing images. |
| D2 | [Coralscapes](https://josauder.github.io/coralscapes/) / [dataset](https://huggingface.co/datasets/EPFL-ECEO/coralscapes) | Semantic class/label reference, test photos; inspect terms, exact split and mask schema. Prior lead; dataset not downloaded. |
| D3 | [Coralscapes V2](https://josauder.github.io/coralscapesv2/) | Later richer taxonomy; research lead, not required now. |
| D4 | [Reef Support Marine Data](https://huggingface.co/datasets/reefsupport/marine-data), [tools](https://github.com/reefsupport/marine-data) | Later detection/bleaching annotations; check each source license and avoid duplicates/leakage. |
| D5 | [CoralNet](https://coralnet.ucsd.edu/) | Later taxonomy and benthic surveys; source-specific access, point labels not automatically boxes. |
| D6 | [ReefNet](https://reefnet-project.github.io/) | Future taxonomic classification research lead; don't assume species weights. |
| D7 | [Global bleaching environmental dataset](https://www.bco-dmo.org/dataset/773466), [paper](https://www.nature.com/articles/s41597-022-01121-y) | Future observed outcomes and environmental features; inspect dates, leakage and licensing. |
| D8 | [NOAA global bleaching database](https://catalog.data.gov/dataset/global-coral-bleaching-database-ncei-accession-0228498) | Alternative historical observations. Not a forecast model. |
| D9 | [Allen Coral Atlas](https://developers.google.com/earth-engine/datasets/catalog/ACA_reef_habitat_v2_0) | Future reef habitat layers; check redistribution restrictions. |

For the initial demo download a small permitted labelled subset of D1 (prefer held-out samples with class metadata, preserve IDs). Do not cherry-pick only successful predictions. For independent testing obtain a few verified coral/non-coral images with permission and attribution. Do not present Hawaiian sample patches as Indian field observations. No need to mirror the full dataset. Use HF dataset streaming if supported after inspecting schema; keep IDs, labels, split, license and origin in manifest. Model-card counts, paper claims and source metrics are not independent test evidence.

## NOAA service registry (verified listings)
- [Station list](https://www.coralreefwatch.noaa.gov/product/vs/data.php): station text links and marker spreadsheet; direct URLs used in experiment.
- [Gulf of Kutch](https://www.coralreefwatch.noaa.gov/product/vs/data/gulf_of_kutch.txt), [Lakshadweep](https://www.coralreefwatch.noaa.gov/product/vs/data/lakshadweep.txt), [Gulf of Mannar](https://www.coralreefwatch.noaa.gov/product/vs/data/gulf_of_mannar.txt): verified text links. Regional series, not a local sensor.
- [CRW SST](https://oceanwatch.pifsc.noaa.gov/erddap/griddap/CRW_sst_v3_1.html), [anomaly](https://oceanwatch.pifsc.noaa.gov/erddap/griddap/CRW_sst_anom_v1_0.html), [DHW](https://oceanwatch.pifsc.noaa.gov/erddap/griddap/CRW_dhw_v1_0.html), [7-day alert](https://oceanwatch.pifsc.noaa.gov/erddap/griddap/CRW_baa_max_7d_v1_0.html): verified forms; CSV queries not executed. Optional point-grid enhancement.
- [Alert methodology](https://coralreefwatch.noaa.gov/product/5km/index_5km_baa.php): includes expanded Alert Levels 3–5 since December 2023.
- [Four-month outlook](https://coralreefwatch.noaa.gov/satellite/bleachingoutlook_cfs/index_all.php): verified published NOAA experimental weekly forecast, 0.5° grid, heritage category definitions. Do not treat as 5-km colony forecast.
- [Copernicus Marine](https://marine.copernicus.eu/): deferred; check registration, product and credentials.

## License and supply-chain gate
Public access ≠ permission to distribute. AGPL-3.0 obligations may apply to modified/combined covered software and network interaction; paid delivery is not automatically prohibited or exempt. Check exact model and dependency licenses, distribution arrangement, required notices and source availability before handover. Apache-2.0 requires preserving applicable notices/license. MIT code is not proof that training images/weights are MIT. Record decision with team; no public release until resolved. Do not assume a NOAA logo/endorsement. Use text attribution.

Prefer pinned safetensors + trusted built-in model classes. No remote code execution, no arbitrary pickle. If using official YOLO `.pt` checkpoint inspect publisher and file hash first; use an isolated runtime and do not load untrusted files. ONNX alternative only after checking actual input preprocessing, output activation and label mapping. Pin exact dependencies after working POC; freeze environment and capture `pip check`.

## Registry record format (populate after local experiments)
```yaml
resource_id: M1
upstream_url: https://huggingface.co/NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1
revision: null # actual commit SHA
artifact_sha256: null
license: AGPL-3.0
license_review: pending
retrieved_at_utc: null
local_path: null
runtime: null
status: listing_verified
local_test_evidence: null
```
Track raw source hashes, model revision, dataset sample IDs and the exact parser/runtime versions. No guessed SHA or fabricated success.
