# 02 | Semester I release scope

## Release target
Calendar deadline: 48 hours; engineering target ~24–28 focused hours. Scope is a recommendation, not an official SPPU rubric or a mathematically verified 50% completion. P0 is mandatory for the proposed release; P1 is optional and may be dropped in writing. No false completion labels.

| ID | Priority | Requirement | Acceptance evidence |
|---|---|---|---|
| S01 | P0 | Responsive overview and navigation | Usable at 390px and desktop; only actual routes |
| S02 | P0 | JPEG/PNG upload and manual coral ROI | Real decode, preview, coordinate-correct crop; reject bad files |
| S03 | P0 | Binary health inference | Real model output for two known hard coral examples; raw classes and scores recorded |
| S04 | P0 | Uncertainty and model provenance | Display raw score, revision, scope, low-confidence review status |
| S05 | P0 | Regional NOAA observations | Parse three official station series; show SST statistic, anomaly, DHW, alert and dates |
| S06 | P0 | Cache genuine climate records | Live success followed by offline cache fallback; source date remains unchanged |
| S07 | P0 | Interactive map | Real station marker coordinates from source headers, clickable region and observations |
| S08 | P0 | Combined evidence view | Explicitly separate image origin and climate region; no invented probability |
| S09 | P0 | Survey history and persistence | Save, list, detail, reload after app and DB restart |
| S10 | P0 | Data provenance and reproducibility | Model/data source, revision, actual experiment logs and README |
| S11 | P1 | Semantic segmentation | Real overlay with label allowlist, visible coral fraction and manual fallback |
| S12 | P1 | PDF export | Download actual survey data and provenance, page readable |
| S13 | P1 | NOAA outlook | Actual sourced image/link or decoded data; issue/valid period, external forecast label |
| S14 | P1 | Login | Only if multi-user demo requested; password hash and server-side authorization |
| S15 | P1 | Image explainability | Actual model-compatible attribution, visually marked experimental, no fabricated Grad-CAM |

## Traceability to Stage-I presentation FRs
| Original FR | v0.1 status | Comment |
|---|---|---|
| FR1 authentication | P1 | Local single-user mode by default, not production multi-user |
| FR2 upload | P0 | S02 |
| FR3 preprocessing | P0 | RGB conversion/EXIF orientation/ROI and model processor; OpenCV optional |
| FR4 detection | deferred | Manual ROI or semantic mask does not equal YOLO object detection |
| FR5 segmentation | P1 | S11, SegFormer substitute explicitly documented |
| FR6 species classification | deferred | No unsupported species labels |
| FR7 health classification | P0 partial | Two classes only |
| FR8 environmental retrieval | P0 | S05/S06 |
| FR9 risk prediction | partial P1 | External NOAA outlook; current alert at P0 not future prediction |
| FR10 explainable AI | P1 partial | Transparent evidence rules are not SHAP; actual attribution optional |
| FR11 GIS | P0 partial | Regional stations, not continuous risk zones |
| FR12 alerts/reports | P0/P1 partial | Source alert display; PDF optional; no notification delivery |

## Explicitly out of scope
Real-time monitoring, live camera feeds, hardware, custom model training for P0, independent forecast probabilities, 2–6 week accuracy guarantee, full species taxonomy, disease/dead classes, coral colony instance counts, reef-wide cover derived from one photo, alert emails, production-grade multi-tenant security, paid cloud deployment. No hidden mock APIs.

## Fallback matrix
| Failure | Action | Claim boundary |
|---|---|---|
| ViT too slow/memory | Test NOAA YOLO11n-cls checkpoint and same binary interface | Classification not detection; license still AGPL |
| No compatible weights or license decision | Halt release of AI feature; report blocker | Do not substitute random labels or generic vision AI |
| SegFormer unavailable/slow | Manual hard-coral crop | No automatic segmentation claims |
| NOAA unavailable | Use verified cached raw response with observed/retrieval dates | Cached, not live; if no cache display unavailable |
| Map tiles unavailable | Show station list and coordinates, optionally local licensed basemap | Don't claim full offline basemap |
| No genuine outlook | Link to official product as external reference, mark forecast not integrated | No numerical forecast |
| DB setup fails early | With approval use SQLite for local demo and record deviation | Do not call it PostgreSQL |

## Stakeholder signoff before handover
Confirm mandatory features, target laptop OS/RAM, two-day deadline, accepted model substitutions, data sources, license/distribution policy, whether PDF/auth/forecast are mandatory, and academic assistance disclosure. No additional scope until P0 passes.
