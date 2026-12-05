# 01 | Project blueprint
**Status:** Proposed implementation, not delivered software.

## Context and purpose
ReefGuard AI: Intelligent Coral Reef Health Assessment and Bleaching Risk Forecasting System. Original project: SPPU BE Computer Engineering, academic year 2026–27. Aim: reduce the time needed to inspect underwater images and combine visual evidence with environmental thermal-stress observations for researchers. Bleaching is the loss of coral pigmentation associated with stress; bleached coral can still be alive. A healthy-looking patch does not guarantee a healthy reef.

Primary user: student/researcher performing a survey. Secondary future user: conservation analyst comparing regions. Administrator is a future or optional role, not essential for a single-user local demo. No hardware, RFID, live ROV or sensors in the supplied formal scope; user-provided still images suffice.

## Source register and interpretation
| Source (in references/) | Location | Requirements supported |
|---|---|---|
| REEFGUARD AI SEM-1 REPORT.pdf | Abstract p.5 of PDF; sections 1.4.1–1.5 (printed pp.4–5); Ch.3,4 | Two pipelines; React/FastAPI/Postgres; upload, health, risk, species, history, PDF, staged objectives |
| ReefGuard AI - SPPU Project Stage-I Review Presentation.pdf | slides 7–11 | Goals, SRS, FR1–FR12; GIS, alerts, reproducibility, hardware/software |
| ReefGuard AI- Intelligent Coral Reef Monitoring System.docx | sections 3–6, expected UI on rendered p.5 | YOLO11, SAM2, EfficientNetV2, ViT, climate, XAI, Leaflet/dashboard and aspirational reference |
| Reaseach paper-REEFGUARD AI.pdf | abstract, objectives, architecture | Binary ResNet-50 baseline claim of 87%, further modules proposed, uncertainty/expert review |
| ReefGuard_AI_Technical_Report.md | sections 3,4,9.3 | Dataset and sequential pipeline risks, sixteen-month roadmap; recommendations not requirements |

## Contradictions and decisions
- Report Stage 1 lists design/literature/requirements and selected architecture, Stage 2 lists integrated app (past tense). User requests an actual prototype now; Stage-I approval of revised scope is needed.
- Research paper's 87% is not supported by supplied weights, dataset or training logs. Do not repeat it as a verified result. Published NOAA benchmark is separate.
- ViT versus ResNet-50: choose published ViT for binary patch classification; lightweight NOAA YOLO11n-cls fallback, not detection. SegFormer replaces YOLO+SAM2 for optional semantic localization, not instance segmentation. Species ID deferred.
- LSTM/XGBoost claims: defer independent training and validation; NOAA published outlook may be displayed separately. No learned multimodal model in v0.1.
- Report mentions role-based auth and PDF; prioritize single-user offline demo and optional reports after core. No paid infrastructure requirement found.
- Technical report's dataset availability and performance claims are not automatically validated. See resource registry and POC gates.

## Main user journey
1. Open overview: recent surveys and regional NOAA status, with dates and source.
2. Start survey, select a supported environmental region, optionally record actual image location/date or choose unknown. Label sample images as samples, not real Indian reef observations unless verified.
3. Upload JPEG/PNG. Show preview, validate decode/size, choose manual coral crop or successful automatic segmentation candidate, confirm hard coral patch.
4. Run local classifier; display supported class scores, uncertainty and method. Optional segmentation overlay and visible area statistic from real mask only.
5. Fetch/cached NOAA station history and latest or survey-date observation (no future information for historical context); show region/date association and limitations.
6. Present two evidence panels side-by-side; suggest expert review or follow-up using transparent rule triggers. Save record even if only one evidence source available; mark partial.
7. Reopen history, locate genuine station on map, optionally export PDF with provenance and limitations.

## What counts as innovation
Integration, reproducible engineering, visual + regional environmental context, usable map/history, transparent model provenance and uncertainty. Reusing published models is intentional and attributed. This is not a claim of a novel trained architecture or scientifically validated forecast.

## Data boundaries
Photo patch health = visual classification; station heat stress = regional environmental observation; NOAA outlook = external forecast with independent issue/valid dates. No causal claim, confidence multiplication, reef health score, inferred species or geolocation. If image metadata unknown, explicitly label climate context as an independently selected region.

## Future work
Custom coral detection, SAM2 and species classifier, validated multiclass health and severity, temporal LSTM/XGBoost with observed bleaching labels, SHAP, spatial aggregation and conservation workflow. Each needs data access, leakage-controlled validation, and scope approval.
