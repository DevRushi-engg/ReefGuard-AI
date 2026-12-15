# ReefGuard AI — Latest Report Screenshots Index

- **Capture Date (UTC):** `2026-12-08T10:17:14Z` (with `Fig_5.8` & `Extra_03` refreshed `2026-12-08T10:20:08Z`)
- **Git Branch & Commit SHA:** `github-main` @ `576668f`
- **Viewport & Scale:** `1920 × 1080` @ `2x` DPR (`3840 × 2160` lossless PNG; `Extra_07` PDF page 1 rendered at `200 DPI` -> `1654 × 2339`), 100% zoom, light theme
- **End-to-End Survey ID:** `fb0f7907-01df-48ec-9234-af5487defe55` (`coralscapes_demo_site23.png`, `2048 × 1024 px`)

---

## 1. Mandatory Report Figures (`mandatory/`)

| Figure | Filename | Route | Resolution | Recommended Academic Caption | Visible Features | Genuine Capture Notes / Limitations |
|---|---|---|---|---|---|---|
| **Fig. 5.1** | `Fig_5.1_Image_Upload_and_Preprocessing.png` | `/analysis/new` | `3840 × 2160` | *Fig. 5.1: Coral image upload, EXIF-stripped provenance entry, independent NOAA region selection, and OpenCV underwater visual preprocessing preview.* | Uploaded `2048×1024` coral reef scene, EXIF-stripped preview, provenance & monitoring region (`Gulf of Kutch, India`), OpenCV preprocessing (`appliedToClassifier=false`). | Full-page version saved in `full-page/Full_Fig_5.1_Upload_and_Preprocessing.png` (`3840 × 2722`). |
| **Fig. 5.2** | `Fig_5.2_Detection_and_ROI_Confirmation.png` | `/analysis/new` | `3840 × 2160` | *Fig. 5.2: YOLO11s hard-coral region detection (`16` candidate boxes) integrated with SAM2.1 promptable segmentation and mandatory hard-coral domain confirmation.* | `yolo11s-coral-reefguard-v03` (`590 ms`, `16` boxes, `det-1` 71.9%), `Prompt SAM2.1 from Selected Box`, SAM2.1 mask, ROI editor, and `Hard coral patch confirmed` gate. | Full Step 2 stack saved in `full-page/Full_Fig_5.2_Detection_and_ROI_Confirmation.png` (`3840 × 4990`). |
| **Fig. 5.3** | `Fig_5.3_Health_Morphology_and_XAI.png` | `/analysis/new` | `3840 × 2160` | *Fig. 5.3: Completed coral survey showing ViT binary hard-coral classification (`90.0%` Healthy), EfficientNetV2-S morphology, and Gradient-Weighted Attention Rollout XAI.* | Survey `fb0f7907...` (`Healthy hard coral`, `90.0%`, `368.1 ms`), analyzed ROI crop, NOAA `Gulf of Kutch` context, `evidence-v2` notes. | XAI heatmap & EfficientNetV2 morphology cards sit below the fold; captured in `full-page/Full_Fig_5.3_Completed_Survey_Results.png` (`3840 × 5006`). |
| **Fig. 5.4** | `Fig_5.4_Climate_Monitoring_and_LSTM_Forecast.png` | `/climate` | `3840 × 2160` | *Fig. 5.4: NOAA CRW 5 km virtual station climate monitoring (`Gulf of Kutch, India`) with SST, SSTA, HotSpot, DHW, and PyTorch LSTM 7/14/30-day SST forecasts.* | Region/window controls, SST (`26.42 °C`), SSTA (`+0.790 °C`), HotSpot, DHW, 90-day Recharts SST trend. | LSTM 7/14/30-day forecast & Copernicus charts appear further down in `full-page/Full_Fig_5.4_Climate_and_Copernicus.png` (`3840 × 7080`). |
| **Fig. 5.5** | `Fig_5.5_Operational_XGBoost_and_SHAP.png` | `/research` | `3840 × 2160` | *Fig. 5.5: Operational NOAA CRW v3.1 gridded bleaching risk assessment (`reefguard-xgb-noaa-crw-v31`) with TreeExplainer SHAP log-odds attributions and ERDDAP provenance.* | Lakshadweep `(10.325, 72.875)` on `2026-12-03`, `24.0% LOW RISK`, `Additivity Err 2.01e-6`, `SST 30.33 °C`, `SSTA +1.81 °C`, `HotSpot 0.33 °C`, SHAP bars, ERDDAP provenance. | `2026-12-03` used due to 1–3 day NOAA CRW satellite latency; benchmark tables below in `full-page/Full_Fig_5.5_Research_Operational_XGBoost.png` (`3840 × 6856`). |
| **Fig. 5.6** | `Fig_5.6_Overview_Dashboard.png` | `/` | `3840 × 2160` | *Fig. 5.6: ReefGuard AI Operations Overview dashboard displaying persistent survey counts, regional NOAA indicators, station map, and 90-day SST trend.* | `19` saved surveys, `26.42 °C` SST, `0.00 °C-w` DHW, `Code 0: No Stress`, 3-station map + table, 90-day SST chart. | Recent surveys & classification summary below the fold in `full-page/Full_Fig_5.6_Overview_Dashboard.png` (`3840 × 4114`). |
| **Fig. 5.7** | `Fig_5.7_Saved_Survey_History.png` | `/history` | `3840 × 2160` | *Fig. 5.7: Paginated immutable survey history displaying saved coral patches, image origin, monitoring regions, ViT health outputs, and filter controls.* | `19` persisted surveys, search/region/status filters, thumbnail crops, `Healthy`/`Bleached` badges, detail links. | Full table in `full-page/Full_Fig_5.7_Saved_Survey_History.png` (`3840 × 2276`). |
| **Fig. 5.8** | `Fig_5.8_GIS_Monitoring_Station_Map.png` | `/map` | `3840 × 2160` | *Fig. 5.8: Interactive Leaflet GIS monitoring station map covering Gulf of Kutch, Gulf of Mannar, and Lakshadweep NOAA CRW 5 km virtual stations.* | All 3 station markers visible (`Fit All Stations`), OpenStreetMap tiles loaded, station summary table, and Selected Station Detail card. | Full-page copy in `full-page/Full_Fig_5.8_GIS_Map.png` (`3840 × 2160`). |
| **Fig. 5.9** | `Fig_5.9_Survey_Evidence_and_Review.png` | `/history/fb0f7907-01df-48ec-9234-af5487defe55` | `3840 × 2160` | *Fig. 5.9: Immutable survey evidence view (`evidence-v2`) showing geo/temporal pairing checks, NOAA context, model provenance, and PDF export.* | Immutable survey header, `Geo match: unverified`, `Temporal context: unpaired`, `Export PDF report`, ViT scores, `evidence-v2` rules. | Lower sections (SegFormer/SAM2/XAI/Morphology) in `full-page/Full_Fig_5.9_Survey_Evidence_and_Review.png` (`3840 × 4850`). |

---

## 2. Additional Report Figures (`additional/`)

| Filename | Route | Resolution | Description |
|---|---|---|---|
| `Extra_01_Login_Page.png` | `/login` | `3840 × 2160` | Argon2id / JWT authentication screen (clean empty form, no exposed credentials). |
| `Extra_02_Registration_Page.png` | `/register` | `3840 × 2160` | Open `researcher` self-registration screen with role-isolation notice. |
| `Extra_03_Administrator_User_Management.png` | `/admin/users` | `3840 × 2160` | Administrator user & role management directory (private email masked for report privacy). |
| `Extra_04_YOLO11s_Coral_Detection.png` | `/analysis/new` | `3840 × 2160` | Focused view of `YOLO11s` (`yolo11s-coral-reefguard-v03`) bounding boxes & confidence slider. |
| `Extra_05_YOLO11s_SAM2_Integration.png` | `/analysis/new` | `3840 × 2160` | Focused view of `YOLO11 box: det-1` prompting `SAM2.1 Hiera Tiny` (`IoU 0.891`). |
| `Extra_06_Copernicus_Marine_Charts.png` | `/climate` | `3840 × 2160` | Copernicus Marine Toolbox (`GLOBAL_ANALYSISFORECAST_PHY_001_024`) `thetao`, `so`, `uo`/`vo` charts + LSTM forecast cards. |
| `Extra_07_Generated_PDF_Report.png` | `/api/v1/surveys/{id}/report.pdf` | `1654 × 2339` | Page 1 of the generated ReportLab PDF report (`fb0f7907...`) rendered at 200 DPI. |
| `Extra_08_Methodology_and_Model_Information.png` | `/about` | `3840 × 2160` | Methodology, system capabilities (`ready`), pinned model revisions, and AGPL-3.0 disclosures (`full-page/Full_About_Methodology.png`). |
| `Extra_09_Operational_Bleaching_Assessment.png` | `/research` | `3840 × 2160` | Operational NOAA CRW v3.1 XGBoost + TreeExplainer SHAP assessment view. |
