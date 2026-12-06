# ReefGuard AI — Semester I vs. Semester II Scope

| Capability | Semester I Status | Notes / Substitutions |
|---|---|---|
| **Image upload & EXIF stripping** | **Implemented (P0)** | JPEG/PNG `<= 10 MiB`, `<= 16 MP`, EXIF orientation normalized, GPS/EXIF stripped. |
| **Manual ROI & hard-coral gate** | **Implemented (P0)** | Normalized `[0,1]` cropper (`>= 64×64` px) + mandatory `hardCoralConfirmed=true`. |
| **Hard-coral health classifier** | **Implemented (P0)** | Pinned `M1` NOAA ViT (`CORAL` vs `CORAL_BL`, `model.safetensors`, CPU). |
| **NOAA CRW regional climate & cache** | **Implemented (P0)** | Live + offline cached `.txt` ingestion for `lakshadweep`, `gulf_of_kutch`, `gulf_of_mannar`. |
| **Interactive GIS station map** | **Implemented (P0)** | Leaflet map of 3 virtual stations + `Fit All Stations` / `Reset View` + table fallback. |
| **Geo & temporal evidence rules** | **Implemented (P0, `evidence-v2`)** | Independent `<= 150 km` & `<= 7 day` checks; legacy `evidence-v1` warning on old rows. |
| **PostgreSQL persistence & history** | **Implemented (P0)** | PG16 + Alembic, idempotent saves, immutable frozen climate snapshots. |
| **Semantic segmentation** | **Implemented (P1, `S11`)** | Substituted **SegFormer (`M3`)** with 13-class Coralscapes allowlist instead of SAM2. |
| **PDF survey report export** | **Implemented (P1, `S12`)** | ReportLab PDF generated strictly from saved immutable records. |
| **NOAA 4-month bleaching outlook** | **Implemented (P1, `S13`)** | Official external NOAA CFSv2 v5 90% outlook image + metadata (not local LSTM). |
| **User authentication & RBAC** | **Deferred to Semester II (`S14`)** | Semester I binds strictly to `127.0.0.1:8000` for single-user local execution. |
| **Explainable AI (XAI) heatmaps** | **Deferred to Semester II (`S15`)** | No fake Grad-CAM/heatmaps included. |
| **YOLO11 coral detection / SAM2 / Species ID / 4-class disease / Custom LSTM** | **Deferred to Semester II** | Out of scope for Semester I prototype. |
