# ReefGuard AI — 5-Minute Live Demo Guide

1. **System Readiness & Licensing (`/about`, 30s):**
   - Open `http://127.0.0.1:8000/about`.
   - Point out the **GNU AGPL-3.0** Corresponding Source notice (required by M1 NOAA ViT weights), pinned 40-character model SHAs, and strict binary hard-coral scope.
2. **Operations Dashboard (`/` & `/map`, 1 min):**
   - Open `/` to show the 3-station comparison strip (`Lakshadweep`, `Gulf of Kutch`, `Gulf of Mannar`) and scoped survey counts.
   - Click **Full map →** (`/map`), click **Fit All Stations** and **Reset View**, and click each station marker to show real NOAA CRW 5 km virtual station coordinates.
3. **Climate Monitor (`/climate`, 1 min):**
   - Switch between 30d/90d/365d views for SST, SST Anomaly, and DHW (note `null` gaps are preserved, never zero-filled).
   - Expand **"How to read these NOAA metrics"** and point out the **Official External NOAA 4-Month Outlook (CFSv2 v5)** map (explicitly external, not a local LSTM).
4. **End-to-End `evidence-v2` Survey (`/analysis/new`, 2 min):**
   - Click **New Survey** -> click **Wide Reef Transect Scene** in the built-in licensed sample gallery (runs through real `POST /api/v1/uploads`).
   - Keep `imageOrigin` as `Unknown / unverified` (demonstrating honest provenance separation).
   - In Step 2, click **Run experimental segmentation (SegFormer)**, inspect the overlay and `visibleHardCoralFraction`, select an ROI candidate (or draw a manual box), and check **I confirm this ROI is a hard-coral patch**.
   - Click **Review & run analysis** -> **Run classification & save survey**.
   - Show the predicted label, softmax scores (with `< 0.70` review threshold note), Original vs. SegFormer opacity slider, `geographicalMatch` / `temporalContext` badges, and click **Export PDF report**.
5. **Persistence Across Restarts (`/history`, 30s):**
   - Open `/history`, search or filter, click the saved survey ID, and note that reloading or restarting the DB preserves the exact immutable record.
