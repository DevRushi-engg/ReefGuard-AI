# ReefGuard AI v0.3 — Dataset & Environmental Feed Audit

**Audit Date:** 2026-12-06  
**Scope:** Complete data provenance, schema, license, missingness, duplicate/leakage audit, and disposition for every dataset and data stream evaluated across `v0.2.1` and `v0.3`.

---

## 1. Summary Inventory & Dispositions

| Dataset / Feed | Revision / SHA-256 | License | Size / Scope | Leakage & Quality Audit Verdict |
|---|---|---|---|---|
| **D1** `NMFS-OSI/NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset` | `8175d66ef0346795ace415b8b3950ee612ae1463` | Public Domain (`NOAA Open Data`) | `10,419` 224x224 PNGs (`7,292` train / `1,562` val / `1,565` test), Hawaiian 2014–2019 | **Retained Smoke/Compat Fixture** (20 deterministic test patches) |
| **D2** `EPFL-ECEO/coralscapes` | `ce6fa7f56460e1a8f683e4d73b2858145cf70020` | `Apache-2.0` | `2,075` scenes (`1,517` train / `166` val / `392` test) across **`35` dive sites (`27`/`3`/`5` disjoint)**, 39 semantic classes | **Selected** for M3 SegFormer allowlist (`coralscapes-hard-coral-v1`) & M4 `EfficientNetV2-S` 4-class morphology |
| **NOAA CRW Virtual Stations** (`lakshadweep`, `gulf_of_kutch`, `gulf_of_mannar`) | `dbed6d98...`, `331870db...`, `774b2019...` | U.S. Gov / NOAA Open Data | `15,312`–`15,313` daily rows (`1985-01-01`..`2026-12-03`/`04`), `100.0%` calendar coverage | **Selected** for live/cached climate monitor & M2 LSTM SST forecasting |
| **NOAA CRW 4-Month Outlook** (`CFSv2 v5`) | `9d62e8a557d19ebc...` (2026-12-01) | U.S. Gov / NOAA Open Data | `0.5°` global probabilistic GIF | **Retained** as external-only outlook |
| **BCO-DMO Dataset 773466 v2** | `78cc014b1e7887f26f4c44a40d4d9213212f3c6217541c6a1b69e723b61bfacb` (`16,772,400` B) | `CC-BY-4.0` | `41,361` raw rows -> **`17,368` labeled `(Site_ID, Date)` events** (`11,068` sites, `1980`–`2020`) | **Selected for Research Module Only** (excluded 24 archive summary cols + 15 proxy/ID cols; live Indian station integration blocked) |
| **`USTP-CoralVision/CoralVision-AI-Datasets`** | GitHub `CoralVision-AI-v1/v2` | Repo license `null` (Roboflow `CC BY 4.0`) | `0` images in repo; `v2` `6,858`/`648`/`228` labels | **REJECTED**: images absent, ~3x Roboflow pre-augmentation, cross-split leakage (`115` train∩valid, `64` train∩test, `20` valid∩test), duplicate class names |
| **`LibreYOLO/coral-lwptl`** | `e31fb6baf7481f11ce7abfea7826903f22ce285f` | `CC-BY-4.0` | `594` images (`640x640`, 14 growth forms; `6,483` boxes) | **Audited & Re-Split**: `118` adjacent `IMG_xxxx` frames leaked across default splits -> re-split into `11` sequence-disjoint clusters (`437`/`60`/`97` imgs), collapsed to 1-class `hard_coral` (`YOLO11n` gated at `mAP50=0.3914`) |
| **`NOAA-PIFSC-ESD-ESA-CORAL-ICRA-Dataset`** (via `NMFS-OSI/yolo11m-esa-coral-icra-detector`) | `cbef406b4057be578c5f0d18a9690d35c3e40df4` | `AGPL-3.0` | `470` American Samoa images, 1 species (`Isopora crateriformis`) | **Blocked for General Use**: single-species specialist only (`0` detections `>=0.25` on `site23`) |
| **`ReefNet/ReefNet-1.0` & `BobDerBaum/reefnet_species_images`** | `2a9c3f1f...` / `924117ab...` | `CC-BY-NC-SA-4.0` (NonCommercial) | `365,030` patches (`51,080` images, `54` sources) | **REJECTED for Live Use**: `Growthform` 100% null (`0/365,030`), `41/42` CoralNet source leakage across `image_val`/`image_test`, `CC-BY-NC-SA-4.0` conflicts with `AGPL-3.0` |
| **Copernicus Marine (`GLOBAL_ANALYSISFORECAST_PHY_001_024`)** | `cmems_mod_glo_phy-cur_anfc_0.083deg_P1D-m` | Copernicus Marine Service License | `1/12°` (`~9 km`), 50 depth levels (`uo`, `vo`, `thetao`, `so`) | **Blocked (`CREDENTIALS_REQUIRED`)**: STAC `200`, no credentials bundled |

---

## 2. Detailed Leakage & Schema Findings

### 2.1 NOAA CRW Virtual Stations (`artifacts/v03/lstm/noaa_historical_audit.json`)
- **Coverage:** `lakshadweep` (`15,312` rows, `1985-01-01`..`2026-12-03`), `gulf_of_kutch` (`15,313` rows, `1985-01-01`..`2026-12-04`), `gulf_of_mannar` (`15,312` rows, `1985-01-01`..`2026-12-03`). Zero calendar gaps, zero duplicate dates, zero sentinel values (`<= -99` / `>= 999`).
- **Pre-Valid Masking:** NOAA headers specify `First Valid DHW Date: 1985-03-25` (`83` pre-valid rows) and `First Valid BAA Date: 1985-03-31` (`89` pre-valid rows). LSTM features intentionally use only `sst_c`, `anomaly_c`, `sst_min_c`, `sst_max_c`, and cyclical day-of-year `sin`/`cos` across `15,223`–`15,224` valid `L=60, H={7,14,30}` windows per station.

### 2.2 BCO-DMO Dataset 773466 v2 (`artifacts/v03/xgboost/bcodmo_audit.json`)
- **ERDDAP vs v2 CSV:** `erddap.bco-dmo.org/erddap/tabledap/bcodmo_dataset_773466` serves Version 1 (`1998`–`2017`, `48` variables), whereas official BCO-DMO 773466 Version 2 CSV (`datadocs.bco-dmo.org`) spans `1980-06-15`..`2020-08-15` (`41,361` rows × `62` columns, `90` countries, `114` ecoregions, `51` Indian labeled events).
- **Row Multiplicity:** `60.88%` (`10,573 / 17,368`) of labeled `(Site_ID, Date)` survey events have multiple substrate/sample rows (up to `24` rows/event; `1,409` events have divergent bleaching entries across rows). Naive row-level splitting leaks >60% of events across train/test; deduplication to `(Site_ID, Date)` means + `Site_ID` `GroupKFold` eliminates this leakage.
- **Temporal Archive Leakage:** `24` CoRTAD full-archive summary columns (e.g., `Temperature_Maximum` 99.19% constant across years at multi-year sites, `Temperature_Mean` 85.62% constant, `SSTA_DHWMax` 81.45% constant, `TSA_DHWMax` 83.80% constant) embed future 1982–2020 climatology extremes into past surveys and were strictly excluded alongside `15` target-proxy/ID columns (`Percent_Bleaching`, `Bleaching_Level`, comments, `Percent_Cover`, `Substrate_Name`, IDs).
- **Live Predictor Gap & Informative Missingness:** Live Indian NOAA `.txt` files lack `Depth_m`, `Exposure`, `Turbidity`, `Cyclone_Frequency`, `Distance_to_Shore`, and `Windspeed` and define SST/SSTA/DHW using 5 km 90th-percentile HotSpot `°C` rather than CoRTAD 4 km weekly Kelvin/TSA/SSTA. Furthermore, `Depth_m` exhibits strong reporting-bias missingness (`69.2%` bleaching when `NaN` vs `24.8%` when recorded).

### 2.3 Coralscapes vs ReefNet / CoralVision / Coral-LWPTL
- `CoralVision-AI-Datasets` contains zero images in git and leaks Roboflow pre-augmented variants across splits (`115` train∩valid, `64` train∩test, `20` valid∩test).
- `LibreYOLO/coral-lwptl` interleaves `118` adjacent `IMG_xxxx` dive frames across Roboflow's default splits; re-clustering by sequence gaps eliminated frame leakage.
- `BobDerBaum/reefnet_species_images` shares `41/42` CoralNet sources between `train` and `image_val`/`image_test` and has 100% null `Growthform` under `CC-BY-NC-SA-4.0`.
- `EPFL-ECEO/coralscapes` (`Apache-2.0`) provides `35` strictly dive-site-disjoint Red Sea scenes (`27` train / `3` val / `5` test dive sites), supporting clean 4-class morphology evaluation (`1,362` test crops).
