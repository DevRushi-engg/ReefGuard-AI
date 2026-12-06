# ReefGuard AI — Independent Acceptance Matrix (`T01`–`T27`)

Verified independently on 2026-12-06 against `AGENTS.md` and `docs/09-TESTING-ACCEPTANCE.md`.

| Test ID | Priority | Audit Status | Independent Evidence |
|---|---|---|---|
| **T01** startup | P0 | **PASS** | Live `127.0.0.1:8000/api/v1/health` `200 OK`; `test_t01_t20_startup_degraded_missing_or_corrupt_model_cache` passed |
| **T02** valid upload | P0 | **PASS** | `test_t02_valid_upload_exif_orientation_and_gps_stripping` + live upload `coralscapes_demo_site23.png` |
| **T03** invalid upload | P0 | **PASS** | `test_t03_invalid_upload_rejection_and_artifact_safety` (`400`/`413`/`415`/`422`) |
| **T04** ROI | P0 | **PASS** | `test_t04_normalized_roi_bounds_and_pixel_parity` + `frontend/src/lib/roi.test.ts` (6/6) |
| **T05** model loading | P0 | **PASS** | Live `/api/v1/health` shows pinned M1 SHA `678da240bd46d5a00d5d0f26cd5e4e129685ca71`, `trust_remote_code=False` |
| **T06** real inference | P0 | **PASS** | 20-sample M1 eval (`audit/MODEL-EVALUATION.json`) + live `evidence-v2` survey `d4a06557-966f-428d-a18a-ff7b1da64bc6` |
| **T07** review | P0 | **PASS** | `4/20` samples `< 0.70` flagged `reviewRequired=true`; `NewSurveyPage.test.tsx` + `test_t05_t06_t07_t08...` |
| **T08** repeat | P0 | **PASS** | `test_t05_t06_t07_t08_real_m1_inference_guardrails_and_idempotency` passed |
| **T09** NOAA live | P0 | **PASS** | `noaaCache.regionsCached=3` (`45,936` rows in `climate_rows`) verified in live PG |
| **T10** schema drift | P0 | **PASS** | `tests/test_noaa_station.py` (7/7) + `backend/tests/test_climate_service.py` (4/4) |
| **T11** NOAA offline | P0 | **PASS** | Live `/api/v1/regions` & `/climate` served offline with `cached` status |
| **T12** NOAA no cache | P0 | **PASS** | `test_regions_seeded_with_unavailable_status` + `test_t10_t11_t12_t13...` |
| **T13** date logic | P0 | **PASS** | `test_t10_t11_t12_t13...` (`422 FUTURE_DATE_NOT_ALLOWED`, `as_of` boundary) |
| **T14** provenance | P0 | **PASS** | `test_t14_t15_t16...` (`unknown` origin remains `unpaired`) |
| **T15** persistence | P0 | **PASS** | Isolated DB restore matched `11` surveys and `45,936` climate rows; `08-evidence-v2-survey-details.png` |
| **T16** partial | P0 | **PASS** | `test_t14_t15_t16_provenance_snapshot_immutability_and_partial_survey` |
| **T17** map | P0 | **PASS** | `audit/screenshots/05-gis-map.png` (Leaflet map + `MAP_MARKER_COUNT=3` Indian stations, 0 errors) |
| **T18** charts | P0 | **PASS** | `audit/screenshots/06-climate-and-outlook.png` + `ClimateCharts.test.tsx` |
| **T19** responsive | P0 | **PASS** | `audit/screenshots/10-mobile-dashboard.png` & `11-mobile-history.png` (`390×844`, `MOBILE_OVERFLOW=false`) |
| **T20** errors | P0 | **PASS** | `api.test.ts` + `test_adversarial_regressions.py` + `test_milestone_repairs.py` |
| **T21** secrecy | P0 | **PASS** | `git status --short` shows no `.env`, weights, raw uploads, `.agents/`, or `references/` |
| **T22** source review | P0 | **PASS** | `LICENSE` (AGPL-3.0), `NOTICE`, `docs/PROVENANCE.md`, `09-methodology-and-provenance.png` |
| **T23** segmentation | P1 | **PASS** | `audit/screenshots/03-roi-and-segmentation.png` + `test_s11_segmentation_and_s12_pdf_export_end_to_end` |
| **T24** PDF | P1 | **PASS** | `audit/sample-report.pdf` (`899,704` bytes, HTTP `200`, generated from `evidence-v2` survey `d4a06557-966f-428d-a18a-ff7b1da64bc6`) |
| **T25** outlook | P1 | **PASS** | `audit/screenshots/06-climate-and-outlook.png` (`OUTLOOK_IMG` `naturalWidth=450`) + `test_s13_outlook_offline_cache_refresh_and_fail_closed` |
| **T26** auth | P1 | **DEFERRED** | Intentionally deferred to Semester II; API bound strictly to `127.0.0.1:8000` |
| **T27** XAI | P1 | **DEFERRED** | Intentionally deferred to Semester II; no fake heatmaps |
