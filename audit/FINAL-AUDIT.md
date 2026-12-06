# ReefGuard AI — Final Engineering Audit Report

**Audit Date:** 2026-12-06  
**Auditor Scope:** Independent verification of the Semester I prototype against `AGENTS.md` and `docs/09-TESTING-ACCEPTANCE.md`.  
**Overall Verdict:** **PASS (Ready for Semester I Department Review)** — **0 release-blocking bugs found.**

---

## 1. Executive Summary
Independent execution confirmed that the ReefGuard AI Semester I prototype runs end-to-end as a single-origin local application (`http://127.0.0.1:8000`), passes all **22 P0 acceptance checks (`T01`–`T22`)** and **3 selected P1 checks (`T23`–`T25`)**, and accurately documents deferred Semester II items (`T26` Auth, `T27` XAI).

## 2. Independent Verification Highlights
- **Automated Suites:** `pip check` (0 broken), root `unittest` (`8/8`), backend `pytest` (`31/31`), OpenAPI parity (`MATCH: True`, `12` paths), `tsc --noEmit` (0 errors), Vitest (`20/20`), and Vite production build all exited `0`. See `audit/TEST-RESULTS.md`.
- **AI Model Evaluation (`M1`):** Executed programmatically via `scripts/evaluate_model.py` (`MODEL_OFFLINE=true`, CPU) on all 20 labelled test patches (`audit/MODEL-EVALUATION.json`, `audit/MODEL-EVALUATION.md`): `18/20` (`0.9000` sample accuracy; `CORAL` P `0.8333` / R `1.0000` / F1 `0.9091`; `CORAL_BL` P `1.0000` / R `0.8000` / F1 `0.8889`; macro F1 `0.8990`; latency `min 136.92 ms`, `median 159.86 ms`, `P95 731.07 ms`, `max 860.70 ms`), with both misclassified samples caught by `< 0.70` `reviewRequired`. Real non-coral crops (`0.7649` water, `0.8055` rubble -> `CORAL` without review flag), synthetic solid-color, and heavy-blur probes confirmed why `hardCoralConfirmed=true` is mandatory.
- **Geographical & Temporal Pairing (`evidence-v2`):** Independent geo (`<= 150 km` Haversine) and temporal (`<= 7 days`) matching checks enforced in `backend/app/services/evidence.py` (experimental engineering assumptions), distinguishing `matched_observation`, `historical_context`, `unverified_temporal_match`, and `unpaired`, plus `legacy_rule_warning` for immutable `evidence-v1` records.
- **Reliability & Security:**
  - Live `uvicorn` bound strictly to `127.0.0.1:8000` (not publicly exposed).
  - Offline mode (`MODEL_OFFLINE=true`) served `/api/v1/health`, `/api/v1/regions`, `/api/v1/outlook`, and M1/M3 inference cleanly.
  - `./scripts/backup_restore.sh backup` + `sha256sum -c` + isolated restore into `reefguard_audit_restore` verified exact row parity (`11` surveys, `45,936` climate rows).
- **Visual & Browser Verification:** Headless `google-chrome` CDP visited all 6 routes, loaded the built-in `Wide Reef Transect Scene` sample (`provenance: "unknown"`), ran SegFormer segmentation, completed a real `evidence-v2` ViT classification (`d4a06557-966f-428d-a18a-ff7b1da64bc6`), exported `audit/sample-report.pdf` (`899,704` bytes), verified `MAP_MARKER_COUNT=3` and `OUTLOOK_IMG` (`naturalWidth=450`), and captured 11 full-page screenshots (`audit/screenshots/01-dashboard.png` through `11-mobile-history.png`) with `0` console errors, `0` JS exceptions, `0` API HTTP errors, and `0` mobile overflow at `390×844`.

## 3. Audit Artifacts
- `audit/FINAL-AUDIT.md` (this report)
- `audit/ACCEPTANCE-MATRIX.md`
- `audit/MODEL-EVALUATION.json` & `audit/MODEL-EVALUATION.md`
- `audit/TEST-RESULTS.md`
- `audit/KNOWN-LIMITATIONS.md`
- `audit/sample-report.pdf`
- `audit/screenshots/01-dashboard.png` .. `11-mobile-history.png`
