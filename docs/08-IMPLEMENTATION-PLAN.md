# 08 | 48-hour execution plan

## Team operating model
One developer coordinates; students participate in data selection, source/license review, testing, documentation and demo explanation. No pretending they trained a third-party model. Use Git branches or small commits, lock working dependencies, capture actual logs. Time budget ~26 focused hours inside two days, not guaranteed completion. If deadlines tighten, reduce P1 rather than compromising correctness.

| Window | Task | Exit gate |
|---|---|---|
| D1 0–1h | Workspace audit, license decision, setup venv, read docs | Environment recorded, permitted model plan |
| D1 1–4h | Run health and NOAA smoke, optional segmentation | Real outputs; decide model fallback; raw snapshot cached |
| D1 4–7h | FastAPI upload/crop/model and station adapter | HTTP real output, validation and error states |
| D1 7–10h | DB migrations and survey persistence | Save/reopen actual record, restart test |
| D1 10–13h | React shell, survey workspace, API types | End-to-end upload→result without mock data |
| D2 0–4h | Overview, climate, map, history | Real charts and station markers; UI states |
| D2 4–6h | P0 hardening, mobile, offline cache, tests | P0 checklist passes or blockers recorded |
| D2 6–9h | P1 only after P0; segmentation/PDF/NOAA outlook | Feature-specific acceptance; otherwise defer |
| D2 9–12h | Clean setup, documentation, demo rehearsal and handover | Actual evidence, reproducible run and backup |

## Gate 1 (four hours)
Required: model pinned and licensed for chosen usage, at least one successful real-image inference and preferably both classes, measured memory/latency, live NOAA valid rows from at least one station and cache stored. Test other stations before release. If ViT too slow, trial M2 within timebox. If both fail, stop claiming AI functionality; communicate blocker. Segmentation not required to proceed. Do not spend more than 60–90 min on an optional model. No speculative training or paid GPU. Record local environment and exact dependencies.

## Gate 2 (end of day one)
One real image can be uploaded and selected ROI analyzed, actual regional data joined as independent evidence, saved in DB, loaded via API. UI may be plain but works. If DB setup blocking, approve/document SQLite fallback early. Protect working baseline in commit. Do not begin elaborate charts before persistence.

## Gate 3 (day two midpoint)
Full P0: navigation, history, map, climate, provenance, errors, cache and responsiveness. Test demo with Internet disabled after a verified fetch, then restore. Confirm no test fixtures in runtime. If P0 fails, spend remaining time on fixes, not P1.

## Gate 4 (handover)
Lock versions, model hashes, local data snapshot manifest. Produce final README and `IMPLEMENTATION_STATUS.md` (actual done/deferred/failed), license notices and source attribution, minimal reproducible instructions, logs/screenshots of actual app, backup/restore instructions. Provide source and permitted artifacts only; original documents private. Do not claim completed custom models or use fabricated metrics. Team obtains guide signoff on revised stages.

## Suggested commit sequence
`chore: bootstrap and document environment`; `test: verify pretrained inference and NOAA access`; `feat: validate uploads and manual crop`; `feat: integrate climate adapter and cache`; `feat: persist survey evidence`; `feat: build connected survey UI`; `feat: add map and climate history`; `test: verify demo and failure states`; optional features in separate commits; `docs: record limitations and handover`. Commit only after inspect diff/secrets and meaningful checks. No invented Git history.

## 3–5 minute demo script (actual working functionality only)
1. Open overview, say experimental decision-support prototype and identify model/data source.
2. Select region; show actual observed date and climate chart, not live sensor. If cache, say so.
3. Upload permitted coral patch, disclose source and location if known. Select ROI; run local model; explain class scores and uncertainty.
4. Show independent environmental evidence. If sample location differs, explicitly say it is not co-located. Show rule recommendation, not forecast certainty.
5. Open saved history and map; optionally show PDF/outlook if implemented. Explain remaining semester work: YOLO detection, SAM2, species, four classes, independent forecast, validation. Mention third-party model usage and contributions honestly.

## Final team handoff checklist
Local setup tested on recipient machine; disk and RAM known; one-command or clear run steps; model weights cached or approved download instructions; actual data cached with dates; source docs private; license obligations satisfied; no credentials in archive; backup and recovery; acceptance evidence; all contributors understand ROI/ViT/NOAA/DHW and limitations; no guaranteed ecological predictions.
