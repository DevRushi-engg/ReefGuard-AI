# 09 | Verification and acceptance plan

## Testing philosophy
Distinguish unit-test fixtures, live integration tests, manual UI checks and scientific evaluation. Unit tests can use explicit synthetic inputs to test parsing/validation only; never use them in the runtime demonstration. Record commands, exit codes and real artifacts. A model card benchmark does not prove local integration. P0 cannot be marked passed without evidence. Use `docs/STATUS.md` to track actual results.

| Test | Priority | Procedure | Pass criterion |
|---|---|---|---|
| T01 startup | P0 | Fresh install, migrate DB, start backend and UI | Documented commands work; readiness accurate |
| T02 valid upload | P0 | JPEG/PNG with EXIF orientation | Preview correctly oriented; size/hash recorded |
| T03 invalid upload | P0 | Text renamed .jpg, corrupt PNG, oversized and traversal filename | 4xx, no unsafe file creation |
| T04 ROI | P0 | Crop selected rectangle; invalid negative/zero/outside values | Preview matches server patch; reject invalid |
| T05 model loading | P0 | Load verified pinned safetensors | No remote custom code; config mapping validated |
| T06 real inference | P0 | Run two known hard-coral samples from permitted source | Actual class scores finite, sum ~1, model id/revision present; no guarantee both correct |
| T07 review | P0 | Low score test fixture, noncoral user refuses confirmation | Review UI / skip; never claim unsupported class |
| T08 repeat | P0 | Same input twice | Near-consistent scores within numeric tolerance; report runtime |
| T09 NOAA live | P0 | Fetch three allowlisted stations | Nonempty actual rows, coordinates, source URL and hash |
| T10 schema drift | P0 | Unknown header, duplicate/invalid date, fill values | Fail closed or explicit null; old cache retained |
| T11 NOAA offline | P0 | After successful fetch disable network and refresh | Actual cached snapshot, unchanged source date, stale indicator |
| T12 NOAA no cache | P0 | New test data directory offline | Unavailable, no invented values |
| T13 date logic | P0 | Select historical date and future date | Latest at/before historical date; reject future or label not available; never leak future |
| T14 provenance | P0 | Sample with unknown origin and independent region | Explicit unpaired context in UI/export |
| T15 persistence | P0 | Save actual survey; restart backend+DB | Same ID, values, source snapshot and image; no rerun |
| T16 partial | P0 | Vision works, NOAA unavailable | Saved partial or clearly offered retry; no fake complete |
| T17 map | P0 | Select three real station markers | Correct coordinates from metadata, popup matches selected station; tile attribution |
| T18 charts | P0 | Compare points to raw NOAA | Values/dates/units match; null gaps not zero |
| T19 responsive | P0 | desktop + 390px, keyboard and upload flow | no overflow/blocked controls; accessible labels |
| T20 errors | P0 | Force API error/model missing | actionable UI and correct HTTP status; no blank crash |
| T21 secrecy | P0 | git diff, tracked files and env review | no secrets/private docs/models/raw photos committed |
| T22 source review | P0 | license and provenance manifest | approved usage, pinned revisions, required notices |
| T23 segmentation | P1 | real scene, compare mask dimensions and overlay | actual model output, reviewed allowlist, correct pixel fraction |
| T24 PDF | P1 | export actual saved survey | readable report, matches immutable data and caveats |
| T25 outlook | P1 | fetch real official outlook product | issue/valid period + source/threshold; not called own forecast |
| T26 auth | P1 | login, unauthorized access, wrong owner | hashed passwords, tokens, server-side access checks |
| T27 XAI | P1 | run actual attribution on real input | method documented, output derived from model; not decorative |

## Performance goals (measure, don't promise)
Warm health inference ideally <30s; segmentation optional if <60s and fits RAM. Typical station fetch <20s or cache fallback. Cached API reads <2s local; upload validation bounded. UI has visible busy state. Measure cold/warm latency separately, machine CPU/RAM/GPU, model size and peak memory where possible. Report actual outcomes. If slow, select fallback or make asynchronous job with clear busy state.

## Scientific smoke report
Use actual labelled sample manifest with `sample_id, source_url, split, license, expected_label, image_path`. Avoid manually cherry-picking correct predictions; select balanced set using deterministic IDs where possible. Log `predicted_label, score, elapsed_ms, model_revision`. Calculate confusion matrix, per-class recall and overall fraction correct for this sample only. If fewer than 10 samples label “functional smoke test”; do not call result validated accuracy. Record failures and uncertainty. Hold out an independent source for later transfer evaluation. No disease/dead or species claims from binary model.

## Acceptance evidence template
```md
Test ID: T06
Status: pending | passed | failed | blocked
Date/time (UTC): <actual>
Machine/environment: <actual>
Command/steps: <actual>
Observed result: <actual>
Artifact/log: <relative path>
Limitation or follow-up: <actual>
```

## Release gate
All P0 tests pass with actual evidence, or explicitly declare incomplete prototype and list blockers; P1 pass only if included. No mock endpoints, runtime fake data, unsupported controls or fake metric claims. Document license decision, known model limitations, NOAA cache date and actual contributor roles. Verify on intended machine and have team explain results without external assistance. Release archive should exclude original private academic files, local secrets, caches/weights unless their redistribution explicitly permitted, and test fixtures from runtime data. This starter pack includes original documents for local reference only.
