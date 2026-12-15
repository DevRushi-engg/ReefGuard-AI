# AGENTS.md — ReefGuard AI engineering contract

## Mission
Deliver a reproducible local Semester-I marine decision-support prototype with genuine model inference and real environmental data within a 48-hour calendar window. Prefer a complete, small workflow over a large collection of incomplete pages. The product is experimental, not an ecological diagnosis service.

## Authority and precedence
1. Safety, privacy, third-party licenses and truthfulness constraints.
2. `docs/02-SEMESTER-1-SCOPE.md` and `docs/09-TESTING-ACCEPTANCE.md` (release scope).
3. `docs/04`, `05`, `06` (technical contracts); `docs/07` (UI).
4. `docs/08` (sequence/timeboxes), `docs/03` (resource leads), `docs/01` (vision).
5. Original academic documents are proposed requirements, not verified implementation or experimental evidence. Record conflicts, do not silently implement all aspirational features.

## Operating rules
- Inspect workspace, OS, Python, Node, Docker, disk, memory, GPU and existing Git status. Preserve existing user work; no destructive commands, unrelated upgrades or cloud spend without explicit approval.
- Read relevant documents before editing. Record decisions in `docs/STATUS.md`. Use small commits after successful checks. Never claim work is finished merely because code exists.
- P0 gates first: actual inference on valid labelled samples; actual NOAA text fetch; validated cache; persistence and integrated UI. Run tests and retain logs. P1 only after P0 is green.
- Do not invent dependency versions, repository filenames, config mappings, HTTP responses, datasets, model predictions or performance. Inspect upstream files and pin exact revisions after verification. Keep `trust_remote_code=False`; use safetensors where available. Only load trusted checkpoint formats after reviewing provenance.
- AGPL models: obtain a documented licensing decision before redistribution/network deployment. Preserve notices and license terms, make corresponding source available where required; do not assume paid academic use is exempt. If obligations cannot be met, stop distribution and choose a verified compatible alternative. No blanket legal conclusions.
- No secrets or student personal documents in Git. No model weights, datasets, raw uploads, caches or reports in Git by default. Use `.env.example`; redact logs and strip EXIF from stored image derivatives.
- Never use randomized live UI values, simulated model output, fabricated benchmark scores, fake heatmaps, synthetic confidence values, fabricated locations or placeholders presented as actual data. Test fixtures are allowed only under test and explicitly tagged. Empty state beats a fake success state.
- Model supports hard coral patches only. Do not classify arbitrary objects as healthy/bleached. Manual ROI must be explicitly confirmed by user; automatic coral segmentation is an experimental gate. Below-threshold results marked uncertain; softmax is not calibrated certainty. No 4-class or species claims.
- Keep survey origin separate from environmental region selection; unknown image provenance remains unknown. No geotag invention. NOAA observations are regional satellite indicators, not direct colony temperatures; outlook is external and separately attributed.
- No paid endpoints. CPU baseline; GPU optional. Prefer straightforward modular monolith over microservices, Kubernetes or external queues. Do not add mandatory cloud hosting or Jenkins to this project.
- No academic misrepresentation: preserve attribution, distinguish third-party metrics from local tests, record actual contributors. Do not generate false research results or backdate work.

## Workflow
For each task: inspect → plan a small change → implement → run tests → inspect behavior → record evidence/limitations → commit. If an upstream resource fails, report exact error and choose documented fallback. Timebox investigations; never bypass an acceptance gate by hardcoding data. Use the same data contract for automatic and manual ROI. If a P0 gate remains blocked, show unavailable/failed state and disclose incomplete delivery.

## Definition of done
A clean checkout can be configured using documented commands; permitted weights fetched and pinned; a live and cached NOAA example works; a valid image produces real results; survey survives restart; map/chart labels match data; no nonfunctional controls; tests and provenance included. All P0 checks in docs/09 pass on the target machine, not merely in a unit-test fixture.
