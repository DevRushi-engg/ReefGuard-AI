# ReefGuard AI | Developer Starter Pack
**Version:** 0.1 planning baseline · 5 December 2026 · Semester I prototype

This package is an engineering specification and runnable experiment scaffold, not a completed web application. The five supplied academic documents are retained in `references/original-project-documents/` for local review. Do not publish that directory: it contains student names and contact information. The team should obtain guide approval for the narrowed scope, contribute to implementation and testing, and disclose outside assistance as required by the department.

## Start here (Antigravity / Codex / Claude Code)
1. Extract ZIP into an empty workspace (or merge carefully with an existing repo). Open the extracted folder as the workspace root. Initialize Git if needed; inspect `.gitignore` before adding files.
2. Ask the coding agent to read `AGENTS.md`, this README, `docs/01` through `09`, and the source documents only where necessary. Paste `prompts/01-START-HERE.md` first. Do not paste all prompts at once.
3. Run the proof-of-concept scripts on the actual demonstration machine using `experiments/README.md`. Do not proceed on the assumption that public model listings guarantee working inference.
4. Check model and data licensing, record pinned revisions and local evidence. Decide the fallback at the 4-hour gate. Then use the remaining prompts in order.
5. Use `docs/09-TESTING-ACCEPTANCE.md` and `docs/STATUS.md` as the release checklist. Demonstrate only functionality that actually works.

## Reading order
| File | Purpose |
|---|---|
| AGENTS.md | Binding workspace rules and engineering guardrails |
| docs/01-PROJECT-BLUEPRINT.md | Product definition, source traceability, user journey |
| docs/02-SEMESTER-1-SCOPE.md | P0/P1/deferred scope and stage boundary |
| docs/03-RESEARCH-RESOURCES.md | Model/data registry, verified links, licenses |
| docs/04-AI-MODEL-INTEGRATION.md | Inference, ROI, segmentation, evaluation |
| docs/05-ENVIRONMENTAL-DATA.md | NOAA station parser, caching, outlook |
| docs/06-SYSTEM-ARCHITECTURE.md | API contracts, schema, services, deployment |
| docs/07-UI-UX-DESIGN.md | Detailed UX, states and design system |
| docs/08-IMPLEMENTATION-PLAN.md | 48-hour timeboxes, decision gates and handover |
| docs/09-TESTING-ACCEPTANCE.md | Test cases and release criteria |
| docs/STATUS.md | Truthful implementation ledger (initially pending) |
| experiments/ | Python inference and data-access smoke tests |
| prompts/ | Sequential coding-agent tasks |

## Minimum deliverable
One complete survey flow: select region, supply an actual coral patch or manually crop a photo, run a pretrained health classifier locally, show source-labelled NOAA regional observations and an evidence-based assessment, save/reopen a record, and display a map with genuine station marker coordinates. Automatic segmentation and PDF export are promoted only after the core works. A clearly identified external forecast is optional; it is not an original LSTM prediction.

## Important changes from the initial discussion
- NOAA dataset split counts total **10,419** (not 11,419).
- NOAA ViT and NOAA YOLO11n-cls are both labelled AGPL-3.0; check obligations for paid delivery/distribution and network use. Do not assume permissive licensing. SegFormer B2 model card states Apache-2.0.
- Start with NOAA regional station text products instead of mandatory multi-endpoint grid queries; this reduces integration risk. Their SST statistic is not necessarily a point SST.
- No fake risk probabilities, no simulated masks, no invented species, no numerical reef-wide health score without validated aggregation. The prototype deliberately substitutes models; original documentation must reflect actual implementation.
- Network downloads, inference and UI integration are not performed by this package. Local experiment outputs are required before declaring any model functional.
