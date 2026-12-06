# ReefGuard AI — Known Limitations & Scope Boundaries

1. **Unvalidated Regional Generalization:** `M1` (`NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1`) was trained on Hawaiian Archipelago imagery (2014–2019). The 20-patch `0.90` sample accuracy (`audit/MODEL-EVALUATION.md`) is a functional sanity check only and does **not** validate accuracy on Indian reef regions (`lakshadweep`, `gulf_of_kutch`, `gulf_of_mannar`).
2. **Closed-Set Binary Classifier:** `M1` only outputs `CORAL` or `CORAL_BL`. Non-coral images (water, sand, algae) still receive binary scores (`0.51–0.54` in probes), so the `hardCoralConfirmed=true` manual/segmentation gate is mandatory. No 4-class disease/dead coral or species taxonomy is supported.
3. **Satellite vs. In-Situ Data:** NOAA CRW Virtual Stations are 5 km regional satellite indicators, not direct colony temperature loggers. Unknown `imageOrigin` surveys remain `unpaired`.
4. **CPU Resource Profile for P1 Segmentation (`M3`):** SegFormer runs at ~`3.3–4.3 s` and ~`1.97 GiB` peak RSS with `SEGMENTATION_MAX_DIM=1024`; concurrent requests are serialized via `asyncio.Semaphore(1)`.
5. **Deferred Semester II Features:** Multi-user authentication (`T26`) and XAI attribution (`T27`) are not implemented; Semester I is strictly single-user local (`127.0.0.1:8000`).
6. **Git Working Tree Note:** The Semester I implementation files are currently uncommitted/untracked in the local working tree awaiting final stakeholder review and commit.
