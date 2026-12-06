# ReefGuard AI — Department Review / Viva Q&A

1. **Q: Why does the model only classify `Healthy hard coral` vs `Bleached hard coral`, and not species or disease?**  
   **A:** Our vetted pretrained classifier (`M1`: `NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1`) is a binary hard-coral patch classifier (`CORAL` vs `CORAL_BL`). Claiming species ID or 4-class disease/dead coral without a validated model would fabricate outputs. Those are deferred to Semester II.

2. **Q: What happens if someone uploads a picture of ocean water, sand, or a fish?**  
   **A:** Because `M1` is a closed-set binary classifier, it always outputs `CORAL` or `CORAL_BL` (in our real non-coral probes, water scored `0.7649` `CORAL` and rubble scored `0.8055` `CORAL` without triggering the `< 0.70` review flag). That is why the UI and API strictly enforce `hardCoralConfirmed=true` (`422` if false) and require the user to crop a confirmed hard-coral ROI.

3. **Q: Why is the project licensed under GNU AGPL-3.0?**  
   **A:** The `M1` weights from NOAA PIFSC ESD are published under `agpl-3.0`. Under AGPL-3.0 Section 13, if users interact with the model over a network, the combined application's Corresponding Source must be made available under AGPL-3.0 (`LICENSE`, `NOTICE`, and `/about`).

4. **Q: Are the 20-patch evaluation metrics (`0.9000` accuracy, `CORAL` F1 `0.9091`, `CORAL_BL` F1 `0.8889`) valid for Indian reefs?**  
   **A:** No. Those numbers are from a 20-patch deterministic functional evaluation on Hawaiian Archipelago test patches (`D1`). Transfer accuracy on Lakshadweep, Gulf of Kutch, or Gulf of Mannar reefs has not been scientifically validated.

5. **Q: How does `evidence-v2` prevent false pairing between a photo and NOAA climate data?**  
   **A:** `evidence-v2` runs independent geographical (`<= 150 km` Haversine) and temporal (`<= 7 days`) checks—both experimental, configurable engineering assumptions. If `imageOrigin` is `unknown`, dates mismatch, or coordinates are > 150 km away, `pairingStatus` is forced to `unpaired` and no fused reef health score is computed.

6. **Q: Why is `SERVE_FRONTEND=true` used in production startup, and why bind to `127.0.0.1`?**  
   **A:** FastAPI serves the built `frontend/dist/` SPA on the same origin (`127.0.0.1:8000`), eliminating CORS issues. Because multi-user authentication (`S14`) is deferred to Semester II, binding strictly to `127.0.0.1` prevents unauthenticated network exposure.
