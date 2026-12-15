# ReefGuard AI v0.3 — Known Limitations & Scientific Scope Boundaries

**Audit Date:** 2026-12-06  
**Scope:** Honest scientific, engineering, licensing, and operational boundaries of ReefGuard AI `v0.3`.

---

## 1. Visual Classification (`M1` ViT) & Preprocessing (`V03-PREP`)
1. **Unvalidated Regional Generalization:** `M1` (`NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1`) was trained on Hawaiian Archipelago imagery (2014–2019). The 20-patch `0.9000` sample accuracy (`audit/MODEL-EVALUATION.json`) is a functional check only and does **not** validate generalization on Indian reefs (`lakshadweep`, `gulf_of_kutch`, `gulf_of_mannar`).
2. **Closed-Set Hard-Coral Assumption:** `M1` outputs only `CORAL` or `CORAL_BL` and cannot reject non-coral objects (`0.7649` open water, `0.8055` substrate/rubble in `audit/MODEL-EVALUATION.json`). Mandatory user `hardCoralConfirmed=true` confirmation remains required; no 4-class disease/dead coral classification is supported.
3. **OpenCV Preprocessing Distribution Shift (`appliedToClassifier = false`):** Empirical evaluation (`artifacts/v03/preprocessing/compat_results.json`) proved that `gray_world` and `shades_of_gray` + CLAHE flip `4/20` D1 predictions (`0.90 -> 0.70` accuracy), and even `clahe_only` shifts probabilities by `mean |Δp| = 0.06651 > 0.05`. OpenCV enhancement is strictly a visual inspection/alignment aid; `M1` and `M3` always consume the original EXIF-stripped RGB image.

## 2. Segmentation (`M3` SegFormer & `V03-SAM2`), Detection (`V03-YOLO`) & Taxonomy (`V03-TAX`)
4. **Promptable Foreground vs Semantic Classes (`SAM2.1`):** `facebook/sam2.1-hiera-tiny` generates prompt-conditioned binary foreground masks (point/box) with zero taxonomic semantics; IoU against `M3` Coralscapes hard-coral masks on `site23` was `0.1715–0.1767` because SAM2 segments whatever object the user prompts. Manual `hardCoralConfirmed=true` remains mandatory.
5. **Coral Object Detection Gated (`enable_coral_detection = false`):** After removing `118`-frame sequence leakage in `LibreYOLO/coral-lwptl`, `YOLO11n` scored `mAP50 = 0.3914` and `Recall = 0.3879` (`< 0.45` gate), while `NMFS-OSI/yolo11m-esa-coral-icra-detector` is single-species (*Isopora crateriformis*, `0` detections `>=0.25` on `site23`). Automatic colony box detection is therefore disabled in live surveys (`503`), and generic COCO `yolo11n.pt` is strictly excluded.
6. **Morphology-Level Taxonomy Only (`V03-TAX`):** Because `ReefNet`/`BobDerBaum` suffer `41/42` source leakage, 100% null `Growthform`, and NonCommercial `CC-BY-NC-SA-4.0` licensing, `EfficientNetV2-S` was trained strictly on Red Sea `EPFL-ECEO/coralscapes` (`27`/`3`/`5` dive sites) at **4-class morphology level** (`branching`, `massive_meandering`, `other_coral`, `table_acropora`). `table_acropora` test support is small (`n=20`, recall `0.5500`, F1 `0.3860`), and cross-region transfer to Indian reefs is unvalidated. Outputs `< 0.55` are flagged `"Unresolved / low confidence"` and never override `M1` health labels.

## 3. Explainability (`V03-XAI`) & Environmental Models (`V03-LSTM`, `V03-XGB`, `V03-COP`)
7. **Coarse Patch Rollout (`V03-XAI`):** `M1` Gradient-Weighted Attention Rollout visualizes coarse `14x14` ViT token influence on `CORAL` vs `CORAL_BL` logits. It is **not** a pixel-accurate segmentation mask and does not prove biological causality.
8. **SST Trajectory vs Bleaching Prediction (`V03-LSTM`):** The custom PyTorch LSTM (`0.3737°C` mean MAE across `7/14/30`d horizons) forecasts **regional 5 km satellite SST trajectories only**—not coral bleaching events. At `lakshadweep` 7-day horizon (`0.2590°C`), last-value persistence (`0.2534°C`) still narrowly outperforms LSTM MAE. Requires `>= 60` consecutive valid calendar days in `climate_rows`.
9. **XGBoost + SHAP Research-Only Boundary (`V03-XGB`):** Although `model.ubj` achieves `0.8968` site-holdout ROC-AUC (`0.8294` site-disjoint `>=2016`) with exact `TreeExplainer` SHAP (`8.66e-06` max additivity error), it **cannot** run on live Indian NOAA Virtual Stations because `.txt` streams lack benthic site features (`Depth_m`, `Exposure`, `Turbidity`, `Cyclone_Frequency`, `Distance_to_Shore`, `Windspeed`) and differ from CoRTAD 4 km weekly definitions—plus `Depth_m` carries strong survey-network reporting bias (`69.2%` bleaching when `NaN` vs `24.8%` when recorded).
10. **Copernicus Marine Blocked (`enable_copernicus = false`):** Official `GLOBAL_ANALYSISFORECAST_PHY_001_024` requires registered Copernicus Marine credentials (`CREDENTIALS_REQUIRED`); no credentials or synthetic ocean current data are included.

## 4. Architecture, Provenance & Licensing
11. **No Unified Reef Health Score (`evidence-v2`):** 5 km satellite indicators are never fused into a single numerical reef health score with cm-scale colony patches (`150 km` / `7-day` rules remain configurable engineering heuristics).
12. **AGPL-3.0 & Single-User Local Scope:** `M1` (`AGPL-3.0`) governs project copyleft obligations (`LICENSE`, `NOTICE`, `/about` Corresponding Source offer). Multi-user auth (`FR1` / `T26`) remains out of scope; the server binds strictly to `127.0.0.1` for single-user local operation.
