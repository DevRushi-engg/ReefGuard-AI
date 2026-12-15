# ReefGuard AI v0.3 — Model Training & Evaluation Plan

**Scope:** Experimental design, leakage prevention, baseline comparisons, serialization rules, and pre-registered pass/fail integration gates for the four trainable/evaluatable pipelines in `v0.3` (`M2`, `M3`, `M4`). All training runs target the local CPU (`i5-12500H`, `<= 7.1 GiB` available RAM) unless explicitly updated in `docs/v03/STATUS.md`.

---

## 1. Phase 1 Auxiliary Check — Preprocessing Classifier Compatibility (`M1`)

- **Script:** `experiments/v03/preprocess_compat.py`
- **Dataset:** Deterministic 20-patch `D1` test set (`artifacts/samples/manifest.csv`)
- **Measurements:**
  1. Compare `M1` ViT predictions on original EXIF-stripped RGB vs OpenCV-preprocessed RGB (`gray_world` + LAB CLAHE + conservative contrast + bilateral denoise).
  2. Record prediction flip count, `mean |Δp|`, `max |Δp|`, and accuracy/Macro F1 delta.
- **Gate:** `appliedToClassifier` defaults to `False`. It may be enabled only if accuracy/F1 are non-degrading, flip count `<= 1/20`, and `mean |Δp| <= 0.05`; otherwise OpenCV preprocessing remains strictly a visual inspection/alignment aid while `M1`/`M3` consume original RGB.

---

## 2. Phase 2 — Custom PyTorch LSTM SST Forecasting (`M2`)

- **Scripts:** `experiments/v03/noaa_historical_audit.py`, `experiments/v03/lstm_sst.py`
- **Data Source:** Cached/live NOAA CRW Virtual Station `.txt` series (`lakshadweep`, `gulf_of_kutch`, `gulf_of_mannar`), parsed via `app.services.climate` parser.
- **Leak-Free Dataset Construction:**
  1. Reindex every station onto a **strict continuous daily calendar (`freq='D'`)** before constructing sliding windows (never shift across missing date gaps).
  2. Do **not** backfill (`bfill`) or interpolate target SST values across missing days; any window whose lookback `[t-59..t]` or target `t + H` contains `NaN` is excluded/dropped.
  3. **Input features:** Verified daily fields `sst_c`, `anomaly_c`, `sst_min_c`, `sst_max_c`, plus cyclical day-of-year `sin(2π·doy/365.25)`, `cos(2π·doy/365.25)`. (Avoid pre-April-1985 DHW/BAA zeros per `First Valid DHW/BAA Date`.)
  4. **Lookback & Horizons:** Lookback `L = 60` calendar days; multi-horizon targets `H in {7, 14, 30}` days ahead (predicting delta `SST(t+H) - SST(t)` or direct `SST(t+H)` evaluated in °C).
  5. **Chronological Split & Purge Gap:** Strictly chronological `train / val / test` partitions per station with a **`>= 30`-day purge gap** between `train` end and `val` start, and between `val` end and `test` start, ensuring zero `(lookback, target)` window overlap across splits.
  6. **Scaling:** Fit `StandardScaler` (or min/max) strictly on `train` split windows only.
- **Model & Training Design:**
  - Lightweight CPU `torch.nn.LSTM`: `1–2` layers, hidden size `32` or `64`, dropout `0.1–0.2` (if 2 layers), linear multi-horizon head (`3` outputs for `7, 14, 30`d).
  - Early stopping on validation loss (`patience = 8–10`), `AdamW`, deterministic seeds (`torch.manual_seed`, `numpy.random.seed`), bounded epochs after a small 1-station timing run.
  - Export weights via `safetensors` (or `state_dict` loadable with `weights_only=True`) + JSON preprocessing/scaler config to `models/v03/lstm/` (gitignored).
- **Mandatory Baselines & Metrics:**
  - Compare MAE (°C) and RMSE (°C) per `station × horizon` on held-out `test` against:
    1. **Last-Value Persistence:** `ŷ(t+H) = SST(t)`
    2. **Train-Only Day-of-Year Climatology:** Mean `SST` for calendar day-of-year computed strictly from `train`.
- **Pass/Fail Integration Gate:**
  - **PASS (Live Experimental Integration):** Clean held-out run with zero leakage AND credible skill (e.g., beating or matching persistence and DOY climatology cleanly across horizons) -> expose as clearly labelled **Experimental SST Forecast (not coral bleaching prediction)**.
  - **FAIL / UNDERPERFORM:** Report honest metrics and plots in `artifacts/v03/lstm/` and `audit/v03/`, keep `enable_sst_forecast=False`, and classify as `Experimental / Research-Only (Gated — Not Live Integrated)`.

---

## 3. Phase 3 — Custom XGBoost Bleaching Model & SHAP Explanations (`M3`)

- **Scripts:** `experiments/v03/bcodmo_audit.py`, `experiments/v03/xgboost_bleaching.py`
- **Data Source:** BCO-DMO Dataset 773466 (van Woesik & Kratochwill, 2022 global coral bleaching database) via BCO-DMO / ERDDAP programmatic download.
- **Data Audit & Leakage Prevention:**
  1. Audit schema, license, date/coordinate ranges, missingness, class balance, and same-`(Site_ID, Date)` repeated/multi-transect/multi-depth rows. Aggregate or group by `(Site_ID, Date)` before splitting so identical survey events never appear in both train and test.
  2. **Proxy & Target Leakage Audit:** Strictly exclude same-table target proxies (`Percent_Bleaching`, severity scores, mortality, observer comments) from predictor features. Never derive ground truth labels from NOAA CRW alert thresholds that are simultaneously used as predictors.
  3. **Task Definition:** Retrospective/current-condition binary (or explicitly defined thresholded) bleaching risk classification from audited environmental & site attributes available at observation time (not multi-week future prediction unless timestamps support it).
- **Splitting & Modeling:**
  - Evaluate under **both** `GroupKFold` / grouped holdout by `Site_ID` (spatial generalization) AND chronological holdout by `Date_Year` (temporal generalization).
  - Handle missing values natively in XGBoost (never impute with test stats) and handle class imbalance explicitly (`scale_pos_weight` computed from train fold only).
  - Hyperparameters: CPU `hist` tree method, bounded `max_depth` (`3–6`), `n_estimators` with early stopping on validation fold.
  - Save model strictly in **`.ubj` or `.json`** under `models/v03/xgboost/` (no pickle `.pkl`/`.joblib` model files).
- **Baselines, Metrics & SHAP Gate:**
  - Compare against **Majority Dummy** and **Logistic Regression** (median-imputed + scaled on train fold only) baselines.
  - Report Accuracy, Precision, Recall, Macro F1, confusion matrix, ROC-AUC, PR-AUC, and Brier score.
  - Reload saved `.ubj`/`.json` booster from disk and run `shap.TreeExplainer` (`verify additivity: base_value + sum(shap_values) ≈ raw margin`), generating global summary and per-sample waterfall plots.
- **Integration Gate:**
  - Check exact predictor parity against live Indian NOAA CRW `.txt` streams (`Depth_m`, `Exposure`, `Turbidity`, `Cyclone_Frequency`, `Temperature_Mean`, `ClimSST`, etc.). If live NOAA streams lack required site/benthic predictors, expose strictly as a **Research Evaluation Module** (`/api/v1/research/bleaching-risk/...`) on audited/user-supplied feature vectors without fabricating missing regional values.

---

## 4. Phase 4 — YOLO11 Coral Detection (`M4`)

- **Scripts:** `experiments/v03/coral_detection_audit.py`, `experiments/v03/yolo11_coral.py`
- **Candidates to Audit:** `CoralVision-AI-Datasets`, `LibreYOLO/coral-lwptl`, `NMFS-OSI/yolo11m-esa-coral-icra-detector`, Ultralytics `YOLO11n`.
- **Data Audit & Isolation:**
  1. Verify bounding-box annotations, class taxonomy, license compatibility, image duplicates (perceptual/MD5 hash), and video-frame/transect/site leakage across splits.
  2. Install `ultralytics` only if `pip install --dry-run` is clean; otherwise isolate strictly inside `experiments/.venv-train`.
- **Evaluation & Gate:**
  - Evaluate audited pretrained weights (clearly documenting single-species specialization if `Isopora crateriformis`) and/or run bounded CPU `YOLO11n` transfer learning (`imgsz=640`, small epoch budget, grouped train/val/test split) if a licensed general-coral box dataset is verified.
  - Report Precision, Recall, `mAP@0.50`, `mAP@0.50:0.95`, TP/FP/FN visual examples, and CPU latency (`ms/image`).
  - **Safety & Gate:** Record `.pt` SHA-256 and export verified weights to `.onnx` (ONNX Runtime) for backend execution. **Never** expose generic COCO `yolo11n.pt` as a coral detector. Integrate `POST /api/v1/uploads/{upload_id}/detect` only if held-out general-coral localization passes cleanly; otherwise leave `enable_coral_detection=False`.

---

## 5. Phase 5 — EfficientNetV2-S Coral Taxonomy (`M4`)

- **Scripts:** `experiments/v03/taxonomy_audit.py`, `experiments/v03/efficientnet_taxonomy.py`
- **Candidates to Audit:** `ReefNet-1.0`, `BobDerBaum/reefnet_species_images`, `CoralNet` / `Coralscapes` crops, `torchvision.models.efficientnet_v2_s`.
- **Task Granularity Rule:**
  - If species-level annotations are noisy, sparse, or unverified, collapse labels to **genus or coral morphology level** (e.g., branching, massive, plating/tabular, encrusting) and explicitly reject unsupported species claims (`C11`).
- **Training & Evaluation:**
  - Enforce site/survey/transect-grouped `train / val / test` splits (no random patch splitting from the same mosaic/transect).
  - Fine-tune `EfficientNetV2-S` head (and optional upper blocks if CPU budget allows) with class-weighted cross-entropy or focal loss, deterministic seeds, and early stopping.
  - Compare against Majority Dummy and frozen-feature Linear Probe baselines; report Accuracy, Macro F1, per-class recall, confusion matrix, and confidence calibration / unknown-threshold behavior (`"Unresolved / low confidence"` below threshold).
  - Export weights via `safetensors` or `weights_only=True` `state_dict` to `models/v03/taxonomy/`.
- **Integration Gate:** Integrate into survey pipeline (strictly on user-confirmed hard-coral ROI crops, never full images and never overriding `M1` health labels) ONLY if grouped held-out Macro F1 meaningfully beats baselines.
