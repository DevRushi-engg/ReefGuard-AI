# ReefGuard AI v0.3 — Custom Training & Empirical Evaluation Results

**Audit Date:** 2026-12-06  
**Scope:** Reproducible metrics, baselines, split boundaries, and gate outcomes for every trained or empirically evaluated model in `v0.3` (`M1`–`M5`).

---

## 1. Phase 1 — OpenCV Preprocessing Compatibility (`V03-PREP`)

- **Artifact:** `artifacts/v03/preprocessing/compat_results.json`
- **Test Set:** 20 deterministic `D1` test patches (`artifacts/samples/manifest.csv`) evaluated via `M1` (`NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1`).
- **Original EXIF-Stripped RGB Baseline:** `0.9000` accuracy (`18/20`), `0.8990` Macro F1 (`CORAL` R=`1.0000`, `CORAL_BL` R=`0.8000`).

| Configuration | Accuracy | Macro F1 | Flips (`/20`) | `mean \|Δp\|` | `max \|Δp\|` | Gate (`flips<=1, mean\|Δp\|<=0.05, Δacc>=0`) |
|---|---|---|---|---|---|---|
| `gray_world` + LAB CLAHE + contrast `1.05` + bilateral | `0.7000` (`-0.20`) | `0.7000` (`-0.199`) | `4` (`20%`) | `0.200640` | `0.739054` | **FAIL** |
| `shades_of_gray` + LAB CLAHE + contrast `1.05` + bilateral | `0.7000` (`-0.20`) | `0.7000` (`-0.199`) | `4` (`20%`) | `0.185211` | `0.729764` | **FAIL** |
| `clahe_only` (`whiteBalance="none"`, `denoise="none"`) | `0.9000` (`0.00`) | `0.8990` (`0.000`) | `0` (`0%`) | `0.066510` | `0.274955` | **FAIL** (`mean \|Δp\| > 0.05`) |

- **Outcome:** `appliedToClassifier` stays permanently `false`. Preprocessing is integrated strictly for human visual inspection/alignment.

---

## 2. Phase 2 — Custom PyTorch LSTM SST Forecasting (`V03-LSTM`)

- **Artifacts:** `artifacts/v03/lstm/evaluation_summary.json`, `models/v03/lstm/{model.safetensors,config.json,scaler.json}`
- **Architecture & Training:** 2-layer `torch.nn.LSTM` (`hidden_size=64`, `dropout=0.15`, `input_dim=9`, `L=60` calendar days, horizons `{7, 14, 30}` days, `seed=42`), `direct` mode selected on validation MSE (`0.205197` at epoch `24` vs `delta` `0.211710`).
- **Leak-Free Partitions (60-day purge gaps):**
  - `Train`: `1985-01-01`..`2014-02-11` (`31,635` windows)
  - `Purge 1`: `60` days -> `Val`: `2014-04-13`..`2020-07-08` (`6,570` windows)
  - `Purge 2`: `60` days -> `Test`: `2020-09-07`..`2026-12-03` (`2,190` windows/station, `test_anchor_range` `2020-11-05`..`2026-11-03`)

| Station | Horizon | LSTM MAE / RMSE (°C) | Persistence MAE / RMSE (°C) | Train DOY Clim MAE / RMSE (°C) | Beats Both? |
|---|---|---|---|---|---|
| `lakshadweep` | `7d` | `0.2590 / 0.3343` | **`0.2534`** `/ 0.3344` | `0.6365 / 0.7622` | **No** (`+0.0056°C` MAE vs persist) |
| `lakshadweep` | `14d` | **`0.2793 / 0.3624`** | `0.3556 / 0.4600` | `0.6394 / 0.7659` | **Yes** |
| `lakshadweep` | `30d` | **`0.3517 / 0.4352`** | `0.5763 / 0.7172` | `0.6474 / 0.7742` | **Yes** |
| `gulf_of_kutch` | `7d` | **`0.3866 / 0.4887`** | `0.4773 / 0.5898` | `0.7735 / 0.9128` | **Yes** |
| `gulf_of_kutch` | `14d` | **`0.4436 / 0.5570`** | `0.7663 / 0.9239` | `0.7763 / 0.9148` | **Yes** |
| `gulf_of_kutch` | `30d` | **`0.4992 / 0.6320`** | `1.3567 / 1.6417` | `0.7803 / 0.9173` | **Yes** |
| `gulf_of_mannar` | `7d` | **`0.3562 / 0.4575`** | `0.3910 / 0.5063` | `0.6148 / 0.7382` | **Yes** |
| `gulf_of_mannar` | `14d` | **`0.3822 / 0.4886`** | `0.5199 / 0.6661` | `0.6154 / 0.7389` | **Yes** |
| `gulf_of_mannar` | `30d` | **`0.4058 / 0.5182`** | `0.7561 / 0.9494` | `0.6162 / 0.7396` | **Yes** |

- **Aggregate Mean MAE:** LSTM **`0.3737°C`** vs Persistence `0.6058°C` vs DOY Climatology `0.6778°C` (`8/9` station-horizons beat both baselines).
- **Gate:** **PASSED** (`enable_sst_forecast=True`, Category 2: `Integrated — Custom Trained & Validated`, experimental SST trajectory only).

---

## 3. Phase 3 — Custom XGBoost Bleaching Risk & TreeExplainer SHAP (`V03-XGB`)

- **Artifacts:** `artifacts/v03/xgboost/eval_metrics.json`, `models/v03/xgboost/{model.ubj,metadata.json,heldout_samples.json}`
- **Dataset & Task:** `17,368` labeled `(Site_ID, Date)` events (`11,068` sites; `28.8%` positive `Percent_Bleaching >= 10.0%`); `19` leak-free predictors (excluded `24` full-archive summary columns + `15` proxy/ID columns).
- **Model:** `xgboost==3.2.0` (`tree_method="hist"`, `max_depth=4`, `learning_rate=0.05`, `scale_pos_weight=2.5021`, `best_iteration=799` on site holdout).

| Evaluation Regime | Model | Accuracy | Precision | Recall | Macro F1 | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|---|---|---|---|---|
| **5-Fold Site `GroupKFold`** | `XGBoost (balanced)` | `0.8381±0.0099` | `0.6844±0.0156` | `0.8134±0.0164` | `0.8125±0.0107` | **`0.9042±0.0088`** | **`0.8059±0.0151`** | **`0.1168`** |
| **5-Fold Site `GroupKFold`** | `Logistic Regression` | `0.7108±0.0065` | `0.4987±0.0099` | `0.6920±0.0099` | `0.6796±0.0052` | `0.7679±0.0038` | `0.5729±0.0072` | `0.1968` |
| **5-Fold Site `GroupKFold`** | `Majority Dummy` | `0.7120±0.0026` | `0.0000` | `0.0000` | `0.4159±0.0009` | `0.5000` | `0.2880` | `0.2880` |
| **80/20 Site Holdout** (`3,471` events) | `XGBoost (balanced)` | `0.8269` | `0.6624` | `0.8484` | `0.8066` | **`0.8968`** | **`0.7828`** | `0.1268` |
| **80/20 Site Holdout** (`3,471` events) | `Logistic / Dummy` | `0.6897 / 0.7035` | `0.4840 / 0.0` | `0.7075 / 0.0` | `0.6653 / 0.4130` | `0.7589 / 0.5000` | `0.5733 / 0.2965` | `0.2035 / 0.2965` |
| **Chrono `>=2016` All** (`2,771` events) | `XGBoost (balanced)` | `0.8365` | `0.6335` | `0.5164` | `0.7341` | **`0.8074`** | **`0.5920`** | **`0.1243`** |
| **Chrono `>=2016` Site-Disjoint** (`1,301` unseen) | `XGBoost (balanced)` | `0.8032` | `0.7308` | `0.6537` | `0.7730` | **`0.8294`** | **`0.7246`** | **`0.1496`** |
| **Chrono `>=2016` Site-Disjoint** (`1,301` unseen) | `Logistic / Dummy` | `0.7456 / 0.6649` | `0.5989 / 0.0` | `0.7294 / 0.0` | `0.7276 / 0.3994` | `0.7839 / 0.5000` | `0.6299 / 0.3351` | `0.1912 / 0.3351` |

- **SHAP Verification (`shap==0.51.0` `TreeExplainer`):** `.ubj` reload probability max diff `0.0`; `base_value = 0.086446`; max additivity error **`8.6608e-06`** (mean `1.1267e-06`). Top mean `|SHAP|`: `Depth_m` (`0.5031`), `Longitude_Degrees` (`0.4916`), `TSA_DHW` (`0.4578`), `Temperature_Kelvin` (`0.3810`).
- **Gate:** **BLOCKED FOR LIVE INDIAN STATIONS** (missing benthic predictors + CoRTAD definition mismatch + informative `Depth_m` missingness) -> Category 4: `Experimental / Research-Only (Gated — Not Live Integrated)` (`/research`).

---

## 4. Phase 4 — YOLO11 Coral Detection (`V03-YOLO` & `V03-YOLO-ICRA`)

- **Artifacts:** `artifacts/v03/detection/{coral_detection_audit.json,yolo11_coral_eval.json}`
- **`LibreYOLO/coral-lwptl` Sequence-Disjoint `YOLO11n`:** Re-split `594` images into `11` sequence-disjoint clusters (`437` train / `60` val / `97` test), collapsed to 1-class `hard_coral`. Trained `15` epochs (`imgsz=640`) in isolated `experiments/.venv-train`, exported to `models/v03/detection/yolo11n_coral_grouped.onnx` (`c243226e...`).
  - **Held-Out Test (`97` images, `2,297` boxes):** Precision `0.5097`, Recall `0.3879`, `mAP50 = 0.3914`, `mAP50-95 = 0.2482` (`ONNX conf>=0.25`: `TP=855`, `FP=695`, `FN=1442`; `site23` demo `4` boxes `>=0.25`).
  - **Gate:** **FAILED** (`mAP50 = 0.3914 < 0.45`, `R = 0.3879 < 0.45`) -> `enable_coral_detection=False`, Category 4: `Experimental / Research-Only`.
- **`NMFS-OSI/yolo11m-esa-coral-icra-detector`:** `cbef406b...` (`agpl-3.0`, `.onnx` `3c1e73f8...`) single-species *Isopora crateriformis* (`nc=1`) specialist; `0` detections `>=0.25` on `site23` (max conf `0.1809`) -> Category 6 (`Blocked / Deferred`).

---

## 5. Phase 5 — EfficientNetV2-S Coral Morphology (`V03-TAX`)

- **Artifacts:** `artifacts/v03/taxonomy/efficientnet_taxonomy_eval.json`, `models/v03/taxonomy/{efficientnetv2s_coral_morphology.safetensors,efficientnetv2s_coral_morphology.json}`
- **Dataset:** `EPFL-ECEO/coralscapes` (`ce6fa7f5...`, `Apache-2.0`), strictly dive-site-disjoint (`27` train / `3` val / `5` test Red Sea dive sites), 4 morphology classes (`branching`, `massive_meandering`, `other_coral`, `table_acropora`).
- **Held-Out Test (`5` dive sites, `1,362` crops):**

| Model | Test Accuracy | Test Macro F1 | Notes |
|---|---|---|---|
| **Majority Dummy** | `0.3238` | `0.1223` | Always predicts `branching` |
| **Frozen EfficientNetV2-S Linear Probe** | `0.6725` | `0.5698` | Frozen backbone baseline |
| **Fine-Tuned `EfficientNetV2-S` (10 epochs)** | **`0.7599`** | **`0.6586`** | Best val Macro F1 `0.7448` (epoch 8) |

- **Per-Class Recall / F1 (Test):** `branching` (`n=441`): R=`0.8685`, F1=`0.8521`; `massive_meandering` (`n=540`): R=`0.8241`, F1=`0.8069`; `other_coral` (`n=361`): R=`0.5429`, F1=`0.5895`; `table_acropora` (`n=20`): R=`0.5500`, F1=`0.3860`.
- **Threshold (`0.55`):** Covers `94.49%` of test crops at `0.7778` selective accuracy (`5.51%` flagged `"Unresolved / low confidence"`).
- **Gate:** **PASSED** -> `enable_species_taxonomy=True`, Category 2: `Integrated — Custom Trained & Validated` (morphology-level on confirmed hard-coral ROIs only).

---

## 6. Phase 6A — ViT Visual Explainability (`V03-XAI`)

- **Artifact:** `artifacts/v03/xai/vit_xai_eval.json`
- **`eager` vs `sdpa` Parity (`M1`, `20` D1 patches):** `max |Δp| = 4.1723e-07 <= 1e-5`, `20/20` label agreements.
- **Class-Conditional Distinctness (`CORAL` vs `CORAL_BL` Gradient-Weighted Attention Rollout, `14x14` tokens):** `mean cos_sim = 0.815498`, `max cos_sim = 0.952212 < 0.99`, `min L1 = 0.031915 > 0`, `mean L1 = 0.110660` (`20/20` distinct).
- **Gate:** **PASSED** -> `enable_vit_xai=True`, Category 3: `Integrated — Pretrained / Deterministic Pipeline`.
