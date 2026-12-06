# ReefGuard AI v0.3 — Empirical Feasibility Results

**Status:** M0 Baseline & M1 Phase 1 Verified; Phases 2–6 **`PENDING`** empirical execution in Milestones `M2`–`M5`.  
**Rule:** Only verified target-machine measurements are recorded here. Unrun benchmarks, accuracies, and dataset audits remain explicitly marked `PENDING`.

---

## 1. M0 Verified Host Hardware, Runtime & Baseline Benchmarks

Measured directly on target machine (`2026-12-06`):

| Resource / Baseline | Verified Measurement |
|---|---|
| **OS / Kernel** | Linux `6.2.0-39-generic` (`x86_64`, Ubuntu SMP) |
| **CPU / Accelerator** | `12th Gen Intel(R) Core(TM) i5-12500H` (12 cores / 16 threads), **CPU-only** (no GPU) |
| **Memory** | `15 GiB` RAM (`~7.1–7.5 GiB` available under active desktop), `4.0 GiB` swap |
| **Disk** | `/dev/nvme0n1p6`: `197 GiB` total, `97 GiB` free |
| **Runtimes** | Python `3.11.4` (`.venv`), Node `v22.14.0` (`npm 10.9.2`), Docker `25.0.2` (`postgres:16-alpine`) |
| **M1 ViT (`v0.2.1` Baseline)** | Offline load `~53 ms`, Peak RSS `~722–747 MiB`; warm CPU inference `136.9–191.2 ms` (`P95 731.1 ms` incl. warmup); 20-patch D1 smoke `18/20` (`0.9000` sample accuracy, `4/20` `<0.70` reviewRequired) |
| **M3 SegFormer (`v0.2.1` Baseline)** | Offline load alongside M1 `+10.8 MiB` delta (`~368 MiB` resident); `1024px` cap inference `~3.29–4.33 s`, Peak RSS `~1.97 GiB` (`2048x1024` native uncapped was `15.22 s` / `5.57 GiB`) |
| **Combined Memory Headroom** | With ~7.1–7.5 GiB available RAM, keeping M1 + M3 + heavy optional models (`SAM2.1`, `YOLO11`, `EfficientNetV2-S`) simultaneously resident risks exceeding ~4.5 GiB safe margin -> single-worker semaphore (`Semaphore(1)`) + bounded lazy loading required if combined RSS approaches limit |

---

## 2. Phase 1 Feasibility (R2: OpenCV Preprocessing & SAM2.1 Hiera Tiny) — **VERIFIED (`M1`)**

| Check | Pre-Registered Gate Criterion | Empirical Result (`2026-12-06`) |
|---|---|---|
| **Python Dep Compatibility** | `pip install --dry-run opencv-python-headless` + `pip check` == 0 broken | **PASS**: `opencv-python-headless==5.1.0.95` installed cleanly alongside `numpy==2.4.6` and `torch==2.15.0+cpu`; `.venv/bin/python -m pip check` = `0` broken. |
| **Preprocessing Compatibility (`preprocess_compat.py`)** | M1 prediction flip count `<= 1/20`, `mean |Δp| <= 0.05`, non-degrading D1 accuracy/F1 before allowing `appliedToClassifier=True`; otherwise default `appliedToClassifier=False` | **GATE FAILED FOR CLASSIFIER INPUT (`appliedToClassifier = false` permanently)**: Baseline original RGB = `0.90` acc (`18/20`), `0.899` Macro F1.<br>- `gray_world` + CLAHE + contrast + bilateral: **`4/20` flips** (`0.20`), acc `0.90 -> 0.70` (`-0.20`), Macro F1 `0.70` (`-0.199`), `mean |Δp| = 0.20064`, `max |Δp| = 0.739054`.<br>- `shades_of_gray` + CLAHE + contrast + bilateral: **`4/20` flips** (`0.20`), acc `0.90 -> 0.70` (`-0.20`), Macro F1 `0.70` (`-0.199`), `mean |Δp| = 0.185211`, `max |Δp| = 0.729764`.<br>- `clahe_only` (`whiteBalance="none"`, `denoiseMethod="none"`): `0/20` flips, acc `0.90 -> 0.90`, Macro F1 `0.899`, `mean |Δp| = 0.06651 > 0.05`, `max |Δp| = 0.274955`.<br>Recorded in `artifacts/v03/preprocessing/compat_results.json`; original EXIF-stripped RGB remains mandatory for M1/M3 inference. |
| **SAM2.1 Supply Chain & Load** | `facebook/sam2.1-hiera-tiny` uses `safetensors` (or audited `weights_only=True`), `trust_remote_code=False`, loads cleanly in `transformers==4.57.6` | **PASS**: `facebook/sam2.1-hiera-tiny` @ `de431c4043854a71d8101e17995dfe596bf101a5` (`apache-2.0`), `model.safetensors` (SHA-256 `48c14467e5cf9e51870511feb72c89688e82dd74523142c0538b663e193ac2a7`), `trust_remote_code=False`, `transformers==4.57.6`. Cached cold-start load `0.039 s` (`39 ms`). |
| **SAM2.1 CPU Latency & RSS** | Warm prompt latency `< 30 s` on CPU; Peak RSS fits comfortably inside 7.1 GiB available RAM alongside M1/M3 | **PASS**: `coralscapes_demo_site23.png` (`2048x1024`, `sam2_max_dim=1024`): cold point `1,223.5 ms` (`1.22 s`), warm point `1,198.3 ms`, warm bbox `1,184.62 ms`, warm point+bbox `1,193.11 ms` (~`1.2 s`). D1 `224x224` patches: `1,512.63 ms` & `1,558.62 ms` (~`1.5 s`). Resident baseline `896.95 MB` (M1+M3+SAM2); peak RSS **`1,847.59 MB`** (`~1.80 GiB`), well within host RAM budget. |
| **SAM2.1 Mask Parity vs SegFormer M3** | Point & bbox prompt masks match `(orig_h, orig_w)`, valid coral/background separation on `coralscapes_demo_site23.png` & D1 | **PASS**: Promptable binary foreground masks upsampled via nearest-neighbor to `(orig_h, orig_w)`. On `site23`, SegFormer M3 (`2,027.18 ms`) produced `235,945` hard-coral pixels (`11.25%` across 13 allowlisted classes); SAM2.1 bbox (`380,484` px, `18.14%`, predicted IoU `0.6446`, IoU vs M3 hard coral `0.1715`) and point+bbox (`380,464` px, `18.14%`, predicted IoU `0.6904`, IoU vs M3 `0.1767`) capture prompt-specific foreground colonies (distinct from M3 semantic class map). Integrated as promptable option alongside M3 (`enable_sam2_segmentation` defaults `False` safely until weights cached/enabled). Recorded in `artifacts/v03/sam2/sam2_benchmark.json`. |

---

## 3. Phase 2 Feasibility (R3: NOAA Historical Audit & PyTorch LSTM SST) — `PENDING (M2)`

| Check | Pre-Registered Gate Criterion | Empirical Result |
|---|---|---|
| **NOAA Virtual Station Audit** | Exact row counts, date span (`1985-01-01`..latest), gap count, duplicate check, sentinel count, `First Valid DHW/BAA Date` across all 3 stations | `PENDING` |
| **Leak-Free Split Integrity** | Daily calendar reindex (`freq='D'`), `L=60`, `H in {7, 14, 30}`, `>=30`-day purge gap, train-only scaler, zero future leakage | `PENDING` |
| **CPU Training Feasibility** | Bounded CPU training runtime, deterministic seeds, `safetensors`/`weights_only=True` export | `PENDING` |
| **Held-Out Skill vs Baselines** | MAE and RMSE per station × horizon vs **last-value persistence** and **train-only DOY climatology**; live UI integration ONLY if model performs credibly vs baselines | `PENDING` |

---

## 4. Phase 3 Feasibility (R4: BCO-DMO 773466 Audit & XGBoost + SHAP) — `PENDING (M3)`

| Check | Pre-Registered Gate Criterion | Empirical Result |
|---|---|---|
| **BCO-DMO 773466 Schema & Leakage Audit** | Documented license, row/site/year counts, missingness, same-`(Site_ID, Date)` aggregation, proxy column exclusion (`Percent_Bleaching` etc.) | `PENDING` |
| **Task & Evaluation Validity** | Site-grouped AND chronological held-out evaluation; Accuracy, Precision, Recall, Macro F1, ROC-AUC, PR-AUC, Brier vs majority & linear baselines | `PENDING` |
| **Serialization & SHAP Parity** | `.ubj`/`.json` save + reload round-trip verified; `shap.TreeExplainer` produces exact additive contributions (`sum(shap) + base_value ≈ margin`) | `PENDING` |
| **Live Predictor Availability Check** | Check whether live NOAA `.txt` files supply BCO-DMO site/benthic predictors (`Depth_m`, `Exposure`, `Turbidity`, etc.); if missing, restrict to **Research Evaluation Module** | `PENDING` |

---

## 5. Phase 4 & Phase 5 Feasibility (R5: YOLO11 Coral Detection & EfficientNetV2-S Taxonomy) — `PENDING (M4)`

| Check | Pre-Registered Gate Criterion | Empirical Result |
|---|---|---|
| **Detection Dataset Audit** | Inspect `CoralVision-AI-Datasets`, `LibreYOLO/coral-lwptl`, `NMFS-OSI/yolo11m-esa-coral-icra-detector`: boxes, classes, license, duplicates, video-frame/site leakage | `PENDING` |
| **YOLO11 Evaluation & Pickle Gate** | Precision, Recall, mAP50, mAP50–95, CPU latency; `.pt` SHA-256 + `.onnx` export if integrated; never COCO YOLO | `PENDING` |
| **Taxonomy Dataset Audit** | Inspect `ReefNet-1.0`, `BobDerBaum/reefnet_species_images`, `CoralNet`/`Coralscapes`: species vs genus/morphology reliability, site grouping, license | `PENDING` |
| **EfficientNetV2-S Grouped Eval** | Accuracy, Macro F1, per-class recall, confusion matrix vs majority/linear baseline on grouped split; ROI-only execution | `PENDING` |

---

## 6. Phase 6 Feasibility (R6: ViT Visual XAI & Copernicus Marine) — `PENDING (M5)`

| Check | Pre-Registered Gate Criterion | Empirical Result |
|---|---|---|
| **ViT Eager vs SDPA Parity** | `M1` loaded with `attn_implementation="eager"` achieves `max |Δp| <= 1e-5` vs default `sdpa` | `PENDING` |
| **Class-Conditional Attribution** | Distinct `14x14` patch attribution maps for `CORAL` vs `CORAL_BL` target classes; verified CPU latency & overlay quality | `PENDING` |
| **Copernicus Marine Access** | Official account/credential requirements, dataset IDs, spatial/temporal resolution, `copernicusmarine` API compatibility, and license documented | `PENDING` |
