# ReefGuard AI v0.3 — Target-Machine Performance & Memory Benchmarks

**Audit Date:** 2026-12-06  
**Target Machine:** Linux `6.2.0-39-generic` (`x86_64`), `12th Gen Intel(R) Core(TM) i5-12500H` (12 cores / 16 threads, **CPU-only**), `15 GiB` RAM (`~7.1–7.5 GiB` available), `4.0 GiB` swap.

---

## 1. Inference & Preprocessing Latency / Memory Benchmarks

| Component | Workload / Input | Cold / Load Time | Warm CPU Latency | Peak / Resident RSS | Live Status |
|---|---|---|---|---|---|
| **M1** NOAA ViT (`safetensors`) | 224x224 ROI patch (`20` D1 samples) | `52.85 ms` offline (`~87.2 s` cold DL) | **`136.92–191.17 ms`** (`median 159.86 ms`, `P95 731.07 ms`) | `~722–747 MiB` | Active |
| **M3** SegFormer-B2 (`1024px` cap) | `coralscapes_demo_site23.png` (`2048x1024` -> `1024x512`) | `42.0 ms` offline (`~30.4 s` cold DL) | **`2,027.18 ms`** (`v0.2.1` API e2e `3.29–4.33 s`) | **`~1.97 GiB`** (`2,016.05 MiB`; uncapped `2048x1024` was `5.57 GiB` / `15.22 s`) | Active |
| **V03-SAM2** `sam2.1-hiera-tiny` | `site23` (`sam2_max_dim=1024`) & D1 (`224x224`) | `39.0 ms` cached load | **`1,184.62–1,198.30 ms`** (`site23` point/bbox), **`1,512.63–1,558.62 ms`** (D1) | `896.95 MB` resident (M1+M3+SAM2), **`1,847.59 MB`** peak RSS | Active |
| **V03-TAX** `EfficientNetV2-S` (`safetensors`) | Single confirmed hard-coral ROI crop (`224x224`) | Loaded once | **`37.26 ms` mean** (`median 37.41 ms`, `P95 37.73 ms`) | `2,698.8 MB` during training (inference negligible delta) | Active |
| **V03-XAI** ViT Attention Rollout (`eager`) | `14x14` class-conditional rollout (`20` D1 patches) | Shares `M1` eager instance | **`446.32 ms` mean** (`median 490.91 ms`, `P95 551.51 ms`) | **`1,700.28 MB`** peak RSS | Active |
| **V03-YOLO** `YOLO11n` (`.onnx`) | `LibreYOLO/coral-lwptl` (`640x640`) & `site23` | ONNX Runtime | **`45.98 ms` mean** (`median 43.35 ms`, `P95 58.67 ms`; `42.42 ms` `site23`) | Gated out (`enable_coral_detection=False`) | Gated |
| **V03-YOLO-ICRA** (`.onnx`, `80.9 MB`) | `site23` (`1024px`) | ONNX Runtime | `1,035.0 ms` | Not wired | Blocked (Specialist) |

---

## 2. Offline Training & Audit Benchmarks (`CPU-Only`)

| Job | Script | Runtime (s) | Peak RSS (MB) | Output Artifact |
|---|---|---|---|---|
| **M2 PyTorch LSTM** (`2` layers, `hidden=64`, `direct`+`delta` candidate eval) | `experiments/v03/lstm_sst.py` | `382.52 s` (`~6.4 min`, `4` threads) | `1,236.53 MB` | `models/v03/lstm/model.safetensors` |
| **M3 XGBoost + TreeExplainer SHAP** (`5`-fold CV + holdout + chrono + SHAP) | `experiments/v03/xgboost_bleaching.py` | `21.84 s` | `338.40 MB` | `models/v03/xgboost/model.ubj` |
| **M4 YOLO11n** (`15` epochs, `imgsz=640`, `experiments/.venv-train`) | `experiments/v03/yolo11_coral.py` | `1,677.41 s` (`~28.0 min`) | `3,428.80 MB` | `models/v03/detection/yolo11n_coral_grouped.onnx` |
| **M4 EfficientNetV2-S** (`10` epochs, `EPFL-ECEO/coralscapes`) | `experiments/v03/efficientnet_taxonomy.py` | `1,560.94 s` (`~26.0 min`) | `2,698.80 MB` | `models/v03/taxonomy/efficientnetv2s_coral_morphology.safetensors` |

---

## 3. Single-Worker Concurrency & Memory Headroom

- All heavy vision inference paths (`VisionClassifier`, `SegmentationService`, `Sam2Service`, `TaxonomyService`, `VitXaiService`) execute under `VisionClassifier.run_exclusive` (`asyncio.Semaphore(1)` + 1-worker `ThreadPoolExecutor`, returning `429 INFERENCE_BUSY` on contention).
- Resident footprints remain well inside the `7.1–7.5 GiB` available RAM envelope because `V03-XAI` reuses `M1` (`eager`), `V03-YOLO` (`3.4 GiB` training peak, `46 ms` ONNX) is gated off, and optional services serialize cleanly on CPU.
