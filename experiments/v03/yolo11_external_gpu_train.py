"""External-GPU (Colab/Kaggle) YOLO11n / YOLO11s Coral Detection Training Script (M1 Part A).

Designed to run on an external NVIDIA GPU (e.g., Colab T4/L4/A100 or Kaggle P100/T4).
DO NOT run full GPU training on a CPU-only host; use `--dry-run` locally to validate
configuration, dataset leakage checks, PR-curve/threshold-sweep logic, and CLI.

Key features:
  - Supports YOLO11n and YOLO11s (`--variants yolo11n yolo11s`, auto-selecting based on VRAM).
  - Tuned `imgsz=960` (preserving small colonies on 2048x1024 Coralscapes scenes),
    cosine LR, early stopping (`patience=20`), and underwater HSV/scale/mosaic/mixup augmentations.
  - Strict pre-training leakage assertion (0 site/sequence overlap; 0 pseudo-labels in val/test).
  - Validation-only confidence threshold sweep (`0.05..0.90`); held-out test evaluated once.
  - Precision-Recall curve export (CSV/JSON/PNG), FP/FN error slices, and resource/latency logging.
  - ONNX export (`opset=17`) + sidecar JSON metadata enforcing preserved `mAP50 >= 0.45 && Recall >= 0.45` gate.

Usage:
  # Local CPU validation (no training):
  experiments/.venv-train/bin/python experiments/v03/yolo11_external_gpu_train.py --dry-run

  # External GPU full run:
  python experiments/v03/yolo11_external_gpu_train.py \
      --data-yaml datasets/v03/coralscapes_yolo_1cls/data.yaml \
      --variants yolo11n yolo11s --imgsz 960 --epochs 80
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import resource
import shutil
import sys
import time
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_YAML = REPO_ROOT / "datasets" / "v03" / "coralscapes_yolo_1cls" / "data.yaml"
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "v03" / "yolo11_coral" / "external_gpu_runs"
DEFAULT_MODEL_OUT = REPO_ROOT / "models" / "v03" / "detection"

BASELINE_METRICS = {
    "model": "yolo11n_coral_grouped (15ep CPU, 640px, lwptl-only)",
    "mAP50": 0.3914,
    "mAP50_95": 0.2482,
    "recall": 0.3879,
    "precision": 0.5097,
}
ACCEPTANCE_GATE = {"min_mAP50": 0.45, "min_recall": 0.45}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    x0 = max(float(a[0]), float(b[0]))
    y0 = max(float(a[1]), float(b[1]))
    x1 = min(float(a[2]), float(b[2]))
    y1 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def inspect_compute_environment() -> dict[str, Any]:
    import torch

    cuda_ok = torch.cuda.is_available()
    info: dict[str, Any] = {
        "torch_version": torch.__version__,
        "cuda_available": cuda_ok,
        "device_count": torch.cuda.device_count() if cuda_ok else 0,
        "gpu_name": torch.cuda.get_device_name(0) if cuda_ok else None,
        "gpu_vram_gb": None,
        "recommended_batch_960": 4,
    }
    if cuda_ok:
        props = torch.cuda.get_device_properties(0)
        vram_gb = round(props.total_memory / (1024**3), 2)
        info["gpu_vram_gb"] = vram_gb
        info["recommended_batch_960"] = 16 if vram_gb >= 20.0 else (8 if vram_gb >= 12.0 else 4)
    return info


def verify_dataset_integrity(data_yaml: Path) -> dict[str, Any]:
    """Verify data.yaml splits exist and manifest.json (if present) reports zero leakage."""
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Dataset data.yaml not found: {data_yaml}")
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    ds_root = Path(cfg.get("path", data_yaml.parent))
    if not ds_root.is_absolute():
        ds_root = (data_yaml.parent / ds_root).resolve()

    counts = {}
    for sp in ("train", "val", "test"):
        rel = cfg.get(sp)
        if not rel:
            raise ValueError(f"Missing '{sp}' split in {data_yaml}")
        img_dir = ds_root / rel
        if not img_dir.is_dir():
            raise FileNotFoundError(f"Missing split directory: {img_dir}")
        imgs = [p for p in img_dir.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
        counts[sp] = len(imgs)

    manifest_path = ds_root / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        leak = manifest.get("leakage_audit", {})
        if not leak.get("leakage_free", False):
            raise ValueError(f"Dataset manifest failed leakage audit: {leak}")
        for eval_sp in ("val", "test"):
            pl_count = manifest.get("final_counts", {}).get(eval_sp, {}).get("pseudo_label_images", 0)
            if pl_count > 0:
                raise ValueError(f"Pseudo-labels found in {eval_sp} split ({pl_count})!")

    return {"data_yaml": str(data_yaml), "dataset_root": str(ds_root), "image_counts": counts}


def sweep_validation_thresholds(
    predictions_by_img: list[dict[str, Any]],
    *,
    iou_match_thresh: float = 0.50,
    thresholds: list[float] | None = None,
) -> dict[str, Any]:
    """Sweep confidence thresholds strictly on validation predictions (never test!).

    Each entry in `predictions_by_img`:
      {"image": str, "gt_xyxy": list[list[float]], "preds": list[{"xyxy": list[float], "conf": float}]}
    """
    if thresholds is None:
        thresholds = [round(0.05 * i, 2) for i in range(1, 19)]  # 0.05 .. 0.90

    rows = []
    for th in thresholds:
        tp = fp = fn = 0
        for item in predictions_by_img:
            gt_boxes = [np.asarray(g, dtype=np.float32) for g in item["gt_xyxy"]]
            preds = sorted(
                [p for p in item["preds"] if float(p["conf"]) >= th],
                key=lambda x: -float(x["conf"]),
            )
            matched = set()
            for pr in preds:
                pbox = np.asarray(pr["xyxy"], dtype=np.float32)
                best_iou = 0.0
                best_gi = -1
                for gi, gbox in enumerate(gt_boxes):
                    if gi in matched:
                        continue
                    iou = _iou_xyxy(pbox, gbox)
                    if iou > best_iou:
                        best_iou = iou
                        best_gi = gi
                if best_iou >= iou_match_thresh and best_gi >= 0:
                    matched.add(best_gi)
                    tp += 1
                else:
                    fp += 1
            fn += len(gt_boxes) - len(matched)

        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2.0 * prec * rec / max(1e-9, prec + rec)
        rows.append(
            {
                "conf_threshold": th,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
            }
        )

    best_f1 = max(rows, key=lambda r: (r["f1"], r["recall"]))
    return {
        "sweep": rows,
        "selected_conf_threshold": best_f1["conf_threshold"],
        "selected_val_metrics": best_f1,
    }


def export_pr_curve(
    sweep_rows: list[dict[str, Any]],
    out_dir: Path,
    *,
    tag: str,
) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{tag}_pr_curve.csv"
    png_path = out_dir / f"{tag}_pr_curve.png"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["conf_threshold", "precision", "recall", "f1", "tp", "fp", "fn"]
        )
        writer.writeheader()
        writer.writerows(sweep_rows)

    recalls = [r["recall"] for r in sweep_rows]
    precisions = [r["precision"] for r in sweep_rows]
    fig, ax = plt.subplots(figsize=(6, 4.5), dpi=140)
    ax.plot(recalls, precisions, marker="o", linewidth=2, color="#0d9488", label=tag)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall Curve ({tag})")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(png_path)
    plt.close(fig)

    return {"csv": str(csv_path), "png": str(png_path)}


def build_training_hyperparams(args: argparse.Namespace, batch: int) -> dict[str, Any]:
    return {
        "data": str(args.data_yaml.resolve()),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": batch,
        "patience": args.patience,
        "optimizer": "AdamW",
        "lr0": args.lr0,
        "lrf": args.lrf,
        "cos_lr": True,
        "warmup_epochs": 3.0,
        "close_mosaic": min(15, max(5, args.epochs // 5)),
        "seed": args.seed,
        "deterministic": True,
        "rect": False,
        # Underwater-calibrated augmentations
        "hsv_h": 0.02,
        "hsv_s": 0.50,
        "hsv_v": 0.40,
        "scale": 0.60,
        "translate": 0.10,
        "mosaic": 0.80,
        "mixup": 0.15,
        "fliplr": 0.50,
        "flipud": 0.0,
    }


def _collect_split_predictions_ultralytics(
    model: Any, img_dir: Path, lbl_dir: Path, imgsz: int
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    imgs = sorted([p for p in img_dir.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
    records: list[dict[str, Any]] = []
    latencies: list[float] = []
    for img_p in imgs:
        im = cv2.imread(str(img_p))
        h, w = im.shape[:2]
        lbl_p = lbl_dir / f"{img_p.stem}.txt"
        gt_xyxy = []
        if lbl_p.is_file():
            for ln in lbl_p.read_text(encoding="utf-8").splitlines():
                ps = ln.strip().split()
                if len(ps) == 5:
                    cx, cy, bw, bh = map(float, ps[1:])
                    gt_xyxy.append(
                        [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]
                    )
        t0 = time.perf_counter()
        res = model.predict(source=str(img_p), imgsz=imgsz, conf=0.05, iou=0.45, verbose=False)[0]
        latencies.append((time.perf_counter() - t0) * 1000.0)
        preds = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxys = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            for b, c in zip(xyxys, confs):
                preds.append({"xyxy": [float(v) for v in b], "conf": float(c)})
        records.append({"image": img_p.name, "gt_xyxy": gt_xyxy, "preds": preds})

    lat_summary = {
        "mean_ms": round(float(np.mean(latencies)), 2) if latencies else 0.0,
        "median_ms": round(float(np.median(latencies)), 2) if latencies else 0.0,
        "p95_ms": round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0,
    }
    return records, lat_summary


def train_and_evaluate_variant(
    variant: str,
    args: argparse.Namespace,
    env_info: dict[str, Any],
    ds_info: dict[str, Any],
) -> dict[str, Any]:
    import onnx
    import onnxruntime as ort
    import torch
    from ultralytics import YOLO

    if not env_info["cuda_available"] and not args.allow_cpu_train:
        raise RuntimeError(
            "No CUDA GPU detected. Refusing heavy YOLO11 training on CPU host! "
            "Run on Colab/Kaggle GPU or pass --dry-run to validate locally."
        )

    device = 0 if env_info["cuda_available"] else "cpu"
    batch = args.batch or env_info["recommended_batch_960"]
    hparams = build_training_hyperparams(args, batch=batch)

    run_dir = args.out_dir / variant
    run_dir.mkdir(parents=True, exist_ok=True)
    args.model_out_dir.mkdir(parents=True, exist_ok=True)

    if env_info["cuda_available"]:
        torch.cuda.reset_peak_memory_stats()

    model = YOLO(f"{variant}.pt")
    n_params = sum(p.numel() for p in model.model.parameters())

    t0 = time.perf_counter()
    train_res = model.train(
        **hparams,
        device=device,
        workers=args.workers,
        project=str(args.out_dir),
        name=variant,
        exist_ok=True,
        verbose=True,
    )
    train_sec = round(time.perf_counter() - t0, 2)
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024**2), 1)
        if env_info["cuda_available"]
        else 0.0
    )
    peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)

    best_pt = Path(train_res.save_dir) / "weights" / "best.pt"
    saved_pt = args.model_out_dir / f"{variant}_coral_gpu_best.pt"
    shutil.copy2(best_pt, saved_pt)

    best_model = YOLO(str(saved_pt))
    ds_root = Path(ds_info["dataset_root"])
    data_cfg = yaml.safe_load(args.data_yaml.read_text(encoding="utf-8"))

    # 1. Validation-only confidence threshold sweep
    val_records, _ = _collect_split_predictions_ultralytics(
        best_model,
        ds_root / data_cfg["val"],
        ds_root / str(data_cfg["val"]).replace("images", "labels"),
        args.imgsz,
    )
    val_sweep = sweep_validation_thresholds(val_records)
    selected_conf = float(val_sweep["selected_conf_threshold"])
    pr_paths = export_pr_curve(val_sweep["sweep"], run_dir, tag=f"{variant}_val")

    # 2. Held-out test evaluation (evaluated ONCE with Ultralytics val + fixed/val-selected conf)
    test_metrics_obj = best_model.val(
        data=str(args.data_yaml.resolve()),
        split="test",
        imgsz=args.imgsz,
        device=device,
        verbose=False,
    )
    test_records, _ = _collect_split_predictions_ultralytics(
        best_model,
        ds_root / data_cfg["test"],
        ds_root / str(data_cfg["test"]).replace("images", "labels"),
        args.imgsz,
    )
    test_sweep_check = sweep_validation_thresholds(
        test_records, thresholds=[0.25, selected_conf]
    )
    test_pr_paths = export_pr_curve(
        sweep_validation_thresholds(test_records)["sweep"], run_dir, tag=f"{variant}_test"
    )

    # Export worst FP/FN error slices on test at selected_conf
    per_img_errs = []
    for item in test_records:
        gts = [np.asarray(g, dtype=np.float32) for g in item["gt_xyxy"]]
        preds = [p for p in item["preds"] if p["conf"] >= selected_conf]
        matched = set()
        tp = fp = 0
        for pr in sorted(preds, key=lambda x: -x["conf"]):
            pbox = np.asarray(pr["xyxy"], dtype=np.float32)
            best_iou, best_gi = 0.0, -1
            for gi, g in enumerate(gts):
                if gi not in matched:
                    iou = _iou_xyxy(pbox, g)
                    if iou > best_iou:
                        best_iou, best_gi = iou, gi
            if best_iou >= 0.50 and best_gi >= 0:
                matched.add(best_gi)
                tp += 1
            else:
                fp += 1
        per_img_errs.append(
            {"image": item["image"], "gt": len(gts), "tp": tp, "fp": fp, "fn": len(gts) - len(matched)}
        )
    error_slices = {
        "conf_threshold": selected_conf,
        "worst_fn": sorted(per_img_errs, key=lambda x: -x["fn"])[:10],
        "worst_fp": sorted(per_img_errs, key=lambda x: -x["fp"])[:10],
    }
    (run_dir / "error_slices.json").write_text(json.dumps(error_slices, indent=2), encoding="utf-8")

    # 3. Export ONNX (opset=17) and verify CPU ONNX Runtime latency
    exported_onnx = Path(
        best_model.export(format="onnx", imgsz=args.imgsz, opset=17, simplify=False, dynamic=False)
    )
    saved_onnx = args.model_out_dir / f"{variant}_coral_gpu.onnx"
    shutil.move(str(exported_onnx), str(saved_onnx))
    onnx_model = onnx.load(str(saved_onnx))
    onnx.checker.check_model(onnx_model)
    onnx_sha = _sha256(saved_onnx)

    ort_sess = ort.InferenceSession(str(saved_onnx), providers=["CPUExecutionProvider"])
    dummy = np.zeros((1, 3, args.imgsz, args.imgsz), dtype=np.float32)
    in_name = ort_sess.get_inputs()[0].name
    cpu_lats = []
    for _ in range(10):
        t_inf = time.perf_counter()
        ort_sess.run(None, {in_name: dummy})
        cpu_lats.append((time.perf_counter() - t_inf) * 1000.0)

    map50 = round(float(test_metrics_obj.box.map50), 4)
    map50_95 = round(float(test_metrics_obj.box.map), 4)
    mp = round(float(test_metrics_obj.box.mp), 4)
    mr = round(float(test_metrics_obj.box.mr), 4)
    gate_passed = bool(
        map50 >= ACCEPTANCE_GATE["min_mAP50"] and mr >= ACCEPTANCE_GATE["min_recall"]
    )

    sidecar_meta = {
        "modelId": f"{variant}-coral-reefguard-v03",
        "revision": onnx_sha[:12],
        "license": "AGPL-3.0",
        "classes": ["hard_coral"],
        "imgsz": args.imgsz,
        "recommendedConfThreshold": selected_conf,
        "sha256": onnx_sha,
        "ptSha256": _sha256(saved_pt),
        "dataset": ds_info["data_yaml"],
        "metrics": {
            "precision": mp,
            "recall": mr,
            "mAP50": map50,
            "mAP50_95": map50_95,
        },
        "gatePassed": gate_passed,
        "gateCriteria": "mAP50 >= 0.45 AND Recall >= 0.45 on held-out site-disjoint test set",
        "category": (
            "Integrated — Custom Trained & Validated"
            if gate_passed
            else "Experimental / Research-Only (Gated — Not Live Integrated)"
        ),
    }
    saved_onnx.with_suffix(".json").write_text(json.dumps(sidecar_meta, indent=2), encoding="utf-8")

    return {
        "variant": variant,
        "parameters": int(n_params),
        "compute": env_info,
        "hyperparameters": hparams,
        "train_duration_sec": train_sec,
        "peak_gpu_vram_mb": peak_vram_mb,
        "peak_cpu_rss_mb": peak_rss_mb,
        "validation_threshold_sweep": val_sweep,
        "held_out_test_metrics_ultralytics": {
            "precision": mp,
            "recall": mr,
            "mAP50": map50,
            "mAP50_95": map50_95,
        },
        "held_out_test_at_conf": test_sweep_check["sweep"],
        "cpu_onnx_latency_ms": {
            "mean": round(float(np.mean(cpu_lats)), 2),
            "median": round(float(np.median(cpu_lats)), 2),
            "p95": round(float(np.percentile(cpu_lats, 95)), 2),
        },
        "pr_curves": {"val": pr_paths, "test": test_pr_paths},
        "baseline_comparison": {
            "baseline": BASELINE_METRICS,
            "delta_mAP50": round(map50 - BASELINE_METRICS["mAP50"], 4),
            "delta_recall": round(mr - BASELINE_METRICS["recall"], 4),
        },
        "sidecar_metadata": sidecar_meta,
    }


def run_dry_run(args: argparse.Namespace) -> dict[str, Any]:
    """Validate compute check, hyperparameters, and val-sweep/PR-curve pipeline locally on CPU."""
    env_info = inspect_compute_environment()
    hparams = build_training_hyperparams(args, batch=args.batch or env_info["recommended_batch_960"])

    # Synthetic validation threshold sweep test
    synth_val = [
        {
            "image": "synth_1.jpg",
            "gt_xyxy": [[10, 10, 100, 100], [200, 200, 300, 300]],
            "preds": [
                {"xyxy": [12, 12, 98, 98], "conf": 0.85},
                {"xyxy": [205, 205, 295, 295], "conf": 0.42},
                {"xyxy": [400, 400, 450, 450], "conf": 0.12},
            ],
        }
    ]
    sweep = sweep_validation_thresholds(synth_val)
    dry_dir = REPO_ROOT / "artifacts" / "v03" / "yolo11_coral" / "_dry_run_gpu_train"
    pr_paths = export_pr_curve(sweep["sweep"], dry_dir, tag="dry_run_val")
    assert Path(pr_paths["csv"]).is_file() and Path(pr_paths["png"]).is_file()
    shutil.rmtree(dry_dir, ignore_errors=True)

    ds_check = None
    if args.data_yaml.is_file():
        ds_check = verify_dataset_integrity(args.data_yaml)

    report = {
        "dry_run_passed": True,
        "compute_environment": env_info,
        "planned_variants": args.variants,
        "planned_hyperparameters": hparams,
        "dataset_check": ds_check,
        "synthetic_val_sweep_selected_conf": sweep["selected_conf_threshold"],
        "acceptance_gate": ACCEPTANCE_GATE,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="External-GPU YOLO11n/YOLO11s coral detection trainer.")
    parser.add_argument("--data-yaml", type=Path, default=DEFAULT_DATA_YAML)
    parser.add_argument("--variants", nargs="+", default=["yolo11n", "yolo11s"])
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--lr0", type=float, default=0.005)
    parser.add_argument("--lrf", type=float, default=0.01)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--model-out-dir", type=Path, default=DEFAULT_MODEL_OUT)
    parser.add_argument("--allow-cpu-train", action="store_true", help="Override CPU safety block (not recommended).")
    parser.add_argument("--dry-run", action="store_true", help="Validate config/sweep/dataset without training.")
    args = parser.parse_args()

    if args.dry_run:
        print(json.dumps(run_dry_run(args), indent=2))
        return

    env_info = inspect_compute_environment()
    ds_info = verify_dataset_integrity(args.data_yaml)
    results = {}
    for var in args.variants:
        results[var] = train_and_evaluate_variant(var, args, env_info, ds_info)

    summary_path = args.out_dir / "external_gpu_training_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
