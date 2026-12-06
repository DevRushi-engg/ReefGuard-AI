"""Phase 4 Bounded CPU YOLO11n Coral Detection Experiment (v0.3 R5).

Runs inside isolated `experiments/.venv-train` (Ultralytics AGPL-3.0) and exports
verified `.onnx` weights for `onnxruntime` evaluation.

Protocol:
1. Builds a sequence-grouped split (zero adjacent IMG_xxxx leakage across splits)
   from `datasets/v03/coral_lwptl`, collapsing 14 growth-form classes into 1
   general class `hard_coral` (nc=1) to test general coral colony localization.
2. Trains bounded CPU `YOLO11n` transfer learning (`imgsz=640`, `epochs=15`, `seed=42`).
3. Exports `best.pt` -> `.onnx`, records SHA-256 for both, evaluates held-out
   sequence-grouped test Precision, Recall, mAP50, mAP50-95, TP/FP/FN examples,
   and ONNX Runtime CPU latency.
4. Evaluates cross-domain generalization on `artifacts/samples/coralscapes_demo_site23.png`.
5. Writes `artifacts/v03/detection/yolo11_coral_eval.json` and visual TP/FP/FN overlay.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import resource
import shutil
import time

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image
import torch
from ultralytics import YOLO
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
LWPTL_DIR = REPO_ROOT / "datasets" / "v03" / "coral_lwptl"
GROUPED_DIR = REPO_ROOT / "datasets" / "v03" / "coral_lwptl_grouped_1cls"
MODEL_DIR = REPO_ROOT / "models" / "v03" / "detection"
OUT_DIR = REPO_ROOT / "artifacts" / "v03" / "detection"

SEED = 42
EPOCHS = 15
IMGSZ = 640
BATCH = 8


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_sequence_grouped_dataset() -> dict:
    if GROUPED_DIR.exists():
        shutil.rmtree(GROUPED_DIR)
    for sp in ("train", "val", "test"):
        (GROUPED_DIR / sp / "images").mkdir(parents=True, exist_ok=True)
        (GROUPED_DIR / sp / "labels").mkdir(parents=True, exist_ok=True)

    items = []
    for sp in ("train", "valid", "test"):
        for img_path in sorted((LWPTL_DIR / sp / "images").glob("*")):
            m = re.search(r"IMG_(\d+)", img_path.name)
            num = int(m.group(1)) if m else -1
            lbl_path = LWPTL_DIR / sp / "labels" / f"{img_path.stem}.txt"
            items.append((num, sp, img_path, lbl_path))
    items.sort(key=lambda x: x[0])

    # Cluster contiguous camera sequences (gap <= 15)
    clusters: list[list[tuple[int, str, Path, Path]]] = []
    cur = [items[0]]
    for it in items[1:]:
        if it[0] - cur[-1][0] <= 15:
            cur.append(it)
        else:
            clusters.append(cur)
            cur = [it]
    clusters.append(cur)

    # Deterministic cluster-disjoint assignment:
    # clusters 1 (50) + 8 (47) -> test (97 imgs)
    # cluster 9 (60) -> val (60 imgs)
    # remaining clusters -> train (437 imgs)
    test_clusters = {1, 8}
    val_clusters = {9}
    split_counts = {"train": {"images": 0, "boxes": 0}, "val": {"images": 0, "boxes": 0}, "test": {"images": 0, "boxes": 0}}
    cluster_assignments = []

    for cidx, cl in enumerate(clusters):
        target = "test" if cidx in test_clusters else ("val" if cidx in val_clusters else "train")
        cluster_assignments.append(
            {
                "cluster_id": cidx,
                "split": target,
                "num_images": len(cl),
                "img_range": [cl[0][0], cl[-1][0]],
            }
        )
        for num, _orig_sp, img_p, lbl_p in cl:
            dst_img = GROUPED_DIR / target / "images" / img_p.name
            dst_lbl = GROUPED_DIR / target / "labels" / f"{img_p.stem}.txt"
            shutil.copy2(img_p, dst_img)
            new_lines = []
            if lbl_p.is_file():
                for ln in lbl_p.read_text().splitlines():
                    parts = ln.strip().split()
                    if len(parts) == 5:
                        # Collapse all 14 coral growth-form classes to class 0: hard_coral
                        new_lines.append(f"0 {parts[1]} {parts[2]} {parts[3]} {parts[4]}")
            dst_lbl.write_text("\n".join(new_lines) + ("\n" if new_lines else ""))
            split_counts[target]["images"] += 1
            split_counts[target]["boxes"] += len(new_lines)

    yaml_obj = {
        "path": str(GROUPED_DIR.resolve()),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": 1,
        "names": ["hard_coral"],
    }
    (GROUPED_DIR / "data.yaml").write_text(yaml.safe_dump(yaml_obj, sort_keys=False))
    return {"splits": split_counts, "clusters": cluster_assignments}


def _iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def _onnx_predict_boxes(
    sess: ort.InferenceSession,
    img_path: Path,
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.45,
) -> tuple[list[dict], float]:
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        orig_w, orig_h = rgb.size
        resized = rgb.resize((IMGSZ, IMGSZ), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1)[None, ...] / 255.0
    in_name = sess.get_inputs()[0].name
    t0 = time.perf_counter()
    raw = sess.run(None, {in_name: arr})[0][0]  # (5, 8400) for nc=1
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # raw rows: cx, cy, w, h, conf
    scores = raw[4, :]
    keep = scores >= conf_thresh
    if not np.any(keep):
        return [], elapsed_ms

    cx = raw[0, keep] * (orig_w / IMGSZ)
    cy = raw[1, keep] * (orig_h / IMGSZ)
    bw = raw[2, keep] * (orig_w / IMGSZ)
    bh = raw[3, keep] * (orig_h / IMGSZ)
    sc = scores[keep]

    xywh_cv = [[float(cx[i] - bw[i] / 2), float(cy[i] - bh[i] / 2), float(bw[i]), float(bh[i])] for i in range(len(sc))]
    idxs = cv2.dnn.NMSBoxes(xywh_cv, sc.tolist(), conf_thresh, iou_thresh)
    boxes = []
    if len(idxs) > 0:
        for idx in np.array(idxs).flatten().tolist():
            x0 = max(0.0, float(cx[idx] - bw[idx] / 2))
            y0 = max(0.0, float(cy[idx] - bh[idx] / 2))
            x1 = min(float(orig_w), float(cx[idx] + bw[idx] / 2))
            y1 = min(float(orig_h), float(cy[idx] + bh[idx] / 2))
            if x1 > x0 and y1 > y0:
                boxes.append({"xyxy": [x0, y0, x1, y1], "conf": float(sc[idx])})
    return boxes, elapsed_ms


def evaluate_tp_fp_fn(sess: ort.InferenceSession, conf_thresh: float = 0.25) -> dict:
    test_imgs = sorted((GROUPED_DIR / "test" / "images").glob("*"))
    latencies = []
    total_tp = total_fp = total_fn = 0
    examples = []

    for img_p in test_imgs:
        with Image.open(img_p) as im:
            w, h = im.size
        lbl_p = GROUPED_DIR / "test" / "labels" / f"{img_p.stem}.txt"
        gt_boxes = []
        if lbl_p.is_file():
            for ln in lbl_p.read_text().splitlines():
                ps = ln.strip().split()
                if len(ps) == 5:
                    cx, cy, bw, bh = map(float, ps[1:])
                    gt_boxes.append(
                        np.array([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
                    )

        preds, ms = _onnx_predict_boxes(sess, img_p, conf_thresh=conf_thresh)
        latencies.append(ms)
        matched_gt = set()
        tp = fp = 0
        for pr in sorted(preds, key=lambda d: -d["conf"]):
            pbox = np.array(pr["xyxy"])
            best_iou = 0.0
            best_gi = -1
            for gi, gbox in enumerate(gt_boxes):
                if gi in matched_gt:
                    continue
                iou = _iou_xyxy(pbox, gbox)
                if iou > best_iou:
                    best_iou = iou
                    best_gi = gi
            if best_iou >= 0.50 and best_gi >= 0:
                matched_gt.add(best_gi)
                tp += 1
            else:
                fp += 1
        fn = len(gt_boxes) - len(matched_gt)
        total_tp += tp
        total_fp += fp
        total_fn += fn
        examples.append(
            {
                "image": img_p.name,
                "gt_count": len(gt_boxes),
                "pred_count": len(preds),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "max_conf": round(max((p["conf"] for p in preds), default=0.0), 4),
            }
        )

    # Save visual TP/FP/FN sample montage for first 4 test images
    sample_vis = []
    for img_p in test_imgs[:4]:
        vis = cv2.imread(str(img_p))
        lbl_p = GROUPED_DIR / "test" / "labels" / f"{img_p.stem}.txt"
        h, w = vis.shape[:2]
        if lbl_p.is_file():
            for ln in lbl_p.read_text().splitlines():
                ps = ln.strip().split()
                if len(ps) == 5:
                    cx, cy, bw, bh = map(float, ps[1:])
                    x0, y0 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
                    x1, y1 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
                    cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 220, 0), 2)
        preds, _ = _onnx_predict_boxes(sess, img_p, conf_thresh=conf_thresh)
        for pr in preds:
            x0, y0, x1, y1 = [int(v) for v in pr["xyxy"]]
            cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 140, 255), 2)
        sample_vis.append(vis)
    if sample_vis:
        grid = np.hstack(sample_vis)
        cv2.imwrite(str(OUT_DIR / "yolo11_test_tp_fp_fn_samples.png"), grid)

    prec = total_tp / max(1, total_tp + total_fp)
    rec = total_tp / max(1, total_tp + total_fn)
    return {
        "conf_threshold": conf_thresh,
        "iou_match_threshold": 0.50,
        "total_tp": total_tp,
        "total_fp": total_fp,
        "total_fn": total_fn,
        "precision_at_conf": round(prec, 4),
        "recall_at_conf": round(rec, 4),
        "onnx_cpu_latency_ms": {
            "mean": round(float(np.mean(latencies)), 2),
            "median": round(float(np.median(latencies)), 2),
            "p95": round(float(np.percentile(latencies, 95)), 2),
        },
        "best_tp_examples": sorted(examples, key=lambda x: -x["tp"])[:5],
        "worst_fn_examples": sorted(examples, key=lambda x: -x["fn"])[:5],
        "high_fp_examples": sorted(examples, key=lambda x: -x["fp"])[:5],
    }


def main() -> None:
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    split_meta = build_sequence_grouped_dataset()
    t_start = time.perf_counter()

    # Load pretrained YOLO11n base weights (isolated in experiments/.venv-train)
    base_pt = MODEL_DIR / "yolo11n_base.pt"
    model = YOLO(str(base_pt) if base_pt.is_file() else "yolo11n.pt")
    if not base_pt.is_file() and Path("yolo11n.pt").is_file():
        shutil.move("yolo11n.pt", base_pt)
        model = YOLO(str(base_pt))

    train_results = model.train(
        data=str(GROUPED_DIR / "data.yaml"),
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        device="cpu",
        workers=2,
        seed=SEED,
        deterministic=True,
        project=str(OUT_DIR / "runs"),
        name="yolo11n_coral_grouped",
        exist_ok=True,
        verbose=False,
    )
    train_sec = round(time.perf_counter() - t_start, 2)

    best_pt = Path(train_results.save_dir) / "weights" / "best.pt"
    deployed_pt = MODEL_DIR / "yolo11n_coral_grouped_best.pt"
    shutil.copy2(best_pt, deployed_pt)
    pt_sha = _sha256(deployed_pt)

    best_model = YOLO(str(deployed_pt))
    test_metrics = best_model.val(
        data=str(GROUPED_DIR / "data.yaml"),
        split="test",
        imgsz=IMGSZ,
        device="cpu",
        workers=2,
        verbose=False,
    )

    exported_onnx = Path(best_model.export(format="onnx", imgsz=IMGSZ, opset=17, simplify=False))
    final_onnx = MODEL_DIR / "yolo11n_coral_grouped.onnx"
    shutil.move(str(exported_onnx), str(final_onnx))
    onnx_sha = _sha256(final_onnx)

    sess = ort.InferenceSession(str(final_onnx), providers=["CPUExecutionProvider"])
    tp_fp_fn = evaluate_tp_fp_fn(sess, conf_thresh=0.25)

    # Cross-domain check on Coralscapes Red Sea reef scene
    demo_path = REPO_ROOT / "artifacts" / "samples" / "coralscapes_demo_site23.png"
    demo_boxes_25, demo_ms = _onnx_predict_boxes(sess, demo_path, conf_thresh=0.25)
    demo_boxes_10, _ = _onnx_predict_boxes(sess, demo_path, conf_thresh=0.10)

    map50 = round(float(test_metrics.box.map50), 4)
    map50_95 = round(float(test_metrics.box.map), 4)
    mp = round(float(test_metrics.box.mp), 4)
    mr = round(float(test_metrics.box.mr), 4)

    # Honest gate decision:
    # Require held-out sequence-grouped mAP50 >= 0.45, recall >= 0.45, and cross-domain demo boxes >= 1
    gate_passed = bool(map50 >= 0.45 and mr >= 0.45 and len(demo_boxes_25) >= 1)

    peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    summary = {
        "phase": "Phase 4 — YOLO11n Sequence-Grouped Coral Detection",
        "dataset": "LibreYOLO/coral-lwptl (collapsed 14 growth forms -> 1 class hard_coral)",
        "split_protocol": split_meta,
        "training": {
            "base_model": "yolo11n.pt (Ultralytics AGPL-3.0)",
            "epochs": EPOCHS,
            "imgsz": IMGSZ,
            "batch": BATCH,
            "seed": SEED,
            "train_duration_sec": train_sec,
            "peak_rss_mb": peak_rss_mb,
        },
        "weights": {
            "pt_path": str(deployed_pt.relative_to(REPO_ROOT)),
            "pt_sha256": pt_sha,
            "onnx_path": str(final_onnx.relative_to(REPO_ROOT)),
            "onnx_sha256": onnx_sha,
            "onnx_size_bytes": final_onnx.stat().st_size,
        },
        "held_out_test_metrics": {
            "precision": mp,
            "recall": mr,
            "mAP50": map50,
            "mAP50_95": map50_95,
        },
        "onnx_runtime_test_eval": tp_fp_fn,
        "cross_domain_coralscapes_demo": {
            "image": str(demo_path.relative_to(REPO_ROOT)),
            "boxes_conf_ge_0.25": len(demo_boxes_25),
            "boxes_conf_ge_0.10": len(demo_boxes_10),
            "sample_boxes_ge_0.25": demo_boxes_25[:5],
            "latency_ms": round(demo_ms, 2),
        },
        "feasibility_gate": {
            "passed": gate_passed,
            "enable_coral_detection": gate_passed,
            "category": (
                "Integrated — Custom Trained & Validated"
                if gate_passed
                else "Experimental / Research-Only (Gated — Not Live Integrated)"
            ),
            "criteria": "sequence-grouped mAP50 >= 0.45 AND recall >= 0.45 AND cross-domain demo boxes >= 1",
        },
    }
    out_json = OUT_DIR / "yolo11_coral_eval.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
