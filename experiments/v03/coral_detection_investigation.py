"""Baseline YOLO11n Coral Detection Diagnostic Investigation (M1 Part A).

Inspects existing baseline YOLO11n weights/eval artifacts, LibreYOLO/coral-lwptl
(original 14-class & sequence-grouped 1-class splits), cached EPFL-ECEO/coralscapes
domain differences, stretch-vs-letterbox preprocessing mismatch, underwater
lighting/haze statistics, and concrete FP/FN error modes.

Writes:
  - artifacts/v03/yolo11_coral/investigation_report.json
  - artifacts/v03/yolo11_coral/investigation_report.md

Run with:
  experiments/.venv-train/bin/python experiments/v03/coral_detection_investigation.py
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import glob
import io
import json
from pathlib import Path
import re
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
LWPTL_DIR = REPO_ROOT / "datasets" / "v03" / "coral_lwptl"
GROUPED_DIR = REPO_ROOT / "datasets" / "v03" / "coral_lwptl_grouped_1cls"
MODEL_DIR = REPO_ROOT / "models" / "v03" / "detection"
PREV_DET_OUT = REPO_ROOT / "artifacts" / "v03" / "detection"
OUT_DIR = REPO_ROOT / "artifacts" / "v03" / "yolo11_coral"
DEMO_IMG = REPO_ROOT / "artifacts" / "samples" / "coralscapes_demo_site23.png"

IMGSZ = 640
DEFAULT_CONF = 0.25
DEFAULT_IOU_NMS = 0.45
TP_IOU_THRESH = 0.50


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


def _letterbox_rgb(
    rgb: np.ndarray, imgsz: int = IMGSZ, pad_val: int = 114
) -> tuple[np.ndarray, float, int, int]:
    """Standard Ultralytics aspect-preserving LetterBox."""
    orig_h, orig_w = rgb.shape[:2]
    r = min(imgsz / orig_h, imgsz / orig_w)
    new_unpad_w = int(round(orig_w * r))
    new_unpad_h = int(round(orig_h * r))
    dw = (imgsz - new_unpad_w) / 2.0
    dh = (imgsz - new_unpad_h) / 2.0
    if (orig_w, orig_h) != (new_unpad_w, new_unpad_h):
        interp = cv2.INTER_AREA if r < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(rgb, (new_unpad_w, new_unpad_h), interpolation=interp)
    else:
        resized = rgb
    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(pad_val, pad_val, pad_val),
    )
    return padded, r, left, top


def _onnx_predict_xyxy(
    sess: ort.InferenceSession,
    rgb: np.ndarray,
    *,
    imgsz: int = IMGSZ,
    conf_thresh: float = DEFAULT_CONF,
    iou_thresh: float = DEFAULT_IOU_NMS,
    use_letterbox: bool = True,
) -> list[dict[str, Any]]:
    orig_h, orig_w = rgb.shape[:2]
    if use_letterbox:
        inp_img, r, pad_left, pad_top = _letterbox_rgb(rgb, imgsz=imgsz)
    else:
        inp_img = cv2.resize(rgb, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
        r, pad_left, pad_top = 1.0, 0, 0

    arr = inp_img.astype(np.float32).transpose(2, 0, 1)[None, ...] / 255.0
    in_name = sess.get_inputs()[0].name
    raw = sess.run(None, {in_name: arr})[0][0]  # (5, 8400) for nc=1
    scores = raw[4, :]
    keep = scores >= conf_thresh
    if not np.any(keep):
        return []

    cx = raw[0, keep]
    cy = raw[1, keep]
    bw = raw[2, keep]
    bh = raw[3, keep]
    sc = scores[keep]

    if use_letterbox:
        x0s = (cx - bw / 2.0 - pad_left) / r
        y0s = (cy - bh / 2.0 - pad_top) / r
        x1s = (cx + bw / 2.0 - pad_left) / r
        y1s = (cy + bh / 2.0 - pad_top) / r
    else:
        sx = orig_w / float(imgsz)
        sy = orig_h / float(imgsz)
        x0s = (cx - bw / 2.0) * sx
        y0s = (cy - bh / 2.0) * sy
        x1s = (cx + bw / 2.0) * sx
        y1s = (cy + bh / 2.0) * sy

    xywh_cv = [
        [float(x0s[i]), float(y0s[i]), float(x1s[i] - x0s[i]), float(y1s[i] - y0s[i])]
        for i in range(len(sc))
    ]
    idxs = cv2.dnn.NMSBoxes(xywh_cv, sc.tolist(), conf_thresh, iou_thresh)
    boxes: list[dict[str, Any]] = []
    if len(idxs) > 0:
        for idx in sorted(np.array(idxs).flatten().tolist(), key=lambda i: -float(sc[i])):
            x0 = max(0.0, float(x0s[idx]))
            y0 = max(0.0, float(y0s[idx]))
            x1 = min(float(orig_w), float(x1s[idx]))
            y1 = min(float(orig_h), float(y1s[idx]))
            if x1 > x0 and y1 > y0:
                boxes.append({"xyxy": [x0, y0, x1, y1], "conf": float(sc[idx])})
    return boxes


def _image_lighting_stats(rgb: np.ndarray) -> dict[str, float]:
    arr = rgb.astype(np.float32)
    r_mean, g_mean, b_mean = [float(arr[:, :, c].mean()) for c in range(3)]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    rms_contrast = float(gray.std())
    blue_green_red_ratio = float((g_mean + b_mean) / max(1e-3, 2.0 * r_mean))
    return {
        "r_mean": r_mean,
        "g_mean": g_mean,
        "b_mean": b_mean,
        "blue_green_red_ratio": blue_green_red_ratio,
        "sat_mean": float(hsv[:, :, 1].mean()),
        "val_mean": float(hsv[:, :, 2].mean()),
        "rms_contrast": rms_contrast,
        "laplacian_var": lap_var,
    }


def inspect_existing_artifacts() -> dict[str, Any]:
    eval_path = PREV_DET_OUT / "yolo11_coral_eval.json"
    results_csv = PREV_DET_OUT / "runs" / "yolo11n_coral_grouped" / "results.csv"
    audit_path = PREV_DET_OUT / "coral_detection_audit.json"
    meta_path = MODEL_DIR / "yolo11n_coral_grouped.json"

    out: dict[str, Any] = {
        "eval_json_exists": eval_path.is_file(),
        "results_csv_exists": results_csv.is_file(),
        "audit_json_exists": audit_path.is_file(),
        "model_meta_exists": meta_path.is_file(),
    }
    if eval_path.is_file():
        ej = json.loads(eval_path.read_text())
        out["baseline_test_metrics"] = ej.get("held_out_test_metrics")
        out["baseline_training"] = ej.get("training")
        out["baseline_split_counts"] = ej.get("split_protocol", {}).get("splits")
        out["baseline_gate"] = ej.get("feasibility_gate")
    if meta_path.is_file():
        out["model_metadata"] = json.loads(meta_path.read_text())
    if results_csv.is_file():
        rows = list(csv.DictReader(results_csv.open()))
        if rows:
            best_row = max(rows, key=lambda r: float(r["metrics/mAP50(B)"]))
            last_row = rows[-1]
            out["training_trajectory"] = {
                "total_epochs": len(rows),
                "best_val_epoch": int(best_row["epoch"]),
                "best_val_mAP50": round(float(best_row["metrics/mAP50(B)"]), 4),
                "best_val_recall": round(float(best_row["metrics/recall(B)"]), 4),
                "best_val_precision": round(float(best_row["metrics/precision(B)"]), 4),
                "final_epoch_train_box_loss": round(float(last_row["train/box_loss"]), 4),
                "final_epoch_val_box_loss": round(float(last_row["val/box_loss"]), 4),
                "still_improving_at_epoch_15": (
                    int(best_row["epoch"]) >= len(rows) - 2
                ),
            }
    return out


def analyze_lwptl_dataset_and_splits() -> dict[str, Any]:
    if not LWPTL_DIR.is_dir() or not GROUPED_DIR.is_dir():
        return {"available": False}

    data_yaml = yaml.safe_load((LWPTL_DIR / "data.yaml").read_text())
    orig_names: list[str] = data_yaml["names"]

    # Map stem -> original 14-class labels
    stem_to_orig_classes: dict[str, list[int]] = {}
    for orig_sp in ("train", "valid", "test"):
        for lbl_p in (LWPTL_DIR / orig_sp / "labels").glob("*.txt"):
            cids = []
            for ln in lbl_p.read_text().splitlines():
                ps = ln.strip().split()
                if len(ps) == 5:
                    cids.append(int(ps[0]))
            stem_to_orig_classes[lbl_p.stem] = cids

    split_diagnostics: dict[str, Any] = {}
    for sp in ("train", "val", "test"):
        img_paths = sorted((GROUPED_DIR / sp / "images").glob("*"))
        sizes = Counter()
        aspect_ratios = []
        boxes_per_img = []
        empty_label_imgs = 0
        norm_areas = []
        px_areas_640 = []
        box_aspect_ratios = []
        tiny_lt_16px = 0
        small_coco = 0
        medium_coco = 0
        large_coco = 0
        edge_touching = 0
        high_overlap_gt_pairs = 0
        orig_cls_counter = Counter()
        lighting_rows = []

        for img_p in img_paths:
            rgb = cv2.cvtColor(cv2.imread(str(img_p)), cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            sizes[f"{w}x{h}"] += 1
            aspect_ratios.append(w / max(1, h))
            lighting_rows.append(_image_lighting_stats(rgb))

            for cid in stem_to_orig_classes.get(img_p.stem, []):
                if 0 <= cid < len(orig_names):
                    orig_cls_counter[orig_names[cid]] += 1

            lbl_p = GROUPED_DIR / sp / "labels" / f"{img_p.stem}.txt"
            lines = (
                [ln.strip() for ln in lbl_p.read_text().splitlines() if ln.strip()]
                if lbl_p.is_file()
                else []
            )
            boxes_per_img.append(len(lines))
            if not lines:
                empty_label_imgs += 1

            img_boxes_xyxy = []
            for ln in lines:
                ps = ln.split()
                if len(ps) != 5:
                    continue
                cx, cy, bw, bh = map(float, ps[1:])
                area_frac = bw * bh
                area_px = (bw * IMGSZ) * (bh * IMGSZ)
                norm_areas.append(area_frac)
                px_areas_640.append(area_px)
                box_aspect_ratios.append(bw / max(1e-6, bh))

                if min(bw * IMGSZ, bh * IMGSZ) < 16.0:
                    tiny_lt_16px += 1
                if area_px < 32.0 * 32.0:
                    small_coco += 1
                elif area_px < 96.0 * 96.0:
                    medium_coco += 1
                else:
                    large_coco += 1

                x0, y0 = cx - bw / 2.0, cy - bh / 2.0
                x1, y1 = cx + bw / 2.0, cy + bh / 2.0
                if x0 <= 0.005 or y0 <= 0.005 or x1 >= 0.995 or y1 >= 0.995:
                    edge_touching += 1
                img_boxes_xyxy.append(np.array([x0, y0, x1, y1]))

            for i in range(len(img_boxes_xyxy)):
                for j in range(i + 1, len(img_boxes_xyxy)):
                    if _iou_xyxy(img_boxes_xyxy[i], img_boxes_xyxy[j]) >= 0.85:
                        high_overlap_gt_pairs += 1

        n_boxes = len(norm_areas)
        total_orig = max(1, sum(orig_cls_counter.values()))
        top_orig_shares = {
            k: round(v / total_orig, 4) for k, v in orig_cls_counter.most_common(6)
        }
        split_diagnostics[sp] = {
            "num_images": len(img_paths),
            "empty_label_images": empty_label_imgs,
            "num_boxes": n_boxes,
            "image_sizes": dict(sizes),
            "boxes_per_image": {
                "mean": round(float(np.mean(boxes_per_img)), 2) if boxes_per_img else 0.0,
                "median": round(float(np.median(boxes_per_img)), 2) if boxes_per_img else 0.0,
                "p90": round(float(np.percentile(boxes_per_img, 90)), 2) if boxes_per_img else 0.0,
                "max": int(max(boxes_per_img)) if boxes_per_img else 0,
                "crowded_ge_25_boxes_imgs": int(sum(1 for c in boxes_per_img if c >= 25)),
            },
            "box_area_640px": {
                "median_px2": round(float(np.median(px_areas_640)), 1) if px_areas_640 else 0.0,
                "p10_px2": round(float(np.percentile(px_areas_640, 10)), 1) if px_areas_640 else 0.0,
                "p90_px2": round(float(np.percentile(px_areas_640, 90)), 1) if px_areas_640 else 0.0,
                "coco_small_lt_1024_frac": round(small_coco / max(1, n_boxes), 4),
                "coco_medium_1024_to_9216_frac": round(medium_coco / max(1, n_boxes), 4),
                "coco_large_ge_9216_frac": round(large_coco / max(1, n_boxes), 4),
                "tiny_min_dim_lt_16px_count": tiny_lt_16px,
            },
            "box_aspect_ratio_w_over_h": {
                "p10": round(float(np.percentile(box_aspect_ratios, 10)), 2) if box_aspect_ratios else 0.0,
                "median": round(float(np.median(box_aspect_ratios)), 2) if box_aspect_ratios else 0.0,
                "p90": round(float(np.percentile(box_aspect_ratios, 90)), 2) if box_aspect_ratios else 0.0,
            },
            "edge_touching_boxes_frac": round(edge_touching / max(1, n_boxes), 4),
            "duplicate_gt_pairs_iou_ge_0.85": high_overlap_gt_pairs,
            "top_underlying_growth_form_shares": top_orig_shares,
            "lighting_stats_mean": {
                k: round(float(np.mean([r[k] for r in lighting_rows])), 2)
                for k in lighting_rows[0]
            }
            if lighting_rows
            else {},
        }

    return {
        "available": True,
        "source_dataset": "LibreYOLO/coral-lwptl",
        "splits": split_diagnostics,
    }


def analyze_coralscapes_domain_contrast(max_scenes: int = 40) -> dict[str, Any]:
    """Compare cached Coralscapes validation scenes vs coral_lwptl lighting & aspect ratio."""
    pqs = sorted(
        glob.glob(
            str(
                Path.home()
                / ".cache/huggingface/hub/datasets--EPFL-ECEO--coralscapes/snapshots/*/data/validation-*.parquet"
            )
        )
    )
    if not pqs:
        return {"cached_validation_available": False}
    import pandas as pd

    df = pd.read_parquet(pqs[0])
    sample_df = df.iloc[:: max(1, len(df) // max_scenes)].head(max_scenes)
    stats = []
    sizes = Counter()
    for _, row in sample_df.iterrows():
        img_b = row["image"]["bytes"] if isinstance(row["image"], dict) else row["image"]
        rgb = np.asarray(Image.open(io.BytesIO(img_b)).convert("RGB"))
        h, w = rgb.shape[:2]
        sizes[f"{w}x{h}"] += 1
        stats.append(_image_lighting_stats(rgb))
    return {
        "cached_validation_available": True,
        "sampled_scenes": len(stats),
        "image_sizes": dict(sizes),
        "native_aspect_ratio": "2:1 (2048x1024)",
        "lighting_stats_mean": {
            k: round(float(np.mean([r[k] for r in stats])), 2) for k in stats[0]
        },
    }


def analyze_preprocessing_mismatch(sess: ort.InferenceSession) -> dict[str, Any]:
    """Compare legacy stretch-resize vs Ultralytics letterbox on non-square Coralscapes demo."""
    if not DEMO_IMG.is_file():
        return {"demo_available": False}
    rgb = np.asarray(Image.open(DEMO_IMG).convert("RGB"))
    orig_h, orig_w = rgb.shape[:2]
    boxes_stretch = _onnx_predict_xyxy(sess, rgb, conf_thresh=0.25, use_letterbox=False)
    boxes_letter = _onnx_predict_xyxy(sess, rgb, conf_thresh=0.25, use_letterbox=True)
    boxes_stretch_10 = _onnx_predict_xyxy(sess, rgb, conf_thresh=0.10, use_letterbox=False)
    boxes_letter_10 = _onnx_predict_xyxy(sess, rgb, conf_thresh=0.10, use_letterbox=True)

    # Compute IoU overlap between stretch and letterbox detections at 0.25
    matched_ious = []
    for bl in boxes_letter:
        best = max((_iou_xyxy(np.array(bl["xyxy"]), np.array(bs["xyxy"])) for bs in boxes_stretch), default=0.0)
        matched_ious.append(round(best, 4))

    return {
        "demo_available": True,
        "image": str(DEMO_IMG.relative_to(REPO_ROOT)),
        "native_size_wh": [orig_w, orig_h],
        "aspect_distortion_factor_when_stretched_to_640x640": round((orig_w / orig_h), 2),
        "conf_0.25": {
            "stretch_resize_boxes": len(boxes_stretch),
            "letterbox_114_boxes": len(boxes_letter),
            "stretch_top_conf": round(max((b["conf"] for b in boxes_stretch), default=0.0), 4),
            "letterbox_top_conf": round(max((b["conf"] for b in boxes_letter), default=0.0), 4),
            "letterbox_to_stretch_best_ious": matched_ious,
        },
        "conf_0.10": {
            "stretch_resize_boxes": len(boxes_stretch_10),
            "letterbox_114_boxes": len(boxes_letter_10),
        },
        "finding": (
            "Both experiments/v03/yolo11_coral.py:150 and backend/app/services/coral_detection.py:233 "
            "stretch-resize non-square images to 640x640 (2.0x vertical stretch on 2048x1024 Coralscapes scenes), "
            "whereas Ultralytics training/val uses 114-padded aspect-preserving LetterBox."
        ),
    }


def analyze_onnx_error_modes(sess: ort.InferenceSession) -> dict[str, Any]:
    """Detailed FP/FN breakdown and val-only threshold sweep on sequence-grouped splits."""
    if not GROUPED_DIR.is_dir():
        return {"available": False}

    def _eval_split(split: str, conf_thresh: float) -> dict[str, Any]:
        imgs = sorted((GROUPED_DIR / split / "images").glob("*"))
        tp = fp = fn = 0
        fn_by_size = Counter()
        gt_by_size = Counter()
        fn_by_crowding = Counter()
        gt_by_crowding = Counter()
        fp_localization = 0  # 0.1 <= best_iou < 0.5
        fp_background = 0    # best_iou < 0.1
        per_image = []

        for img_p in imgs:
            rgb = cv2.cvtColor(cv2.imread(str(img_p)), cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            lbl_p = GROUPED_DIR / split / "labels" / f"{img_p.stem}.txt"
            gt_boxes = []
            gt_sizes = []
            if lbl_p.is_file():
                for ln in lbl_p.read_text().splitlines():
                    ps = ln.strip().split()
                    if len(ps) == 5:
                        cx, cy, bw, bh = map(float, ps[1:])
                        box = np.array([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
                        area_px = (bw * w) * (bh * h)
                        sb = "small_lt_1024" if area_px < 1024 else ("medium_1024_9216" if area_px < 9216 else "large_ge_9216")
                        gt_boxes.append(box)
                        gt_sizes.append(sb)
                        gt_by_size[sb] += 1

            crowd = "low_lt_10" if len(gt_boxes) < 10 else ("med_10_24" if len(gt_boxes) < 25 else "crowded_ge_25")
            gt_by_crowding[crowd] += len(gt_boxes)

            preds = _onnx_predict_xyxy(sess, rgb, conf_thresh=conf_thresh, use_letterbox=True)
            matched_gt = set()
            img_tp = img_fp = 0
            for pr in preds:
                pbox = np.array(pr["xyxy"])
                best_iou_unmatched = 0.0
                best_gi = -1
                best_iou_any = 0.0
                for gi, gbox in enumerate(gt_boxes):
                    iou = _iou_xyxy(pbox, gbox)
                    if iou > best_iou_any:
                        best_iou_any = iou
                    if gi not in matched_gt and iou > best_iou_unmatched:
                        best_iou_unmatched = iou
                        best_gi = gi
                if best_iou_unmatched >= TP_IOU_THRESH and best_gi >= 0:
                    matched_gt.add(best_gi)
                    tp += 1
                    img_tp += 1
                else:
                    fp += 1
                    img_fp += 1
                    if best_iou_any >= 0.10:
                        fp_localization += 1
                    else:
                        fp_background += 1

            for gi, sb in enumerate(gt_sizes):
                if gi not in matched_gt:
                    fn += 1
                    fn_by_size[sb] += 1
                    fn_by_crowding[crowd] += 1

            per_image.append(
                {
                    "image": img_p.name,
                    "gt_count": len(gt_boxes),
                    "pred_count": len(preds),
                    "tp": img_tp,
                    "fp": img_fp,
                    "fn": len(gt_boxes) - len(matched_gt),
                }
            )

        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        return {
            "conf_threshold": conf_thresh,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "fp_breakdown": {
                "localization_or_duplicate_iou_0.1_to_0.5": fp_localization,
                "background_false_positive_iou_lt_0.1": fp_background,
            },
            "recall_by_gt_size": {
                k: {
                    "gt_boxes": gt_by_size[k],
                    "missed_fn": fn_by_size[k],
                    "recall": round(1.0 - fn_by_size[k] / max(1, gt_by_size[k]), 4),
                }
                for k in ("small_lt_1024", "medium_1024_9216", "large_ge_9216")
            },
            "recall_by_crowding": {
                k: {
                    "gt_boxes": gt_by_crowding[k],
                    "missed_fn": fn_by_crowding[k],
                    "recall": round(1.0 - fn_by_crowding[k] / max(1, gt_by_crowding[k]), 4),
                }
                for k in ("low_lt_10", "med_10_24", "crowded_ge_25")
            },
            "worst_fn_images": sorted(per_image, key=lambda x: -x["fn"])[:5],
            "worst_fp_images": sorted(per_image, key=lambda x: -x["fp"])[:5],
        }

    val_sweep = []
    for c in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50):
        res = _eval_split("val", c)
        val_sweep.append(
            {
                "conf": c,
                "precision": res["precision"],
                "recall": res["recall"],
                "f1": res["f1"],
                "tp": res["tp"],
                "fp": res["fp"],
                "fn": res["fn"],
            }
        )
    best_val = max(val_sweep, key=lambda x: x["f1"])
    test_at_025 = _eval_split("test", 0.25)
    test_at_val_opt = _eval_split("test", best_val["conf"])
    return {
        "available": True,
        "val_conf_sweep": val_sweep,
        "val_best_f1_conf": best_val["conf"],
        "test_at_default_0.25": test_at_025,
        "test_at_val_selected_conf": test_at_val_opt,
    }


def _build_markdown(report: dict[str, Any]) -> str:
    lw = report.get("lwptl_dataset", {}).get("splits", {})
    err = report.get("onnx_error_analysis", {})
    t025 = err.get("test_at_default_0.25", {})
    pre = report.get("preprocessing_mismatch", {})
    lines = [
        "# Baseline YOLO11n Coral Detection Investigation Report",
        "",
        "## 1. Baseline Metrics & Training Trajectory",
        f"- Held-out sequence-grouped test metrics: `{report['existing_artifacts'].get('baseline_test_metrics')}`",
        f"- Training trajectory: `{report['existing_artifacts'].get('training_trajectory')}`",
        "- Acceptance gate: `mAP50 >= 0.45 && Recall >= 0.45` (NOT met; `enable_coral_detection` remains `False`).",
        "",
        "## 2. Root-Cause Diagnosis",
        "1. **Insufficient training budget & tiny dataset**: Only `437` training images (`3,299` boxes) from 7 sequence clusters trained for `15` epochs on CPU (`yolo11n`, `cos_lr=False`, `patience=100`). Validation mAP50 was still climbing at epochs 13–15 (`0.4551` at epoch 13).",
        "2. **Small & densely packed colonies at 640px**:",
    ]
    for sp in ("train", "val", "test"):
        if sp in lw:
            s = lw[sp]
            lines.append(
                f"   - `{sp}`: {s['num_images']} imgs, {s['num_boxes']} boxes "
                f"(mean {s['boxes_per_image']['mean']}/img, max {s['boxes_per_image']['max']}), "
                f"COCO small (`<32^2` px): {s['box_area_640px']['coco_small_lt_1024_frac']*100:.1f}%, "
                f"median area: {s['box_area_640px']['median_px2']} px^2"
            )
    lines.extend(
        [
            "3. **Crowded scenes & small-object recall collapse (Test ONNX @ 0.25)**:",
            f"   - Size recall: `{t025.get('recall_by_gt_size')}`",
            f"   - Crowding recall: `{t025.get('recall_by_crowding')}`",
            f"   - FP breakdown: `{t025.get('fp_breakdown')}`",
            "4. **Severe cross-split growth-form & lighting shift**: Test clusters (clusters 1 & 8) average ~23.7 boxes/img vs 7.5 in train, with shifted growth-form shares and underwater color cast.",
            "5. **Stretch-resize vs Ultralytics LetterBox mismatch**:",
            f"   - `{pre.get('finding', '')}`",
            f"   - Demo 2048x1024 @ conf=0.25: `{pre.get('conf_0.25')}`",
            "",
            "## 3. Concrete Remediation Plan",
            "- Convert `EPFL-ECEO/coralscapes` (`Apache-2.0`, 27/3/5 dive-site-disjoint splits, 2048x1024 scenes) hard-coral semantic masks into reviewed candidate YOLO boxes + negative/empty scenes + train-only SegFormer pseudo-labels.",
            "- Train `YOLO11n` and `YOLO11s` on external GPU with `imgsz=960` (preserving high-res small corals), `epochs=80`, `cos_lr=True`, `patience=20`, underwater HSV/scale/mosaic augmentations, and validation-only confidence threshold selection.",
            "- Standardize `114`-padded aspect-preserving LetterBox preprocessing across training, ONNX parity verification, and `CoralDetectorService._infer_sync`.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Investigate baseline YOLO11n coral detection performance.")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = MODEL_DIR / "yolo11n_coral_grouped.onnx"
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"]) if onnx_path.is_file() else None

    report: dict[str, Any] = {
        "existing_artifacts": inspect_existing_artifacts(),
        "lwptl_dataset": analyze_lwptl_dataset_and_splits(),
        "coralscapes_domain_sample": analyze_coralscapes_domain_contrast(),
        "preprocessing_mismatch": analyze_preprocessing_mismatch(sess) if sess else {"onnx_missing": True},
        "onnx_error_analysis": analyze_onnx_error_modes(sess) if sess else {"onnx_missing": True},
    }

    # Synthesize structured root causes
    report["root_causes_summary"] = [
        {
            "id": "RC-1",
            "factor": "Small training set & under-trained 15-epoch CPU schedule",
            "evidence": report["existing_artifacts"].get("training_trajectory"),
        },
        {
            "id": "RC-2",
            "factor": "High density of small coral boxes (<32x32 px at 640px) causing FN collapse in crowded test reefs",
            "evidence": report["onnx_error_analysis"].get("test_at_default_0.25", {}).get("recall_by_gt_size"),
        },
        {
            "id": "RC-3",
            "factor": "Sequence-grouped test cluster shift (23.7 boxes/img in test vs 7.5 in train, growth-form & lighting shift)",
            "evidence": {
                sp: report["lwptl_dataset"].get("splits", {}).get(sp, {}).get("top_underlying_growth_form_shares")
                for sp in ("train", "val", "test")
            },
        },
        {
            "id": "RC-4",
            "factor": "Pre-stretched 640x640 Roboflow inputs & legacy stretch-resize inference vs Ultralytics 114-LetterBox",
            "evidence": report["preprocessing_mismatch"],
        },
    ]

    json_path = args.out_dir / "investigation_report.json"
    md_path = args.out_dir / "investigation_report.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(_build_markdown(report), encoding="utf-8")
    print(f"Wrote {json_path} and {md_path}")


if __name__ == "__main__":
    main()
