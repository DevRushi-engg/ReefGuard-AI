"""YOLO11 ONNX Export & Numerical / Detection Parity Verification (M1 Part A).

Implements the canonical Ultralytics aspect-preserving 114-padded LetterBox
preprocessing and unpad/rescale back to [0, 1] normalized coordinates:
  r = min(imgsz / orig_h, imgsz / orig_w)
  new_unpad = (round(orig_w * r), round(orig_h * r))
  dw = (imgsz - new_unpad_w) / 2.0
  dh = (imgsz - new_unpad_h) / 2.0
  top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
  left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
  pad = (114, 114, 114), divide pixels by 255.0, NCHW float32.
  After NMS: subtract (left, top), divide by r, clip to [0, orig_w]/[0, orig_h],
  then normalize to [0, 1].

Verifies:
  1. Raw tensor numerical parity between PyTorch (.pt) and ONNX Runtime (.onnx)
     on identical LetterBox NCHW inputs.
  2. End-to-end detection parity (Ultralytics .predict() vs ONNX Runtime + NMS):
     box count, greedy IoU matching, max box coordinate diff, max confidence diff.
  3. Non-square aspect-ratio coverage (`2048x1024`, `640x480`, `640x640`, `224x224`)
     comparing legacy stretch-resize vs 114-LetterBox.
  4. CPU inference latency (mean, median, p95 ms) and writes
     `artifacts/v03/yolo11_coral/onnx_parity_report.json`.

Usage:
  # Full PyTorch vs ONNX parity (in experiments/.venv-train):
  experiments/.venv-train/bin/python experiments/v03/verify_yolo11_onnx_parity.py

  # Runtime .venv ONNX-only latency & preprocessing check (in .venv):
  .venv/bin/python experiments/v03/verify_yolo11_onnx_parity.py --onnx-only
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PT = REPO_ROOT / "models" / "v03" / "detection" / "yolo11n_coral_grouped_best.pt"
DEFAULT_ONNX = REPO_ROOT / "models" / "v03" / "detection" / "yolo11n_coral_grouped.onnx"
DEFAULT_DEMO = REPO_ROOT / "artifacts" / "samples" / "coralscapes_demo_site23.png"
DEFAULT_TEST_DIR = REPO_ROOT / "datasets" / "v03" / "coral_lwptl_grouped_1cls" / "test" / "images"
DEFAULT_OUT = REPO_ROOT / "artifacts" / "v03" / "yolo11_coral" / "onnx_parity_report.json"

DEFAULT_CONF = 0.25
DEFAULT_IOU_NMS = 0.45


def letterbox_rgb(
    rgb: np.ndarray, imgsz: int = 640, pad_value: tuple[int, int, int] = (114, 114, 114)
) -> tuple[np.ndarray, float, int, int]:
    """Exact Ultralytics aspect-preserving 114-padded LetterBox for RGB uint8 HWC arrays."""
    orig_h, orig_w = rgb.shape[:2]
    r = min(float(imgsz) / float(orig_h), float(imgsz) / float(orig_w))
    new_unpad_w = int(round(orig_w * r))
    new_unpad_h = int(round(orig_h * r))
    dw = (imgsz - new_unpad_w) / 2.0
    dh = (imgsz - new_unpad_h) / 2.0

    if (orig_w, orig_h) != (new_unpad_w, new_unpad_h):
        resized = cv2.resize(rgb, (new_unpad_w, new_unpad_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = rgb

    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=pad_value
    )
    return padded, r, left, top


def preprocess_letterbox_nchw(
    rgb: np.ndarray, imgsz: int = 640
) -> tuple[np.ndarray, float, int, int]:
    padded, r, pad_left, pad_top = letterbox_rgb(rgb, imgsz=imgsz)
    tensor = np.ascontiguousarray(padded.transpose(2, 0, 1), dtype=np.float32)[None, ...] / 255.0
    return tensor, r, pad_left, pad_top


def unpad_boxes_to_normalized(
    xyxy_letterbox: np.ndarray,
    *,
    orig_w: int,
    orig_h: int,
    r: float,
    pad_left: int,
    pad_top: int,
) -> np.ndarray:
    """Invert LetterBox padding/scaling, clip to image dims, and normalize to [0, 1]."""
    if len(xyxy_letterbox) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    out = xyxy_letterbox.astype(np.float32).copy()
    out[:, [0, 2]] = (out[:, [0, 2]] - float(pad_left)) / float(r)
    out[:, [1, 3]] = (out[:, [1, 3]] - float(pad_top)) / float(r)
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0.0, float(orig_w))
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0.0, float(orig_h))
    out[:, [0, 2]] /= float(orig_w)
    out[:, [1, 3]] /= float(orig_h)
    return out


def iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    x0 = max(float(a[0]), float(b[0]))
    y0 = max(float(a[1]), float(b[1]))
    x1 = min(float(a[2]), float(b[2]))
    y1 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def run_onnx_letterbox_predict(
    sess: ort.InferenceSession,
    rgb: np.ndarray,
    *,
    imgsz: int = 640,
    conf_thresh: float = DEFAULT_CONF,
    iou_thresh: float = DEFAULT_IOU_NMS,
) -> tuple[list[dict[str, Any]], float, np.ndarray]:
    orig_h, orig_w = rgb.shape[:2]
    arr, r, pad_left, pad_top = preprocess_letterbox_nchw(rgb, imgsz=imgsz)
    in_name = sess.get_inputs()[0].name

    t0 = time.perf_counter()
    raw = sess.run(None, {in_name: arr})[0][0]  # (4 + nc, num_anchors)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    cls_scores = raw[4:, :]
    best_cls = np.argmax(cls_scores, axis=0)
    best_conf = cls_scores[best_cls, np.arange(cls_scores.shape[1])]
    keep = best_conf >= conf_thresh
    if not np.any(keep):
        return [], elapsed_ms, raw

    cx = raw[0, keep]
    cy = raw[1, keep]
    bw = raw[2, keep]
    bh = raw[3, keep]
    sc = best_conf[keep]
    kc = best_cls[keep]

    x0_lb = cx - bw / 2.0
    y0_lb = cy - bh / 2.0
    x1_lb = cx + bw / 2.0
    y1_lb = cy + bh / 2.0
    xyxy_lb = np.stack([x0_lb, y0_lb, x1_lb, y1_lb], axis=1)
    norm_xyxy = unpad_boxes_to_normalized(
        xyxy_lb, orig_w=orig_w, orig_h=orig_h, r=r, pad_left=pad_left, pad_top=pad_top
    )

    xywh_px = [
        [
            float(norm_xyxy[i, 0] * orig_w),
            float(norm_xyxy[i, 1] * orig_h),
            float((norm_xyxy[i, 2] - norm_xyxy[i, 0]) * orig_w),
            float((norm_xyxy[i, 3] - norm_xyxy[i, 1]) * orig_h),
        ]
        for i in range(len(sc))
    ]
    idxs = cv2.dnn.NMSBoxes(xywh_px, sc.tolist(), conf_thresh, iou_thresh)
    boxes: list[dict[str, Any]] = []
    if len(idxs) > 0:
        for idx in sorted(np.array(idxs).flatten().tolist(), key=lambda i: -float(sc[i])):
            x0, y0, x1, y1 = [float(v) for v in norm_xyxy[idx]]
            if x1 > x0 and y1 > y0:
                boxes.append(
                    {
                        "xyxy_norm": [round(x0, 6), round(y0, 6), round(x1, 6), round(y1, 6)],
                        "conf": float(sc[idx]),
                        "cls": int(kc[idx]),
                    }
                )
    return boxes, elapsed_ms, raw


def _run_onnx_stretch_predict(
    sess: ort.InferenceSession,
    rgb: np.ndarray,
    *,
    imgsz: int = 640,
    conf_thresh: float = DEFAULT_CONF,
    iou_thresh: float = DEFAULT_IOU_NMS,
) -> list[dict[str, Any]]:
    """Legacy stretch-resize path (for diagnostic comparison only)."""
    orig_h, orig_w = rgb.shape[:2]
    resized = np.asarray(
        Image.fromarray(rgb).resize((imgsz, imgsz), Image.Resampling.BILINEAR), dtype=np.float32
    )
    arr = resized.transpose(2, 0, 1)[None, ...] / 255.0
    in_name = sess.get_inputs()[0].name
    raw = sess.run(None, {in_name: arr})[0][0]
    cls_scores = raw[4:, :]
    best_cls = np.argmax(cls_scores, axis=0)
    best_conf = cls_scores[best_cls, np.arange(cls_scores.shape[1])]
    keep = best_conf >= conf_thresh
    if not np.any(keep):
        return []
    cx = raw[0, keep] / float(imgsz)
    cy = raw[1, keep] / float(imgsz)
    bw = raw[2, keep] / float(imgsz)
    bh = raw[3, keep] / float(imgsz)
    sc = best_conf[keep]
    xywh_px = [
        [
            float((cx[i] - bw[i] / 2) * orig_w),
            float((cy[i] - bh[i] / 2) * orig_h),
            float(bw[i] * orig_w),
            float(bh[i] * orig_h),
        ]
        for i in range(len(sc))
    ]
    idxs = cv2.dnn.NMSBoxes(xywh_px, sc.tolist(), conf_thresh, iou_thresh)
    out = []
    if len(idxs) > 0:
        for idx in sorted(np.array(idxs).flatten().tolist(), key=lambda i: -float(sc[i])):
            x0 = max(0.0, float(cx[idx] - bw[idx] / 2))
            y0 = max(0.0, float(cy[idx] - bh[idx] / 2))
            x1 = min(1.0, float(cx[idx] + bw[idx] / 2))
            y1 = min(1.0, float(cy[idx] + bh[idx] / 2))
            if x1 > x0 and y1 > y0:
                out.append({"xyxy_norm": [x0, y0, x1, y1], "conf": float(sc[idx])})
    return out


def _build_test_samples() -> list[tuple[str, np.ndarray]]:
    samples: list[tuple[str, np.ndarray]] = []
    if DEFAULT_DEMO.is_file():
        demo_rgb = np.asarray(Image.open(DEFAULT_DEMO).convert("RGB"))
        samples.append(("coralscapes_demo_site23_2048x1024", demo_rgb))
        # Deterministic 640x480 non-square crop from the real Coralscapes reef scene
        h, w = demo_rgb.shape[:2]
        crop_640x480 = cv2.resize(
            demo_rgb[h // 4 : h // 4 + 600, w // 4 : w // 4 + 800],
            (640, 480),
            interpolation=cv2.INTER_AREA,
        )
        samples.append(("coralscapes_crop_640x480", crop_640x480))

    if DEFAULT_TEST_DIR.is_dir():
        for p in sorted(DEFAULT_TEST_DIR.glob("*"))[:3]:
            rgb = np.asarray(Image.open(p).convert("RGB"))
            samples.append((f"lwptl_test_{p.stem[:18]}", rgb))

    coral_dir = REPO_ROOT / "artifacts" / "samples" / "CORAL"
    if coral_dir.is_dir():
        for p in sorted(coral_dir.glob("*.PNG"))[:1]:
            rgb = np.asarray(Image.open(p).convert("RGB"))
            samples.append((f"sample_224x224_{p.stem[:18]}", rgb))
    return samples


def verify_parity(
    *,
    pt_path: Path | None,
    onnx_path: Path,
    imgsz: int,
    conf_thresh: float,
    iou_thresh: float,
    onnx_only: bool,
) -> dict[str, Any]:
    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX weights not found: {onnx_path}")

    onnx_sha = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    pt_model = None
    pt_sha = None
    if not onnx_only and pt_path is not None and pt_path.is_file():
        import torch
        from ultralytics import YOLO

        torch.set_num_threads(4)
        pt_sha = hashlib.sha256(pt_path.read_bytes()).hexdigest()
        pt_model = YOLO(str(pt_path))

    samples = _build_test_samples()
    per_sample: list[dict[str, Any]] = []
    all_latencies_ms: list[float] = []
    max_raw_box_px_diff = 0.0
    max_raw_conf_diff = 0.0
    max_conf_diff = 0.0
    min_matched_iou = 1.0
    all_matched_ious: list[float] = []
    box_count_mismatches = 0

    for name, rgb in samples:
        orig_h, orig_w = rgb.shape[:2]
        # Warmup + 3 timed ONNX runs for stable CPU latency
        for _ in range(1):
            run_onnx_letterbox_predict(sess, rgb, imgsz=imgsz, conf_thresh=conf_thresh, iou_thresh=iou_thresh)
        lats = []
        onnx_boxes = []
        raw_onnx = None
        for _ in range(3):
            onnx_boxes, ms, raw_onnx = run_onnx_letterbox_predict(
                sess, rgb, imgsz=imgsz, conf_thresh=conf_thresh, iou_thresh=iou_thresh
            )
            lats.append(ms)
        all_latencies_ms.extend(lats)

        stretch_boxes = _run_onnx_stretch_predict(
            sess, rgb, imgsz=imgsz, conf_thresh=conf_thresh, iou_thresh=iou_thresh
        )

        rec: dict[str, Any] = {
            "sample": name,
            "shape_wh": [orig_w, orig_h],
            "onnx_letterbox_boxes": len(onnx_boxes),
            "onnx_stretch_boxes": len(stretch_boxes),
            "onnx_cpu_latency_ms_mean": round(float(np.mean(lats)), 2),
            "sample_boxes_norm": onnx_boxes[:5],
        }

        if pt_model is not None:
            import torch

            # 1. Raw tensor parity on exact same square LetterBox (1, 3, imgsz, imgsz) tensor
            arr_nchw, _, _, _ = preprocess_letterbox_nchw(rgb, imgsz=imgsz)
            with torch.no_grad():
                pt_raw = pt_model.model(torch.from_numpy(arr_nchw))[0].cpu().numpy()[0]
            raw_box_diff = float(np.max(np.abs(pt_raw[:4, :] - raw_onnx[:4, :])))
            raw_conf_diff = float(np.max(np.abs(pt_raw[4:, :] - raw_onnx[4:, :])))
            max_raw_box_px_diff = max(max_raw_box_px_diff, raw_box_diff)
            max_raw_conf_diff = max(max_raw_conf_diff, raw_conf_diff)

            # 2. Ultralytics predict(rect=False) vs ONNX LetterBox + NMS end-to-end box parity
            #    rect=False matches static square (1, 3, imgsz, imgsz) ONNX input padding.
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            res = pt_model.predict(
                source=bgr,
                imgsz=imgsz,
                conf=conf_thresh,
                iou=iou_thresh,
                rect=False,
                device="cpu",
                verbose=False,
            )[0]
            pt_boxes = []
            if res.boxes is not None and len(res.boxes) > 0:
                xyxyn = res.boxes.xyxyn.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                for b, c in zip(xyxyn, confs):
                    pt_boxes.append({"xyxy_norm": [float(v) for v in b], "conf": float(c)})

            if len(pt_boxes) != len(onnx_boxes):
                box_count_mismatches += 1

            matched_ious = []
            conf_diffs = []
            used_onnx = set()
            for pb in pt_boxes:
                best_iou, best_j = 0.0, -1
                for j, ob in enumerate(onnx_boxes):
                    if j in used_onnx:
                        continue
                    iou = iou_xyxy(np.array(pb["xyxy_norm"]), np.array(ob["xyxy_norm"]))
                    if iou > best_iou:
                        best_iou, best_j = iou, j
                if best_j >= 0:
                    used_onnx.add(best_j)
                    matched_ious.append(best_iou)
                    cd = abs(pb["conf"] - onnx_boxes[best_j]["conf"])
                    conf_diffs.append(cd)
                    max_conf_diff = max(max_conf_diff, cd)
                    min_matched_iou = min(min_matched_iou, best_iou)
                    all_matched_ious.append(best_iou)

            rec["pytorch_predict_boxes"] = len(pt_boxes)
            rec["raw_box_px_max_abs_diff"] = round(raw_box_diff, 7)
            rec["raw_conf_max_abs_diff"] = round(raw_conf_diff, 7)
            rec["matched_boxes"] = len(matched_ious)
            rec["mean_matched_iou"] = round(float(np.mean(matched_ious)), 6) if matched_ious else None
            rec["min_matched_iou"] = round(float(min(matched_ious)), 6) if matched_ious else None
            rec["max_conf_diff"] = round(float(max(conf_diffs)), 6) if conf_diffs else 0.0

        per_sample.append(rec)

    parity_ok = True
    if pt_model is not None:
        parity_ok = bool(
            box_count_mismatches == 0
            and max_raw_box_px_diff < 5e-3
            and max_raw_conf_diff < 1e-4
            and max_conf_diff < 1e-4
            and (not all_matched_ious or min_matched_iou >= 0.99)
        )

    return {
        "mode": "onnx_only" if pt_model is None else "pytorch_vs_onnx_full_parity",
        "imgsz": imgsz,
        "conf_threshold": conf_thresh,
        "iou_nms_threshold": iou_thresh,
        "weights": {
            "onnx_path": str(onnx_path.relative_to(REPO_ROOT)) if onnx_path.is_relative_to(REPO_ROOT) else str(onnx_path),
            "onnx_sha256": onnx_sha,
            "pt_path": str(pt_path.relative_to(REPO_ROOT)) if (pt_path and pt_path.is_relative_to(REPO_ROOT)) else (str(pt_path) if pt_path else None),
            "pt_sha256": pt_sha,
        },
        "summary": {
            "samples_tested": len(per_sample),
            "box_count_mismatches": box_count_mismatches if pt_model is not None else None,
            "parity_passed": parity_ok,
            "raw_box_px_max_abs_diff": round(max_raw_box_px_diff, 7) if pt_model is not None else None,
            "raw_conf_max_abs_diff": round(max_raw_conf_diff, 7) if pt_model is not None else None,
            "max_conf_diff": round(max_conf_diff, 6) if pt_model is not None else None,
            "min_matched_box_iou": round(min_matched_iou, 6) if all_matched_ious else None,
            "mean_matched_box_iou": round(float(np.mean(all_matched_ious)), 6) if all_matched_ious else None,
            "cpu_onnx_latency_ms": {
                "mean": round(float(np.mean(all_latencies_ms)), 2) if all_latencies_ms else 0.0,
                "median": round(float(np.median(all_latencies_ms)), 2) if all_latencies_ms else 0.0,
                "p95": round(float(np.percentile(all_latencies_ms, 95)), 2) if all_latencies_ms else 0.0,
            },
        },
        "per_sample": per_sample,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify YOLO11 PyTorch vs ONNX LetterBox parity.")
    parser.add_argument("--pt-path", type=Path, default=DEFAULT_PT)
    parser.add_argument("--onnx-path", type=Path, default=DEFAULT_ONNX)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF)
    parser.add_argument("--iou", type=float, default=DEFAULT_IOU_NMS)
    parser.add_argument("--onnx-only", action="store_true", help="Skip PyTorch comparison (for runtime .venv).")
    parser.add_argument("--export-from-pt", action="store_true", help="Export ONNX opset=17 from --pt-path before verifying.")
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    if args.export_from_pt:
        from ultralytics import YOLO

        model = YOLO(str(args.pt_path))
        exported = Path(model.export(format="onnx", imgsz=args.imgsz, opset=17, simplify=False, dynamic=False))
        args.onnx_path.parent.mkdir(parents=True, exist_ok=True)
        exported.replace(args.onnx_path)

    report = verify_parity(
        pt_path=args.pt_path,
        onnx_path=args.onnx_path,
        imgsz=args.imgsz,
        conf_thresh=args.conf,
        iou_thresh=args.iou,
        onnx_only=args.onnx_only,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    if not report["summary"]["parity_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
