#!/usr/bin/env python3
"""Evaluate OpenCV underwater preprocessing compatibility against M1 ViT on D1 20-patch set."""
from __future__ import annotations

import csv
import datetime as dt
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings  # noqa: E402
from app.schemas.preprocessing import PreprocessConfig  # noqa: E402
from app.services.preprocessing import apply_underwater_preprocessing  # noqa: E402
from app.services.vision import VisionClassifier  # noqa: E402


def _compute_metrics(y_true: list[str], y_pred: list[str]) -> dict[str, Any]:
    labels = ["CORAL", "CORAL_BL"]
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    acc = correct / len(y_true)
    per_class: dict[str, dict[str, float]] = {}
    f1s: list[float] = []
    for lbl in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p != lbl)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[lbl] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }
        f1s.append(f1)
    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(sum(f1s) / len(f1s), 4),
        "correct_count": correct,
        "total": len(y_true),
        "per_class": per_class,
    }


def main() -> None:
    manifest_path = REPO_ROOT / "artifacts" / "samples" / "manifest.csv"
    out_dir = REPO_ROOT / "artifacts" / "v03" / "preprocessing"
    out_dir.mkdir(parents=True, exist_ok=True)

    settings = Settings(
        hf_home=REPO_ROOT / "models" / "hf-cache",
        model_offline=True,
        skip_model_load=False,
        model_device="cpu",
    )
    classifier = VisionClassifier(settings)
    classifier.load()
    if not classifier.is_ready:
        raise RuntimeError(f"M1 VisionClassifier not ready: {classifier.error_code}")

    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    y_true: list[str] = []
    orig_preds: list[str] = []
    orig_probs: list[float] = []
    orig_images: list[tuple[dict[str, str], Image.Image]] = []

    for row in rows:
        img_path = REPO_ROOT / row["image_path"]
        im = Image.open(img_path).convert("RGB")
        res = classifier._predict_sync(im)
        y_true.append(row["expected_label"])
        orig_preds.append(res.raw_label)
        orig_probs.append(res.scores["CORAL_BL"])
        orig_images.append((row, im))

    orig_metrics = _compute_metrics(y_true, orig_preds)

    configs: dict[str, PreprocessConfig] = {
        "default_gray_world_clahe_bilateral": PreprocessConfig(),
        "shades_of_gray_clahe_bilateral": PreprocessConfig(white_balance="shades_of_gray"),
        "clahe_only_no_wb_no_denoise": PreprocessConfig(
            white_balance="none",
            clahe_enabled=True,
            contrast_alpha=1.0,
            denoise_method="none",
        ),
    }

    evaluations: dict[str, Any] = {}
    for cfg_name, cfg in configs.items():
        enh_preds: list[str] = []
        enh_probs: list[float] = []
        abs_deltas: list[float] = []
        flips: list[dict[str, Any]] = []

        for idx, (row, im) in enumerate(orig_images):
            enh_im = apply_underwater_preprocessing(im, cfg)
            if idx < 2 and cfg_name == "default_gray_world_clahe_bilateral":
                # Save visual side-by-side sample for inspection
                side = Image.new("RGB", (im.width * 2, im.height))
                side.paste(im, (0, 0))
                side.paste(enh_im, (im.width, 0))
                side.save(out_dir / f"compare_{row['sample_id']}.png", format="PNG")

            res = classifier._predict_sync(enh_im)
            enh_preds.append(res.raw_label)
            p_bl = res.scores["CORAL_BL"]
            enh_probs.append(p_bl)
            delta = abs(p_bl - orig_probs[idx])
            abs_deltas.append(delta)
            if res.raw_label != orig_preds[idx]:
                flips.append(
                    {
                        "sample_id": row["sample_id"],
                        "expected_label": row["expected_label"],
                        "orig_pred": orig_preds[idx],
                        "enh_pred": res.raw_label,
                        "orig_p_coral_bl": orig_probs[idx],
                        "enh_p_coral_bl": p_bl,
                        "abs_delta_p": round(delta, 6),
                    }
                )

        enh_metrics = _compute_metrics(y_true, enh_preds)
        mean_delta = float(np.mean(abs_deltas))
        max_delta = float(np.max(abs_deltas))
        acc_delta = round(enh_metrics["accuracy"] - orig_metrics["accuracy"], 4)
        f1_delta = round(enh_metrics["macro_f1"] - orig_metrics["macro_f1"], 4)
        passes_gate = (
            acc_delta >= 0.0
            and f1_delta >= 0.0
            and len(flips) <= 1
            and mean_delta <= 0.05
        )
        evaluations[cfg_name] = {
            "config": cfg.model_dump(mode="json", by_alias=True),
            "metrics": enh_metrics,
            "accuracy_delta": acc_delta,
            "macro_f1_delta": f1_delta,
            "flip_count": len(flips),
            "flip_rate": round(len(flips) / len(rows), 4),
            "flips": flips,
            "mean_abs_delta_p": round(mean_delta, 6),
            "max_abs_delta_p": round(max_delta, 6),
            "passes_classifier_distribution_gate": passes_gate,
        }

    default_eval = evaluations["default_gray_world_clahe_bilateral"]
    report = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model_id": settings.health_model_id,
        "model_revision": settings.health_model_revision,
        "dataset": "D1 20-patch Hawaiian Archipelago sample set (artifacts/samples/manifest.csv)",
        "sample_count": len(rows),
        "baseline_original_rgb": orig_metrics,
        "configs_evaluated": evaluations,
        "applied_to_classifier_decision": bool(
            default_eval["passes_classifier_distribution_gate"]
        ),
        "gate_rule": "accuracy_delta >= 0 and macro_f1_delta >= 0 and flip_count <= 1 and mean_abs_delta_p <= 0.05",
    }

    out_path = out_dir / "compat_results.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
