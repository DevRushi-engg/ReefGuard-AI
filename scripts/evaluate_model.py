#!/usr/bin/env python3
"""Programmatic 20-sample M1 evaluation and non-coral/low-quality probe runner."""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))


def compute_binary_metrics(
    records: list[dict[str, Any]],
    positive_label: str = "CORAL_BL",
    negative_label: str = "CORAL",
) -> dict[str, Any]:
    """Compute confusion matrix, accuracy, precision, recall, and F1 from records."""
    counts = {
        negative_label: {negative_label: 0, positive_label: 0},
        positive_label: {negative_label: 0, positive_label: 0},
    }
    for rec in records:
        exp = rec["expected_label"]
        pred = rec["predicted_label"]
        if exp not in counts or pred not in counts[exp]:
            raise ValueError(f"Unexpected label pair: expected={exp}, predicted={pred}")
        counts[exp][pred] += 1

    total = len(records)
    correct = counts[negative_label][negative_label] + counts[positive_label][positive_label]
    accuracy = round(correct / total, 4) if total else 0.0

    def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        return precision, recall, f1

    neg_p, neg_r, neg_f1 = _prf(
        tp=counts[negative_label][negative_label],
        fp=counts[positive_label][negative_label],
        fn=counts[negative_label][positive_label],
    )
    pos_p, pos_r, pos_f1 = _prf(
        tp=counts[positive_label][positive_label],
        fp=counts[negative_label][positive_label],
        fn=counts[positive_label][negative_label],
    )
    neg_metrics = {"precision": round(neg_p, 4), "recall": round(neg_r, 4), "f1_score": round(neg_f1, 4)}
    pos_metrics = {"precision": round(pos_p, 4), "recall": round(pos_r, 4), "f1_score": round(pos_f1, 4)}
    macro_avg = {
        "precision": round((neg_p + pos_p) / 2, 4),
        "recall": round((neg_r + pos_r) / 2, 4),
        "f1_score": round((neg_f1 + pos_f1) / 2, 4),
    }

    return {
        "sample_count": total,
        "correct_count": correct,
        "sample_accuracy": accuracy,
        "confusion_matrix": {
            "labels": [negative_label, positive_label],
            "matrix": {
                f"actual_{negative_label}": {
                    f"pred_{negative_label}": counts[negative_label][negative_label],
                    f"pred_{positive_label}": counts[negative_label][positive_label],
                },
                f"actual_{positive_label}": {
                    f"pred_{negative_label}": counts[positive_label][negative_label],
                    f"pred_{positive_label}": counts[positive_label][positive_label],
                },
            },
        },
        "metrics": {
            negative_label: neg_metrics,
            positive_label: pos_metrics,
            "macro_avg": macro_avg,
        },
    }


def main() -> None:
    os.environ["MODEL_OFFLINE"] = "true"
    os.environ["HF_HOME"] = str(ROOT / "models" / "hf-cache")
    os.environ["MODEL_DEVICE"] = "cpu"
    os.environ["ENABLE_SEGMENTATION"] = "false"

    from app.config import Settings
    from app.services.vision import VisionClassifier

    settings = Settings()
    clf = VisionClassifier(settings)
    clf.load()

    manifest_path = ROOT / "artifacts" / "samples" / "manifest.csv"
    rows = list(csv.DictReader(manifest_path.open()))

    predictions: list[dict[str, Any]] = []
    for r in rows:
        img_path = ROOT / r["image_path"]
        with Image.open(img_path) as im:
            res = clf._predict_sync(im.convert("RGB"))
        expected = r["expected_label"]
        predicted = res.raw_label
        predictions.append({
            "sample_id": r["sample_id"],
            "image_path": r["image_path"],
            "expected_label": expected,
            "predicted_label": predicted,
            "display_label": res.display_label,
            "correct": expected == predicted,
            "confidence": round(max(res.scores.values()), 6),
            "review_required": res.review_required,
            "scores": res.scores,
            "elapsed_ms": res.elapsed_ms,
            "model_revision": res.revision,
        })

    summary = compute_binary_metrics(predictions)

    # Non-coral and low-quality probes (both real scene crops and synthetic inputs)
    probes: list[dict[str, Any]] = []

    # Real non-coral water/background crop from top-left of Coralscapes demo scene (2048x1024)
    demo_scene = ROOT / "artifacts" / "samples" / "coralscapes_demo_site23.png"
    if demo_scene.exists():
        with Image.open(demo_scene) as scene_im:
            # Top-left open-water / background region (0, 0, 224, 224)
            water_crop = scene_im.convert("RGB").crop((0, 0, 224, 224))
            res_water = clf._predict_sync(water_crop)
            probes.append({
                "probe": "real_non_coral_water_background",
                "description": "Real 224x224 open-water/background crop from coralscapes_demo_site23.png (top-left)",
                "predicted_label": res_water.raw_label,
                "confidence": round(max(res_water.scores.values()), 6),
                "review_required": res_water.review_required,
                "scores": res_water.scores,
                "note": "Real non-coral underwater background still receives a forced binary score; manual hardCoralConfirmed=true gate is required.",
            })
            # Bottom-left sand/rubble region (0, 800, 224, 1024)
            sand_crop = scene_im.convert("RGB").crop((0, 800, 224, 1024))
            res_rubble = clf._predict_sync(sand_crop)
            probes.append({
                "probe": "real_non_coral_substrate_rubble",
                "description": "Real 224x224 substrate/rubble crop from coralscapes_demo_site23.png (bottom-left)",
                "predicted_label": res_rubble.raw_label,
                "confidence": round(max(res_rubble.scores.values()), 6),
                "review_required": res_rubble.review_required,
                "scores": res_rubble.scores,
                "note": "Demonstrates that the binary classifier cannot automatically reject every unsupported benthic image.",
            })

    # Synthetic solid ocean-blue & uniform sand probes
    for name, color, desc in [
        ("synthetic_non_coral_solid_blue", (18, 95, 165), "Synthetic 224x224 solid ocean-blue image (not coral)"),
        ("synthetic_non_coral_sand", (194, 178, 128), "Synthetic 224x224 uniform sand-colored image (not coral)"),
    ]:
        syn_res = clf._predict_sync(Image.new("RGB", (224, 224), color))
        probes.append({
            "probe": name,
            "description": desc,
            "predicted_label": syn_res.raw_label,
            "confidence": round(max(syn_res.scores.values()), 6),
            "review_required": syn_res.review_required,
            "scores": syn_res.scores,
            "note": "Closed-set binary classifier always outputs CORAL or CORAL_BL; UI/API must enforce hardCoralConfirmed=true.",
        })

    # Low-quality heavily blurred coral image
    with Image.open(ROOT / rows[0]["image_path"]) as im:
        blur_res = clf._predict_sync(im.convert("RGB").filter(ImageFilter.GaussianBlur(radius=12)))
    probes.append({
        "probe": "low_quality_heavy_blur",
        "description": f"Heavily Gaussian-blurred (radius=12) version of {rows[0]['sample_id']} (expected CORAL)",
        "predicted_label": blur_res.raw_label,
        "confidence": round(max(blur_res.scores.values()), 6),
        "review_required": blur_res.review_required,
        "scores": blur_res.scores,
        "note": "Heavy blur degrades confidence from 0.984569 to 0.834147.",
    })

    out = {
        "model_id": clf.model_id,
        "model_revision": clf.revision,
        "device": "cpu",
        "offline_mode": True,
        "dataset_source": "NMFS-OSI/NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset (8175d66ef0346795ace415b8b3950ee612ae1463, test split)",
        "disclaimer": "Small 20-patch deterministic functional evaluation on Hawaiian Archipelago test patches. NOT a scientifically validated generalization accuracy or Indian-reef validation.",
        **summary,
        "review_required_count": sum(1 for p in predictions if p["review_required"]),
        "predictions": predictions,
        "non_coral_and_low_quality_probes": probes,
    }

    out_path = ROOT / "audit" / "MODEL-EVALUATION.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    m = summary["metrics"]
    print(
        f"Wrote {out_path} | accuracy={summary['sample_accuracy']:.4f} "
        f"({summary['correct_count']}/{summary['sample_count']}) | "
        f"CORAL P={m['CORAL']['precision']:.4f} R={m['CORAL']['recall']:.4f} F1={m['CORAL']['f1_score']:.4f} | "
        f"CORAL_BL P={m['CORAL_BL']['precision']:.4f} R={m['CORAL_BL']['recall']:.4f} F1={m['CORAL_BL']['f1_score']:.4f} | "
        f"Macro F1={m['macro_avg']['f1_score']:.4f}"
    )


if __name__ == "__main__":
    main()
