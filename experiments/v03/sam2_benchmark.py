#!/usr/bin/env python3
"""Benchmark facebook/sam2.1-hiera-tiny on CPU and compare against SegFormer M3."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

os.environ["HF_HOME"] = str(REPO_ROOT / "models" / "hf-cache")
os.environ["HF_HUB_OFFLINE"] = "1"

from huggingface_hub import try_to_load_from_cache  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
import torch  # noqa: E402
from transformers import (  # noqa: E402
    AutoImageProcessor,
    AutoModelForImageClassification,
    Sam2Model,
    Sam2Processor,
    SegformerForSemanticSegmentation,
    SegformerImageProcessor,
)

SAM2_MODEL_ID = "facebook/sam2.1-hiera-tiny"
SAM2_REVISION = "de431c4043854a71d8101e17995dfe596bf101a5"
SAM2_LICENSE = "apache-2.0"

M3_MODEL_ID = "EPFL-ECEO/segformer-b2-finetuned-coralscapes-1024-1024"
M3_REVISION = "c4bf10da31d01e6d628da7febec9dc52f8c708e4"

M1_MODEL_ID = "NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1"
M1_REVISION = "678da240bd46d5a00d5d0f26cd5e4e129685ca71"


def _rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _render_sam2_overlay(rgb: Image.Image, binary_mask: np.ndarray) -> Image.Image:
    base = np.asarray(rgb.convert("RGB"), dtype=np.float32)
    overlay = base.copy()
    # Teal highlight on prompt-selected foreground mask
    tint = np.array([8.0, 180.0, 184.0], dtype=np.float32)
    overlay[binary_mask] = 0.45 * base[binary_mask] + 0.55 * tint
    return Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8), mode="RGB")


def _run_sam2_prompt(
    proc: Sam2Processor,
    model: Sam2Model,
    rgb: Image.Image,
    *,
    max_dim: int = 1024,
    norm_points: list[tuple[float, float, int]] | None = None,
    norm_box: tuple[float, float, float, float] | None = None,
) -> tuple[np.ndarray, float, float]:
    orig_w, orig_h = rgb.size
    resized = rgb
    if max(orig_w, orig_h) > max_dim:
        resized = rgb.copy()
        resized.thumbnail((max_dim, max_dim), Image.Resampling.BILINEAR)
    rw, rh = resized.size

    kwargs: dict[str, Any] = {"images": resized, "return_tensors": "pt"}
    if norm_points:
        kwargs["input_points"] = [[[[x * rw, y * rh] for x, y, _ in norm_points]]]
        kwargs["input_labels"] = [[[lbl for _, _, lbl in norm_points]]]
    if norm_box:
        bx, by, bw, bh = norm_box
        kwargs["input_boxes"] = [[[bx * rw, by * rh, (bx + bw) * rw, (by + bh) * rh]]]

    t0 = time.perf_counter()
    inputs = proc(**kwargs)
    with torch.inference_mode():
        outputs = model(**inputs)
    masks_list = proc.post_process_masks(
        outputs.pred_masks.cpu(), inputs["original_sizes"]
    )
    iou_scores = outputs.iou_scores[0, 0].cpu().numpy()
    best_idx = int(np.argmax(iou_scores))
    best_iou = float(iou_scores[best_idx])
    mask_small = masks_list[0][0, best_idx].numpy().astype(bool)

    if (rw, rh) != (orig_w, orig_h):
        mask_pil = Image.fromarray((mask_small.astype(np.uint8) * 255), mode="L")
        upsampled = mask_pil.resize((orig_w, orig_h), Image.Resampling.NEAREST)
        mask_full = np.asarray(upsampled, dtype=np.uint8) > 0
    else:
        mask_full = mask_small

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return mask_full, best_iou, elapsed_ms


def main() -> None:
    import os

    hf_home = REPO_ROOT / "models" / "hf-cache"
    os.environ["HF_HOME"] = str(hf_home)
    os.environ["HF_HUB_OFFLINE"] = "1"

    out_dir = REPO_ROOT / "artifacts" / "v03" / "sam2"
    out_dir.mkdir(parents=True, exist_ok=True)

    baseline_rss_mb = _rss_mb()

    # 1. Cold-start load SAM2.1 Hiera Tiny
    t_load_0 = time.perf_counter()
    sam2_proc = Sam2Processor.from_pretrained(
        SAM2_MODEL_ID,
        revision=SAM2_REVISION,
        local_files_only=True,
        trust_remote_code=False,
    )
    sam2_model = Sam2Model.from_pretrained(
        SAM2_MODEL_ID,
        revision=SAM2_REVISION,
        use_safetensors=True,
        local_files_only=True,
        trust_remote_code=False,
    ).eval()
    sam2_load_s = round(time.perf_counter() - t_load_0, 3)
    rss_after_sam2_load_mb = _rss_mb()

    weights_path = try_to_load_from_cache(
        repo_id=SAM2_MODEL_ID,
        filename="model.safetensors",
        revision=SAM2_REVISION,
    )
    weights_sha256 = _sha256(Path(weights_path)) if isinstance(weights_path, str) else None

    # 2. Load SegFormer M3 for comparison
    allowlist = json.loads(
        (
            REPO_ROOT
            / "backend"
            / "app"
            / "data"
            / "coralscapes_hard_coral_allowlist.json"
        ).read_text(encoding="utf-8")
    )
    hard_coral_ids = [int(x) for x in allowlist["hardCoralIds"]]

    t_m3_0 = time.perf_counter()
    m3_proc = SegformerImageProcessor.from_pretrained(
        M3_MODEL_ID, revision=M3_REVISION, local_files_only=True, trust_remote_code=False
    )
    m3_model = SegformerForSemanticSegmentation.from_pretrained(
        M3_MODEL_ID,
        revision=M3_REVISION,
        use_safetensors=True,
        local_files_only=True,
        trust_remote_code=False,
    ).eval()
    m3_load_s = round(time.perf_counter() - t_m3_0, 3)

    # Load M1 ViT as well to measure combined RSS of M1 + M3 + SAM2 resident
    AutoImageProcessor.from_pretrained(
        M1_MODEL_ID, revision=M1_REVISION, local_files_only=True, trust_remote_code=False
    )
    AutoModelForImageClassification.from_pretrained(
        M1_MODEL_ID,
        revision=M1_REVISION,
        use_safetensors=True,
        local_files_only=True,
        trust_remote_code=False,
    ).eval()
    rss_all_models_loaded_mb = _rss_mb()

    # 3. Benchmark on coralscapes_demo_site23.png
    site23_path = REPO_ROOT / "artifacts" / "samples" / "coralscapes_demo_site23.png"
    site23 = Image.open(site23_path).convert("RGB")
    w, h = site23.size

    # SegFormer M3 baseline on site23
    resized_m3 = site23.copy()
    resized_m3.thumbnail((1024, 1024), Image.Resampling.BILINEAR)
    t_m3_inf = time.perf_counter()
    m3_inputs = m3_proc(images=resized_m3, return_tensors="pt")
    with torch.inference_mode():
        m3_out = m3_model(**m3_inputs)
        m3_seg = m3_proc.post_process_semantic_segmentation(
            m3_out, target_sizes=[(h, w)]
        )[0].cpu().numpy()
    m3_elapsed_ms = round((time.perf_counter() - t_m3_inf) * 1000.0, 2)
    m3_hard_coral = np.isin(m3_seg, hard_coral_ids)

    # Pick a point inside the largest SegFormer hard-coral region as prompt
    ys, xs = np.nonzero(m3_hard_coral)
    if len(ys) > 0:
        pt_x = float(np.median(xs) / w)
        pt_y = float(np.median(ys) / h)
        # bounding box around central coral cluster (10th to 90th percentile)
        x0 = float(np.percentile(xs, 15) / w)
        y0 = float(np.percentile(ys, 15) / h)
        x1 = float(np.percentile(xs, 85) / w)
        y1 = float(np.percentile(ys, 85) / h)
        bbox = (x0, y0, max(0.05, x1 - x0), max(0.05, y1 - y0))
    else:
        pt_x, pt_y = 0.5, 0.5
        bbox = (0.25, 0.25, 0.5, 0.5)

    # Warmup SAM2 call (counts as cold-inference), then warm point, warm bbox, warm point+bbox
    mask_cold, iou_cold, ms_cold = _run_sam2_prompt(
        sam2_proc, sam2_model, site23, norm_points=[(pt_x, pt_y, 1)]
    )
    mask_pt, iou_pt, ms_pt = _run_sam2_prompt(
        sam2_proc, sam2_model, site23, norm_points=[(pt_x, pt_y, 1)]
    )
    mask_box, iou_box, ms_box = _run_sam2_prompt(
        sam2_proc, sam2_model, site23, norm_box=bbox
    )
    mask_both, iou_both, ms_both = _run_sam2_prompt(
        sam2_proc,
        sam2_model,
        site23,
        norm_points=[(pt_x, pt_y, 1)],
        norm_box=bbox,
    )

    # Save visual overlays
    _render_sam2_overlay(site23, mask_pt).save(out_dir / "sam2_site23_point_overlay.png")
    _render_sam2_overlay(site23, mask_box).save(out_dir / "sam2_site23_bbox_overlay.png")
    _render_sam2_overlay(site23, mask_both).save(out_dir / "sam2_site23_both_overlay.png")
    _render_sam2_overlay(site23, m3_hard_coral).save(out_dir / "segformer_site23_hard_coral.png")

    def _iou(a: np.ndarray, b: np.ndarray) -> float:
        inter = int(np.logical_and(a, b).sum())
        union = int(np.logical_or(a, b).sum())
        return round(inter / union, 4) if union > 0 else 0.0

    # 4. Benchmark on 2 D1 coral patches (center point + center bbox)
    d1_samples = [
        REPO_ROOT / "artifacts" / "samples" / "CORAL" / "FFS-B013_2019_15_1024.PNG",
        REPO_ROOT / "artifacts" / "samples" / "CORAL_BL" / "FFS-B012_2019_41_703.PNG",
    ]
    d1_results: list[dict[str, Any]] = []
    for spath in d1_samples:
        sim = Image.open(spath).convert("RGB")
        dmask, diou, dms = _run_sam2_prompt(
            sam2_proc,
            sam2_model,
            sim,
            norm_points=[(0.5, 0.5, 1)],
            norm_box=(0.15, 0.15, 0.7, 0.7),
        )
        _render_sam2_overlay(sim, dmask).save(out_dir / f"sam2_{spath.stem}_overlay.png")
        d1_results.append(
            {
                "sample": spath.name,
                "size": [sim.width, sim.height],
                "elapsed_ms": dms,
                "predicted_iou": round(diou, 4),
                "mask_pixels": int(dmask.sum()),
                "mask_fraction": round(float(dmask.mean()), 4),
            }
        )

    peak_rss_mb = _rss_mb()

    gate_pass = (
        weights_sha256 is not None
        and ms_pt < 30000.0
        and ms_box < 30000.0
        and peak_rss_mb < 4500.0
    )

    summary = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model_id": SAM2_MODEL_ID,
        "revision": SAM2_REVISION,
        "license": SAM2_LICENSE,
        "weights_format": "model.safetensors",
        "weights_sha256": weights_sha256,
        "trust_remote_code": False,
        "device": "cpu",
        "cold_start_load_s": sam2_load_s,
        "m3_segformer_load_s": m3_load_s,
        "memory_mb": {
            "baseline_rss_mb": baseline_rss_mb,
            "after_sam2_load_mb": rss_after_sam2_load_mb,
            "all_m1_m3_sam2_resident_mb": rss_all_models_loaded_mb,
            "peak_rss_mb": peak_rss_mb,
        },
        "site23_comparison": {
            "image": str(site23_path.relative_to(REPO_ROOT)),
            "dimensions": [w, h],
            "segformer_m3": {
                "model_id": M3_MODEL_ID,
                "elapsed_ms": m3_elapsed_ms,
                "hard_coral_pixels": int(m3_hard_coral.sum()),
                "hard_coral_fraction": round(float(m3_hard_coral.mean()), 4),
                "type": "multi-class semantic segmentation (40 Coralscapes classes, 13 hard-coral allowlisted)",
            },
            "sam2_point_cold": {
                "prompt": {"point": [round(pt_x, 4), round(pt_y, 4), 1]},
                "elapsed_ms": ms_cold,
                "predicted_iou": round(iou_cold, 4),
                "mask_pixels": int(mask_cold.sum()),
                "mask_fraction": round(float(mask_cold.mean()), 4),
            },
            "sam2_point_warm": {
                "prompt": {"point": [round(pt_x, 4), round(pt_y, 4), 1]},
                "elapsed_ms": ms_pt,
                "predicted_iou": round(iou_pt, 4),
                "mask_pixels": int(mask_pt.sum()),
                "mask_fraction": round(float(mask_pt.mean()), 4),
                "iou_vs_segformer_hard_coral": _iou(mask_pt, m3_hard_coral),
            },
            "sam2_bbox_warm": {
                "prompt": {"box": [round(v, 4) for v in bbox]},
                "elapsed_ms": ms_box,
                "predicted_iou": round(iou_box, 4),
                "mask_pixels": int(mask_box.sum()),
                "mask_fraction": round(float(mask_box.mean()), 4),
                "iou_vs_segformer_hard_coral": _iou(mask_box, m3_hard_coral),
            },
            "sam2_point_plus_bbox_warm": {
                "elapsed_ms": ms_both,
                "predicted_iou": round(iou_both, 4),
                "mask_pixels": int(mask_both.sum()),
                "mask_fraction": round(float(mask_both.mean()), 4),
                "iou_vs_segformer_hard_coral": _iou(mask_both, m3_hard_coral),
            },
        },
        "d1_samples": d1_results,
        "feasibility_gate": {
            "passed": gate_pass,
            "criteria": "safetensors + trust_remote_code=False + warm latency < 30s + peak RSS fits 7.5 GiB host budget alongside M1/M3",
            "disposition": "Integrated — Pretrained / Deterministic Pipeline (promptable binary foreground mask alongside SegFormer M3; requires manual hardCoralConfirmed=true)",
        },
    }

    out_path = out_dir / "sam2_benchmark.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
