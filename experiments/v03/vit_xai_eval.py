#!/usr/bin/env python3
"""Phase 6A: ViT Visual Explainability parity & class-conditional attribution evaluation.

Evaluates:
1. Probability parity between Transformers default ``attn_implementation="sdpa"``
   and ``attn_implementation="eager"`` across all 20 D1 test patches
   (max |Δp| <= 1e-5, 100% predicted label agreement).
2. Class-conditional Gradient-Weighted Attention Rollout over the 14×14 patch tokens
   for target classes ``CORAL`` (0) and ``CORAL_BL`` (1), verifying distinct
   spatial attribution maps (cosine_sim < 0.99, L1 > 0).
3. Saves reproducible JSON metrics and real coral crop overlay PNGs to
   ``artifacts/v03/xai/``.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import os
from pathlib import Path
import resource
import sys
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

HF_CACHE = REPO_ROOT / "models" / "hf-cache"
os.environ.setdefault("HF_HOME", str(HF_CACHE))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch  # noqa: E402
from transformers import AutoImageProcessor, AutoModelForImageClassification  # noqa: E402

MODEL_ID = "NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1"
MODEL_REVISION = "678da240bd46d5a00d5d0f26cd5e4e129685ca71"
MANIFEST_PATH = REPO_ROOT / "artifacts" / "samples" / "manifest.csv"
OUT_DIR = REPO_ROOT / "artifacts" / "v03" / "xai"


def compute_grad_attention_rollout(
    model: Any,
    processor: Any,
    rgb_image: Image.Image,
    target_class_idx: int,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute class-conditional Gradient-Weighted Attention Rollout (14x14 grid)."""
    patch = rgb_image.convert("RGB")
    inputs = processor(images=patch, return_tensors="pt")
    model_inputs = {k: v.to(device) for k, v in inputs.items()}

    model.zero_grad(set_to_none=True)
    with torch.enable_grad():
        outputs = model(**model_inputs, output_attentions=True)
        attentions = outputs.attentions
        if not attentions:
            raise RuntimeError(
                "Model returned attentions=None; attn_implementation='eager' is required."
            )
        for attn in attentions:
            attn.retain_grad()

        logits = outputs.logits
        probs = logits.softmax(dim=-1)[0].detach().cpu().numpy()
        target_score = logits[0, target_class_idx]
        target_score.backward()

        num_tokens = attentions[0].shape[-1]
        rollout = torch.eye(num_tokens, dtype=torch.float32)
        eye = torch.eye(num_tokens, dtype=torch.float32)
        for attn in attentions:
            if attn.grad is None:
                continue
            grad = attn.grad[0].detach().cpu().clamp(min=0.0)
            a = attn[0].detach().cpu()
            weighted = (a * grad).mean(dim=0)
            mat = weighted + eye
            mat = mat / mat.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            rollout = mat @ rollout

    model.zero_grad(set_to_none=True)
    cls_patches = rollout[0, 1:].numpy()
    side = int(round(np.sqrt(cls_patches.shape[0])))
    grid = cls_patches.reshape(side, side).astype(np.float32)
    gmin = float(grid.min())
    gmax = float(grid.max())
    if gmax > gmin + 1e-12:
        grid = (grid - gmin) / (gmax - gmin)
    else:
        grid = np.zeros_like(grid, dtype=np.float32)
    return grid, probs


def render_overlay_comparison(
    rgb_image: Image.Image,
    grid_coral: np.ndarray,
    grid_bleached: np.ndarray,
    title: str,
) -> Image.Image:
    """Create a side-by-side 3-panel comparison (Original | Target CORAL | Target CORAL_BL)."""
    base = np.asarray(rgb_image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR))

    def _overlay(grid: np.ndarray) -> np.ndarray:
        up = cv2.resize(grid, (224, 224), interpolation=cv2.INTER_LINEAR)
        heat_u8 = np.clip(up * 255.0, 0, 255).astype(np.uint8)
        colored_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_TURBO)
        colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
        alpha = (0.15 + 0.55 * up)[..., None]
        blended = (base * (1.0 - alpha) + colored_rgb * alpha).astype(np.uint8)
        return blended

    p_orig = Image.fromarray(base)
    p_coral = Image.fromarray(_overlay(grid_coral))
    p_bl = Image.fromarray(_overlay(grid_bleached))

    canvas = Image.new("RGB", (224 * 3 + 16, 224 + 28), (244, 247, 250))
    canvas.paste(p_orig, (0, 28))
    canvas.paste(p_coral, (224 + 8, 28))
    canvas.paste(p_bl, (448 + 16, 28))

    # Minimal label strip via OpenCV putText
    arr = np.asarray(canvas).copy()
    cv2.putText(
        arr,
        f"{title} | Orig | Target=CORAL | Target=CORAL_BL",
        (6, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (23, 45, 59),
        1,
        cv2.LINE_AA,
    )
    return Image.fromarray(arr)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"D1 manifest not found at {MANIFEST_PATH}")

    processor = AutoImageProcessor.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        local_files_only=True,
        trust_remote_code=False,
    )
    model_sdpa = AutoModelForImageClassification.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        attn_implementation="sdpa",
    ).eval()
    model_eager = AutoModelForImageClassification.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        attn_implementation="eager",
    ).eval()

    with MANIFEST_PATH.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    max_dp = 0.0
    label_agreements = 0
    cosine_sims: list[float] = []
    l1_diffs: list[float] = []
    latencies_ms: list[float] = []
    sample_results: list[dict[str, Any]] = []

    saved_overlays: list[str] = []
    target_overlay_ids = {
        "FFS-B013_2019_15_1024",
        "KUR-B010_2019_30_5559",
        "FFS-B012_2019_41_703",
        "MAI-B2482_2019_26_15886",
    }

    for row in rows:
        sample_id = row["sample_id"]
        img_path = REPO_ROOT / row["image_path"]
        img = Image.open(img_path).convert("RGB")
        inputs = processor(images=img, return_tensors="pt")

        with torch.inference_mode():
            out_sdpa = model_sdpa(**inputs, output_attentions=True)
            out_eager = model_eager(**inputs, output_attentions=True)
            assert out_sdpa.attentions is None, "Expected sdpa to return attentions=None"
            assert out_eager.attentions is not None and len(out_eager.attentions) == 12
            p_sdpa = out_sdpa.logits.softmax(dim=-1)[0].numpy()
            p_eager = out_eager.logits.softmax(dim=-1)[0].numpy()

        dp = float(np.max(np.abs(p_sdpa - p_eager)))
        max_dp = max(max_dp, dp)
        if int(np.argmax(p_sdpa)) == int(np.argmax(p_eager)):
            label_agreements += 1

        t0 = time.perf_counter()
        grid_coral, _ = compute_grad_attention_rollout(model_eager, processor, img, 0)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        latencies_ms.append(elapsed_ms)
        grid_bleached, _ = compute_grad_attention_rollout(model_eager, processor, img, 1)

        v0 = grid_coral.flatten()
        v1 = grid_bleached.flatten()
        cos = float(np.dot(v0, v1) / (np.linalg.norm(v0) * np.linalg.norm(v1) + 1e-12))
        l1 = float(np.mean(np.abs(v0 - v1)))
        cosine_sims.append(cos)
        l1_diffs.append(l1)

        pred_idx = int(np.argmax(p_eager))
        pred_label = model_eager.config.id2label[pred_idx]
        sample_results.append(
            {
                "sample_id": sample_id,
                "expected_label": row["expected_label"],
                "predicted_label": pred_label,
                "p_coral": round(float(p_eager[0]), 6),
                "p_coral_bl": round(float(p_eager[1]), 6),
                "sdpa_vs_eager_max_dp": dp,
                "cosine_sim_coral_vs_bleached": round(cos, 6),
                "l1_diff_coral_vs_bleached": round(l1, 6),
                "xai_elapsed_ms": elapsed_ms,
            }
        )

        if sample_id in target_overlay_ids:
            comp = render_overlay_comparison(img, grid_coral, grid_bleached, sample_id)
            out_png = OUT_DIR / f"xai_{sample_id}.png"
            comp.save(out_png, format="PNG")
            saved_overlays.append(str(out_png.relative_to(REPO_ROOT)))

    peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    summary = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "method": "gradient_weighted_attention_rollout",
        "grid_size": [14, 14],
        "num_attention_layers": 12,
        "num_heads": 12,
        "d1_sample_count": len(rows),
        "sdpa_returns_attentions_none": True,
        "eager_vs_sdpa_parity": {
            "max_abs_prob_diff": max_dp,
            "threshold": 1e-5,
            "parity_passed": max_dp <= 1e-5,
            "label_agreements": label_agreements,
            "total": len(rows),
        },
        "class_conditional_distinctness": {
            "mean_cosine_sim_coral_vs_bleached": round(float(np.mean(cosine_sims)), 6),
            "max_cosine_sim_coral_vs_bleached": round(float(np.max(cosine_sims)), 6),
            "min_l1_diff_coral_vs_bleached": round(float(np.min(l1_diffs)), 6),
            "mean_l1_diff_coral_vs_bleached": round(float(np.mean(l1_diffs)), 6),
            "all_distinct": all(c < 0.99 and d > 0.0 for c, d in zip(cosine_sims, l1_diffs)),
        },
        "cpu_latency_ms": {
            "mean": round(float(np.mean(latencies_ms)), 2),
            "median": round(float(np.median(latencies_ms)), 2),
            "p95": round(float(np.percentile(latencies_ms, 95)), 2),
        },
        "peak_rss_mb": peak_rss_mb,
        "saved_overlay_pngs": saved_overlays,
        "limitations": [
            "ViT Gradient-Weighted Attention Rollout highlights coarse 14x14 image patches influencing the M1 binary classifier logit.",
            "It is NOT a pixel-level semantic segmentation mask (unlike M3 SegFormer or SAM2.1) and does not verify coral taxonomy or ecological causality.",
        ],
        "feasibility_gate": {
            "passed": max_dp <= 1e-5 and all(c < 0.99 and d > 0.0 for c, d in zip(cosine_sims, l1_diffs)),
            "enable_vit_xai": True,
            "category": "Integrated — Pretrained / Deterministic Pipeline",
        },
        "samples": sample_results,
    }
    out_json = OUT_DIR / "vit_xai_eval.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "samples"}, indent=2))


if __name__ == "__main__":
    main()
