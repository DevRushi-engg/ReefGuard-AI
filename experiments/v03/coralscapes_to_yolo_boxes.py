"""Convert EPFL-ECEO/coralscapes semantic hard-coral masks to candidate YOLO boxes (M1 Part A).

Extracts 1-class (`0: hard_coral`) candidate bounding boxes from Coralscapes
semantic segmentation labels using the reviewed 13-class Scleractinian allowlist
(`backend/app/data/coralscapes_hard_coral_allowlist.json`), connected-component
analysis, morphological cleanup, quality & fragmentation/merged-colony audits,
difficult/negative frame tracking, dive-site-disjoint 27/3/5 split preservation,
and strictly train-only SegFormer pseudo-label ingestion with leakage enforcement.

Provenance Caveat:
  Coralscapes provides semantic segmentation masks, NOT biological colony
  instance annotations. Connected components are candidate hard-coral patches;
  adjacent colonies can merge into one component and occluded branches can
  fragment into multiple components.

Usage:
  # Synthetic + cached sample dry-run verification:
  experiments/.venv-train/bin/python experiments/v03/coralscapes_to_yolo_boxes.py --dry-run

  # Build from locally cached Coralscapes parquet shards (935 scenes across 14 sites):
  experiments/.venv-train/bin/python experiments/v03/coralscapes_to_yolo_boxes.py --cached-only

  # Full 2075-scene (27/3/5 dive-site-disjoint) build + combine with LibreYOLO/coral-lwptl:
  experiments/.venv-train/bin/python experiments/v03/coralscapes_to_yolo_boxes.py --combine-lwptl
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import glob
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
ALLOWLIST_PATH = REPO_ROOT / "backend" / "app" / "data" / "coralscapes_hard_coral_allowlist.json"
DEFAULT_OUT_DIR = REPO_ROOT / "datasets" / "v03" / "coralscapes_yolo_1cls"
LWPTL_GROUPED_DIR = REPO_ROOT / "datasets" / "v03" / "coral_lwptl_grouped_1cls"
AUDIT_OUT_DIR = REPO_ROOT / "artifacts" / "v03" / "yolo11_coral"

CORALSCAPES_REPO = "EPFL-ECEO/coralscapes"
CORALSCAPES_REV = "ce6fa7f56460e1a8f683e4d73b2858145cf70020"
CORALSCAPES_LICENSE = "Apache-2.0"

ALL_SHARDS = {
    "train": [f"data/train-{i:05d}-of-00009.parquet" for i in range(9)],
    "val": ["data/validation-00000-of-00001.parquet"],
    "test": [f"data/test-{i:05d}-of-00003.parquet" for i in range(3)],
}
SHARD_TO_SPLIT = {
    "train": "train",
    "validation": "val",
    "test": "test",
}


class PseudoLabelLeakageError(ValueError):
    """Raised when any pseudo-labeled sample overlaps val or test splits."""


class SplitLeakageError(ValueError):
    """Raised when dive sites or camera sequences overlap across splits."""


@dataclass(frozen=True)
class ExtractionConfig:
    min_area_px: int = 400
    min_dim_px: int = 16
    max_aspect_ratio: float = 12.0
    min_extent: float = 0.08
    morph_open_k: int = 3
    morph_close_k: int = 3
    cc_backend: str = "cv2"  # "cv2" or "scipy"


def load_hard_coral_allowlist(path: Path = ALLOWLIST_PATH) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    ids = [int(x) for x in data["hardCoralIds"]]
    if len(ids) != 13:
        raise ValueError(f"Expected 13 Scleractinian hardCoralIds, found {len(ids)}")
    return data


def parse_site_and_sequence(filename: str) -> tuple[str, str]:
    """Parse site ID (e.g. 'site23') and sequence ID (e.g. 'site23_000001') from Coralscapes filename."""
    stem = Path(filename).stem
    m = re.match(r"^(site\d+)_(\d+)", stem)
    if m:
        return m.group(1), f"{m.group(1)}_{m.group(2)}"
    m_site = re.match(r"^(site\d+)", stem)
    if m_site:
        return m_site.group(1), m_site.group(1)
    return "unknown_site", stem


def _image_difficulty_tags(rgb: np.ndarray, label_arr: np.ndarray) -> list[str]:
    tags: list[str] = []
    arr = rgb.astype(np.float32)
    r_m = float(arr[:, :, 0].mean())
    g_m = float(arr[:, :, 1].mean())
    b_m = float(arr[:, :, 2].mean())
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if float(gray.mean()) < 65.0:
        tags.append("low_light")
    if float(gray.std()) < 32.0:
        tags.append("low_contrast_haze")
    if (g_m + b_m) / max(1.0, 2.0 * r_m) > 1.85:
        tags.append("heavy_blue_green_cast")
    # Coralscapes class 8 = transect tools, 15 = transect line
    if np.any((label_arr == 8) | (label_arr == 15)):
        tags.append("transect_gear_present")
    return tags


def extract_candidate_boxes_from_mask(
    label_arr: np.ndarray,
    hard_coral_ids: list[int],
    cfg: ExtractionConfig,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Extract candidate YOLO boxes & quality metadata from a semantic label array."""
    img_h, img_w = label_arr.shape[:2]
    raw_mask = np.isin(label_arr, hard_coral_ids).astype(np.uint8)

    stats_counts = {
        "raw_components": 0,
        "kept_boxes": 0,
        "filtered_small_area": 0,
        "filtered_small_dim": 0,
        "filtered_extreme_aspect": 0,
        "filtered_low_extent": 0,
        "merged_colony_suspects": 0,
        "fragmented_cluster_suspects": 0,
        "edge_clipped_boxes": 0,
    }

    if int(raw_mask.sum()) == 0:
        return [], stats_counts

    proc_mask = raw_mask.copy()
    if cfg.morph_open_k >= 2:
        k_open = np.ones((cfg.morph_open_k, cfg.morph_open_k), np.uint8)
        proc_mask = cv2.morphologyEx(proc_mask, cv2.MORPH_OPEN, k_open)
    if cfg.morph_close_k >= 2:
        k_close = np.ones((cfg.morph_close_k, cfg.morph_close_k), np.uint8)
        proc_mask = cv2.morphologyEx(proc_mask, cv2.MORPH_CLOSE, k_close)

    comps: list[tuple[int, int, int, int, int, int]] = []  # label_id, x, y, w, h, area
    if cfg.cc_backend == "scipy":
        labeled, num_features = ndimage.label(proc_mask, structure=np.ones((3, 3), dtype=int))
        slices = ndimage.find_objects(labeled)
        for comp_id, sl in enumerate(slices, start=1):
            if sl is None:
                continue
            ys, xs = sl
            x0, x1 = int(xs.start), int(xs.stop)
            y0, y1 = int(ys.start), int(ys.stop)
            w, h = x1 - x0, y1 - y0
            area = int((labeled[sl] == comp_id).sum())
            comps.append((comp_id, x0, y0, w, h, area))
        stats_counts["raw_components"] = int(num_features)
    else:
        num, labeled, cc_stats, _ = cv2.connectedComponentsWithStats(proc_mask, connectivity=8)
        stats_counts["raw_components"] = max(0, int(num) - 1)
        for comp_id in range(1, num):
            x, y, w, h, area = [int(v) for v in cc_stats[comp_id]]
            comps.append((comp_id, x, y, w, h, area))

    candidates: list[dict[str, Any]] = []
    for comp_id, x, y, w, h, area in comps:
        if area < cfg.min_area_px:
            stats_counts["filtered_small_area"] += 1
            continue
        if w < cfg.min_dim_px or h < cfg.min_dim_px:
            stats_counts["filtered_small_dim"] += 1
            continue
        aspect = max(w / max(1, h), h / max(1, w))
        if aspect > cfg.max_aspect_ratio:
            stats_counts["filtered_extreme_aspect"] += 1
            continue
        extent = float(area) / float(max(1, w * h))
        if extent < cfg.min_extent:
            stats_counts["filtered_low_extent"] += 1
            continue

        # Clamp strictly to image bounds
        x0 = max(0, x)
        y0 = max(0, y)
        x1 = min(img_w, x + w)
        y1 = min(img_h, y + h)
        bw = x1 - x0
        bh = y1 - y0
        if bw <= 0 or bh <= 0:
            continue

        touches_edge = bool(x0 <= 1 or y0 <= 1 or x1 >= img_w - 1 or y1 >= img_h - 1)
        if touches_edge:
            stats_counts["edge_clipped_boxes"] += 1

        # Inspect semantic class diversity inside component to flag likely merged colonies
        roi_lbl = label_arr[y0:y1, x0:x1]
        roi_comp = labeled[y0:y1, x0:x1] == comp_id
        present_coral_ids = sorted(
            {int(v) for v in np.unique(roi_lbl[roi_comp]) if int(v) in hard_coral_ids}
        )
        area_frac = float(bw * bh) / float(max(1, img_w * img_h))
        merged_suspect = bool(
            (len(present_coral_ids) >= 2 and area_frac >= 0.03)
            or (area_frac >= 0.18 and extent < 0.42)
        )
        if merged_suspect:
            stats_counts["merged_colony_suspects"] += 1

        cx_norm = (x0 + bw / 2.0) / float(img_w)
        cy_norm = (y0 + bh / 2.0) / float(img_h)
        bw_norm = bw / float(img_w)
        bh_norm = bh / float(img_h)

        candidates.append(
            {
                "yolo_line": f"0 {cx_norm:.6f} {cy_norm:.6f} {bw_norm:.6f} {bh_norm:.6f}",
                "xyxy_px": [x0, y0, x1, y1],
                "area_px": area,
                "bbox_area_frac": round(area_frac, 6),
                "extent": round(extent, 4),
                "aspect_ratio": round(aspect, 3),
                "touches_edge": touches_edge,
                "present_coral_class_ids": present_coral_ids,
                "merged_colony_suspect": merged_suspect,
                "fragmented_cluster_suspect": False,
            }
        )

    # Flag fragmented cluster suspects: small boxes within 12 px gap of another small box
    for i in range(len(candidates)):
        if candidates[i]["bbox_area_frac"] > 0.015:
            continue
        ax0, ay0, ax1, ay1 = candidates[i]["xyxy_px"]
        for j in range(len(candidates)):
            if i == j:
                continue
            bx0, by0, bx1, by1 = candidates[j]["xyxy_px"]
            gx = max(0, max(ax0, bx0) - min(ax1, bx1))
            gy = max(0, max(ay0, by0) - min(ay1, by1))
            if gx <= 12 and gy <= 12:
                candidates[i]["fragmented_cluster_suspect"] = True
                stats_counts["fragmented_cluster_suspects"] += 1
                break

    stats_counts["kept_boxes"] = len(candidates)
    return candidates, stats_counts


def validate_no_split_leakage(split_records: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Verify zero site, sequence, or file-hash overlap across train/val/test."""
    sites_by_sp: dict[str, set[str]] = defaultdict(set)
    seqs_by_sp: dict[str, set[str]] = defaultdict(set)
    hashes_by_sp: dict[str, set[str]] = defaultdict(set)

    for sp, recs in split_records.items():
        for r in recs:
            if r.get("site_id"):
                sites_by_sp[sp].add(str(r["site_id"]))
            if r.get("sequence_id"):
                seqs_by_sp[sp].add(str(r["sequence_id"]))
            if r.get("image_sha256"):
                hashes_by_sp[sp].add(str(r["image_sha256"]))

    overlaps = {}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        s_ov = sorted(sites_by_sp[a] & sites_by_sp[b])
        q_ov = sorted(seqs_by_sp[a] & seqs_by_sp[b])
        h_ov = sorted(hashes_by_sp[a] & hashes_by_sp[b])
        overlaps[f"{a}_vs_{b}"] = {
            "shared_sites": len(s_ov),
            "shared_sequences": len(q_ov),
            "shared_image_hashes": len(h_ov),
        }
        if s_ov or q_ov or h_ov:
            raise SplitLeakageError(
                f"Data leakage detected between {a} and {b}: "
                f"sites={s_ov[:5]}, seqs={q_ov[:5]}, hashes={len(h_ov)}"
            )

    return {
        "site_counts": {sp: len(sites_by_sp[sp]) for sp in ("train", "val", "test")},
        "sites": {sp: sorted(sites_by_sp[sp]) for sp in ("train", "val", "test")},
        "overlaps": overlaps,
        "leakage_free": True,
    }


def validate_and_ingest_pseudo_labels(
    pseudo_label_dir: Path,
    *,
    out_dir: Path,
    protected_val_test_ids: set[str],
    protected_val_test_sites: set[str],
    protected_val_test_seqs: set[str],
    protected_val_test_hashes: set[str],
    split_records: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Strictly train-only SegFormer pseudo-label ingestion with hard leakage guards.

    Expected layout inside `pseudo_label_dir`:
      images/<id>.(png|jpg|jpeg)
      labels/<id>.txt  (YOLO 1-class format)
      optional manifest.json with per-item metadata
    """
    img_dir = pseudo_label_dir / "images"
    lbl_dir = pseudo_label_dir / "labels"
    if not img_dir.is_dir() or not lbl_dir.is_dir():
        raise FileNotFoundError(
            f"Pseudo-label directory must contain images/ and labels/: {pseudo_label_dir}"
        )

    ingested = 0
    pseudo_boxes = 0
    for img_p in sorted(img_dir.glob("*")):
        if img_p.suffix.lower() not in (".png", ".jpg", ".jpeg"):
            continue
        stem = img_p.stem
        site_id, seq_id = parse_site_and_sequence(img_p.name)
        img_sha = hashlib.sha256(img_p.read_bytes()).hexdigest()

        # Hard leakage checks against val and test
        if stem in protected_val_test_ids:
            raise PseudoLabelLeakageError(f"Pseudo-label stem '{stem}' overlaps val/test!")
        if site_id in protected_val_test_sites:
            raise PseudoLabelLeakageError(
                f"Pseudo-label site '{site_id}' ({img_p.name}) overlaps val/test!"
            )
        if seq_id in protected_val_test_seqs:
            raise PseudoLabelLeakageError(
                f"Pseudo-label sequence '{seq_id}' ({img_p.name}) overlaps val/test!"
            )
        if img_sha in protected_val_test_hashes:
            raise PseudoLabelLeakageError(
                f"Pseudo-label image SHA-256 '{img_sha[:12]}' ({img_p.name}) overlaps val/test!"
            )

        lbl_p = lbl_dir / f"{stem}.txt"
        lines = (
            [ln.strip() for ln in lbl_p.read_text().splitlines() if ln.strip()]
            if lbl_p.is_file()
            else []
        )
        dst_stem = f"pseudo_segformer_{stem}"
        shutil.copy2(img_p, out_dir / "train" / "images" / f"{dst_stem}{img_p.suffix.lower()}")
        (out_dir / "train" / "labels" / f"{dst_stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )
        split_records["train"].append(
            {
                "image_id": dst_stem,
                "source": "segformer_pseudo_label_train_only",
                "site_id": site_id,
                "sequence_id": seq_id,
                "image_sha256": img_sha,
                "num_boxes": len(lines),
                "is_pseudo_label": True,
            }
        )
        ingested += 1
        pseudo_boxes += len(lines)

    return {
        "enabled": True,
        "source_dir": str(pseudo_label_dir),
        "split_assignment": "train_only",
        "ingested_images": ingested,
        "ingested_boxes": pseudo_boxes,
        "leakage_guard_passed": True,
    }


def generate_segformer_pseudo_labels_from_dir(
    unlabelled_dir: Path,
    pseudo_out_dir: Path,
    *,
    allowlist: dict[str, Any],
    cfg: ExtractionConfig,
    hf_cache_dir: Path | None = None,
    conf_threshold: float = 0.50,
) -> Path:
    """Optional helper to generate SegFormer-b2-finetuned-coralscapes pseudo-labels on train-only unlabelled images."""
    import torch
    from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

    model_id = allowlist["modelId"]
    model_rev = allowlist["modelRevision"]
    hard_coral_ids = [int(x) for x in allowlist["hardCoralIds"]]

    cache_kw: dict[str, Any] = {"revision": model_rev, "local_files_only": True}
    if hf_cache_dir is not None:
        cache_kw["cache_dir"] = str(hf_cache_dir)

    processor = AutoImageProcessor.from_pretrained(model_id, **cache_kw)
    model = SegformerForSemanticSegmentation.from_pretrained(model_id, **cache_kw)
    model.eval()

    (pseudo_out_dir / "images").mkdir(parents=True, exist_ok=True)
    (pseudo_out_dir / "labels").mkdir(parents=True, exist_ok=True)

    for img_p in sorted(unlabelled_dir.glob("*")):
        if img_p.suffix.lower() not in (".png", ".jpg", ".jpeg"):
            continue
        with Image.open(img_p) as im:
            rgb = im.convert("RGB")
        orig_w, orig_h = rgb.size
        inputs = processor(images=rgb, return_tensors="pt")
        with torch.no_grad():
            logits = model(**inputs).logits
            up = torch.nn.functional.interpolate(
                logits, size=(orig_h, orig_w), mode="bilinear", align_corners=False
            )
            probs = torch.softmax(up, dim=1)[0]
            pred_cls = torch.argmax(probs, dim=0).cpu().numpy()
            max_prob = torch.max(probs, dim=0).values.cpu().numpy()

        # Zero out uncertain predictions
        filtered_lbl = np.where(max_prob >= conf_threshold, pred_cls, 0).astype(np.int32)
        cands, _ = extract_candidate_boxes_from_mask(filtered_lbl, hard_coral_ids, cfg)
        shutil.copy2(img_p, pseudo_out_dir / "images" / img_p.name)
        (pseudo_out_dir / "labels" / f"{img_p.stem}.txt").write_text(
            "\n".join(c["yolo_line"] for c in cands) + ("\n" if cands else ""),
            encoding="utf-8",
        )
    return pseudo_out_dir


def _discover_parquet_shards(cached_only: bool) -> dict[str, list[Path]]:
    out: dict[str, list[Path]] = {"train": [], "val": [], "test": []}
    if cached_only:
        snap_dirs = sorted(
            glob.glob(
                str(
                    Path.home()
                    / ".cache/huggingface/hub/datasets--EPFL-ECEO--coralscapes/snapshots/*/data"
                )
            )
        )
        if not snap_dirs:
            raise FileNotFoundError(
                "No cached EPFL-ECEO/coralscapes parquet shards found in ~/.cache/huggingface/hub"
            )
        data_dir = Path(snap_dirs[-1])
        for pq in sorted(data_dir.glob("*.parquet")):
            prefix = pq.name.split("-")[0]
            sp = SHARD_TO_SPLIT.get(prefix)
            if sp:
                out[sp].append(pq)
        return out

    from huggingface_hub import hf_hub_download

    for sp, rels in ALL_SHARDS.items():
        for rel in rels:
            p = Path(
                hf_hub_download(
                    CORALSCAPES_REPO,
                    rel,
                    repo_type="dataset",
                    revision=CORALSCAPES_REV,
                )
            )
            out[sp].append(p)
    return out


def build_coralscapes_yolo_dataset(
    *,
    out_dir: Path,
    cfg: ExtractionConfig,
    cached_only: bool = True,
    max_per_split: int | None = None,
    combine_lwptl: bool = False,
    pseudo_label_dir: Path | None = None,
    save_review_overlays: int = 6,
) -> dict[str, Any]:
    import pandas as pd

    allowlist = load_hard_coral_allowlist()
    hard_coral_ids = [int(x) for x in allowlist["hardCoralIds"]]

    if out_dir.exists():
        shutil.rmtree(out_dir)
    for sp in ("train", "val", "test"):
        (out_dir / sp / "images").mkdir(parents=True, exist_ok=True)
        (out_dir / sp / "labels").mkdir(parents=True, exist_ok=True)

    shards_by_split = _discover_parquet_shards(cached_only=cached_only)
    split_records: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    split_stats: dict[str, Counter] = {sp: Counter() for sp in ("train", "val", "test")}
    difficulty_counts: dict[str, Counter] = {sp: Counter() for sp in ("train", "val", "test")}
    sample_box_records: list[dict[str, Any]] = []

    overlay_dir = AUDIT_OUT_DIR / "coralscapes_box_review_overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)
    overlays_saved = 0

    for sp in ("train", "val", "test"):
        written = 0
        for pq_path in shards_by_split[sp]:
            if max_per_split is not None and written >= max_per_split:
                break
            df = pd.read_parquet(pq_path)
            for _, row in df.iterrows():
                if max_per_split is not None and written >= max_per_split:
                    break
                img_obj = row["image"]
                lbl_obj = row["label"]
                img_bytes = img_obj["bytes"] if isinstance(img_obj, dict) else img_obj
                lbl_bytes = lbl_obj["bytes"] if isinstance(lbl_obj, dict) else lbl_obj
                orig_name = (
                    img_obj.get("path")
                    if isinstance(img_obj, dict) and img_obj.get("path")
                    else f"{sp}_{pq_path.stem}_{written:04d}.png"
                )
                stem = Path(orig_name).stem
                site_id, seq_id = parse_site_and_sequence(orig_name)
                img_sha = hashlib.sha256(img_bytes).hexdigest()

                rgb = np.asarray(Image.open(io.BytesIO(img_bytes)).convert("RGB"))
                lbl_arr = np.asarray(Image.open(io.BytesIO(lbl_bytes)))
                cands, cstats = extract_candidate_boxes_from_mask(
                    lbl_arr, hard_coral_ids, cfg
                )
                diff_tags = _image_difficulty_tags(rgb, lbl_arr)
                for tg in diff_tags:
                    difficulty_counts[sp][tg] += 1

                # Write image (JPG quality 95 for bounded disk size on 2048x1024) + YOLO txt
                dst_img = out_dir / sp / "images" / f"{stem}.jpg"
                dst_lbl = out_dir / sp / "labels" / f"{stem}.txt"
                Image.fromarray(rgb).save(dst_img, format="JPEG", quality=95)
                dst_lbl.write_text(
                    "\n".join(c["yolo_line"] for c in cands) + ("\n" if cands else ""),
                    encoding="utf-8",
                )

                for k, v in cstats.items():
                    split_stats[sp][k] += v
                split_stats[sp]["images"] += 1
                if not cands:
                    split_stats[sp]["negative_empty_images"] += 1
                if diff_tags:
                    split_stats[sp]["difficult_scenes"] += 1

                split_records[sp].append(
                    {
                        "image_id": stem,
                        "source": "coralscapes",
                        "site_id": site_id,
                        "sequence_id": seq_id,
                        "image_sha256": img_sha,
                        "num_boxes": len(cands),
                        "negative_empty": len(cands) == 0,
                        "difficulty_tags": diff_tags,
                        "is_pseudo_label": False,
                    }
                )
                if len(sample_box_records) < 300:
                    for c in cands[:5]:
                        sample_box_records.append({"split": sp, "image_id": stem, **c})

                if overlays_saved < save_review_overlays and sp in ("val", "train") and cands:
                    vis = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    for c in cands:
                        x0, y0, x1, y1 = c["xyxy_px"]
                        color = (0, 165, 255) if c["merged_colony_suspect"] else ((255, 200, 0) if c["fragmented_cluster_suspect"] else (0, 220, 0))
                        cv2.rectangle(vis, (x0, y0), (x1, y1), color, 3)
                    cv2.imwrite(str(overlay_dir / f"{sp}_{stem}_boxes.jpg"), vis)
                    overlays_saved += 1

                written += 1

    # Optional: Combine with sequence-grouped LibreYOLO/coral-lwptl
    lwptl_meta = {"included": False}
    if combine_lwptl and LWPTL_GROUPED_DIR.is_dir():
        lwptl_counts = Counter()
        for sp in ("train", "val", "test"):
            for img_p in sorted((LWPTL_GROUPED_DIR / sp / "images").glob("*")):
                lbl_p = LWPTL_GROUPED_DIR / sp / "labels" / f"{img_p.stem}.txt"
                lines = (
                    [ln.strip() for ln in lbl_p.read_text().splitlines() if ln.strip()]
                    if lbl_p.is_file()
                    else []
                )
                dst_stem = f"lwptl_{img_p.stem}"
                shutil.copy2(img_p, out_dir / sp / "images" / f"{dst_stem}{img_p.suffix.lower()}")
                (out_dir / sp / "labels" / f"{dst_stem}.txt").write_text(
                    "\n".join(lines) + ("\n" if lines else ""),
                    encoding="utf-8",
                )
                img_sha = hashlib.sha256(img_p.read_bytes()).hexdigest()
                split_records[sp].append(
                    {
                        "image_id": dst_stem,
                        "source": "libreyolo_coral_lwptl_sequence_grouped",
                        "site_id": f"lwptl_{sp}",
                        "sequence_id": f"lwptl_{sp}_{img_p.stem[:8]}",
                        "image_sha256": img_sha,
                        "num_boxes": len(lines),
                        "negative_empty": len(lines) == 0,
                        "is_pseudo_label": False,
                    }
                )
                lwptl_counts[f"{sp}_images"] += 1
                lwptl_counts[f"{sp}_boxes"] += len(lines)
        lwptl_meta = {"included": True, "license": "CC-BY-4.0", "counts": dict(lwptl_counts)}

    # Optional: Strictly train-only SegFormer pseudo-labels
    pseudo_meta: dict[str, Any] = {"enabled": False}
    if pseudo_label_dir is not None:
        protected_ids = {r["image_id"] for sp in ("val", "test") for r in split_records[sp]}
        protected_sites = {r["site_id"] for sp in ("val", "test") for r in split_records[sp]}
        protected_seqs = {r["sequence_id"] for sp in ("val", "test") for r in split_records[sp]}
        protected_hashes = {r["image_sha256"] for sp in ("val", "test") for r in split_records[sp]}
        pseudo_meta = validate_and_ingest_pseudo_labels(
            pseudo_label_dir,
            out_dir=out_dir,
            protected_val_test_ids=protected_ids,
            protected_val_test_sites=protected_sites,
            protected_val_test_seqs=protected_seqs,
            protected_val_test_hashes=protected_hashes,
            split_records=split_records,
        )

    # Hard assertion: zero pseudo-labels in val or test
    for eval_sp in ("val", "test"):
        if any(r.get("is_pseudo_label") for r in split_records[eval_sp]):
            raise PseudoLabelLeakageError(f"Pseudo-labels detected in {eval_sp} split!")

    leakage_audit = validate_no_split_leakage(split_records)

    data_yaml = {
        "path": str(out_dir.resolve()),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": 1,
        "names": ["hard_coral"],
    }
    (out_dir / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")

    manifest = {
        "dataset_name": "coralscapes_yolo_1cls",
        "provenance_caveat": (
            "Boxes are extracted via connected-component analysis of Coralscapes semantic hard-coral masks "
            "(13 Scleractinian classes from coralscapes-hard-coral-v1). They represent candidate hard-coral "
            "patches, NOT guaranteed individual biological colonies (adjacent colonies can merge and occluded "
            "branches can fragment)."
        ),
        "sources": {
            "coralscapes": {
                "repo": CORALSCAPES_REPO,
                "revision": CORALSCAPES_REV,
                "license": CORALSCAPES_LICENSE,
                "cached_only_mode": cached_only,
                "official_split_protocol": "27 train / 3 validation / 5 test dive-site-disjoint Red Sea sites",
                "hard_coral_allowlist_version": allowlist["version"],
                "hard_coral_ids": hard_coral_ids,
            },
            "libreyolo_lwptl": lwptl_meta,
            "segformer_pseudo_labels": pseudo_meta,
        },
        "extraction_config": {
            "min_area_px": cfg.min_area_px,
            "min_dim_px": cfg.min_dim_px,
            "max_aspect_ratio": cfg.max_aspect_ratio,
            "min_extent": cfg.min_extent,
            "morph_open_k": cfg.morph_open_k,
            "morph_close_k": cfg.morph_close_k,
            "cc_backend": cfg.cc_backend,
        },
        "split_statistics": {sp: dict(split_stats[sp]) for sp in ("train", "val", "test")},
        "difficulty_counts": {sp: dict(difficulty_counts[sp]) for sp in ("train", "val", "test")},
        "leakage_audit": leakage_audit,
        "final_counts": {
            sp: {
                "total_images": len(split_records[sp]),
                "total_boxes": sum(r["num_boxes"] for r in split_records[sp]),
                "pseudo_label_images": sum(1 for r in split_records[sp] if r.get("is_pseudo_label")),
            }
            for sp in ("train", "val", "test")
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out_dir / "box_quality_audit.json").write_text(
        json.dumps({"sample_boxes": sample_box_records}, indent=2), encoding="utf-8"
    )
    return manifest


def run_dry_run_verification(cfg: ExtractionConfig) -> dict[str, Any]:
    """Synthetic + cached-sample dry-run verifying CC extraction, filters, negative frames & leakage guards."""
    allowlist = load_hard_coral_allowlist()
    hard_ids = [int(x) for x in allowlist["hardCoralIds"]]

    # 1. Synthetic 512x1024 multi-class semantic mask testing:
    #    - valid branching coral (ID 22)
    #    - merged multi-class large patch (IDs 17 + 25 touching)
    #    - tiny noise speckle (3x3 px, should be filtered)
    #    - excluded dead coral (ID 20) & millepora (ID 21) -> must produce 0 boxes
    #    - edge-clipped colony
    mask = np.zeros((512, 1024), dtype=np.int32)
    mask[80:220, 100:280] = 22         # valid branching alive
    mask[150:390, 400:700] = 17        # massive alive
    mask[180:410, 680:880] = 25        # acropora alive touching massive (merged suspect)
    mask[20:24, 20:24] = 19            # tiny 4x4 noise speckle -> filtered
    mask[420:512, 0:110] = 28          # edge-clipped table acropora
    mask[50:180, 880:990] = 20         # excluded branching dead -> must be ignored
    mask[250:350, 50:140] = 21         # excluded millepora -> must be ignored

    cands, cstats = extract_candidate_boxes_from_mask(mask, hard_ids, cfg)
    assert cstats["kept_boxes"] >= 2, f"Expected >=2 kept boxes, got {cstats}"
    assert any(c["touches_edge"] for c in cands), "Expected edge-clipped flag"
    assert any(c["merged_colony_suspect"] for c in cands), "Expected merged-colony suspect flag"

    # Empty / dead-only mask -> negative frame
    neg_mask = np.zeros((512, 1024), dtype=np.int32)
    neg_mask[100:250, 100:250] = 20
    neg_mask[300:400, 300:450] = 5  # sand
    neg_cands, _ = extract_candidate_boxes_from_mask(neg_mask, hard_ids, cfg)
    assert len(neg_cands) == 0, "Dead coral / sand must produce 0 boxes"

    # 2. Verify PseudoLabelLeakageError guard triggers on overlapping val/test site
    leakage_blocked = False
    tmp_pseudo = AUDIT_OUT_DIR / "_dry_run_pseudo_tmp"
    if tmp_pseudo.exists():
        shutil.rmtree(tmp_pseudo)
    (tmp_pseudo / "images").mkdir(parents=True)
    (tmp_pseudo / "labels").mkdir(parents=True)
    Image.new("RGB", (64, 64), (10, 80, 120)).save(tmp_pseudo / "images" / "site23_000001_000010_leftImg8bit.png")
    (tmp_pseudo / "labels" / "site23_000001_000010_leftImg8bit.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    try:
        validate_and_ingest_pseudo_labels(
            tmp_pseudo,
            out_dir=tmp_pseudo / "_out",
            protected_val_test_ids=set(),
            protected_val_test_sites={"site23"},
            protected_val_test_seqs=set(),
            protected_val_test_hashes=set(),
            split_records={"train": [], "val": [], "test": []},
        )
    except PseudoLabelLeakageError:
        leakage_blocked = True
    finally:
        shutil.rmtree(tmp_pseudo, ignore_errors=True)
    assert leakage_blocked, "Pseudo-label leakage guard failed to block site23!"

    # 3. Cached Coralscapes mini-build check (up to 3 scenes/split)
    dry_out = AUDIT_OUT_DIR / "_dry_run_coralscapes_yolo"
    mini_manifest = build_coralscapes_yolo_dataset(
        out_dir=dry_out,
        cfg=cfg,
        cached_only=True,
        max_per_split=3,
        combine_lwptl=False,
        save_review_overlays=1,
    )
    shutil.rmtree(dry_out, ignore_errors=True)

    summary = {
        "dry_run_passed": True,
        "synthetic_mask_stats": cstats,
        "negative_frame_boxes": len(neg_cands),
        "pseudo_label_leakage_guard_blocked_val_test_site": leakage_blocked,
        "cached_coralscapes_mini_counts": mini_manifest["final_counts"],
        "cached_coralscapes_leakage_audit": mini_manifest["leakage_audit"],
    }
    AUDIT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    (AUDIT_OUT_DIR / "coralscapes_dry_run.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Coralscapes semantic masks to candidate YOLO boxes.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--cached-only", action="store_true", help="Use only locally cached Coralscapes parquet shards.")
    parser.add_argument("--max-per-split", type=int, default=None)
    parser.add_argument("--combine-lwptl", action="store_true", help="Merge sequence-grouped LibreYOLO/coral-lwptl.")
    parser.add_argument("--pseudo-label-dir", type=Path, default=None, help="Train-only SegFormer pseudo-label directory.")
    parser.add_argument("--min-area-px", type=int, default=400)
    parser.add_argument("--min-dim-px", type=int, default=16)
    parser.add_argument("--max-aspect-ratio", type=float, default=12.0)
    parser.add_argument("--morph-open-k", type=int, default=3)
    parser.add_argument("--morph-close-k", type=int, default=3)
    parser.add_argument("--cc-backend", choices=("cv2", "scipy"), default="cv2")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = ExtractionConfig(
        min_area_px=args.min_area_px,
        min_dim_px=args.min_dim_px,
        max_aspect_ratio=args.max_aspect_ratio,
        morph_open_k=args.morph_open_k,
        morph_close_k=args.morph_close_k,
        cc_backend=args.cc_backend,
    )

    if args.dry_run:
        res = run_dry_run_verification(cfg)
        print(json.dumps(res, indent=2))
        return

    manifest = build_coralscapes_yolo_dataset(
        out_dir=args.out_dir,
        cfg=cfg,
        cached_only=args.cached_only,
        max_per_split=args.max_per_split,
        combine_lwptl=args.combine_lwptl,
        pseudo_label_dir=args.pseudo_label_dir,
    )
    print(json.dumps(manifest["final_counts"], indent=2))
    print("Leakage audit:", json.dumps(manifest["leakage_audit"], indent=2))


if __name__ == "__main__":
    main()
