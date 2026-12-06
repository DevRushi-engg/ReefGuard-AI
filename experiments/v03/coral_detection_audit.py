"""Phase 4 Coral Detection Dataset & Pretrained Model Audit (v0.3 R5).

Audits:
1. USTP-CoralVision/CoralVision-AI-Datasets (GitHub)
2. LibreYOLO/coral-lwptl (HF Roboflow-100 dataset downloaded to datasets/v03/coral_lwptl)
3. NMFS-OSI/yolo11m-esa-coral-icra-detector (HF single-species Isopora crateriformis detector)
4. Ultralytics YOLO11 license / .pt pickle vs .onnx runtime safety

Writes:
  artifacts/v03/detection/coral_detection_audit.json
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import time
import urllib.request

from huggingface_hub import HfApi, hf_hub_download
import numpy as np
from PIL import Image
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
LWPTL_DIR = REPO_ROOT / "datasets" / "v03" / "coral_lwptl"
OUT_DIR = REPO_ROOT / "artifacts" / "v03" / "detection"
MODEL_DIR = REPO_ROOT / "models" / "v03" / "detection"


def _dhash(img_path: Path, hash_size: int = 8) -> int:
    with Image.open(img_path) as im:
        gray = im.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
        arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    val = 0
    for bit in diff.flatten():
        val = (val << 1) | int(bool(bit))
    return val


def _hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def audit_coralvision_github() -> dict:
    tree_url = "https://api.github.com/repos/USTP-CoralVision/CoralVision-AI-Datasets/git/trees/main?recursive=1"
    gi_url = "https://raw.githubusercontent.com/USTP-CoralVision/CoralVision-AI-Datasets/main/.gitignore"
    req = urllib.request.Request(tree_url, headers={"User-Agent": "ReefGuard-Audit"})
    with urllib.request.urlopen(req, timeout=20) as r:
        tree = json.loads(r.read().decode())
    req_gi = urllib.request.Request(gi_url, headers={"User-Agent": "ReefGuard-Audit"})
    with urllib.request.urlopen(req_gi, timeout=15) as r:
        gitignore_txt = r.read().decode()

    counts = defaultdict(int)
    stems = defaultdict(set)
    for item in tree.get("tree", []):
        if item.get("type") != "blob":
            continue
        parts = item["path"].split("/")
        if len(parts) == 4 and parts[1] in ("train", "valid", "test"):
            ds, sp, sub, fname = parts
            counts[f"{ds}/{sp}/{sub}"] += 1
            if sub == "labels":
                base = fname.split("_jpg.rf.")[0].split("_jpeg.rf.")[0].split("_png.rf.")[0].split(".rf.")[0]
                stems[f"{ds}/{sp}"].add(base)

    v1_tr, v1_va = stems["CoralVision-AI-v1/train"], stems["CoralVision-AI-v1/valid"]
    v2_tr, v2_va, v2_te = (
        stems["CoralVision-AI-v2/train"],
        stems["CoralVision-AI-v2/valid"],
        stems["CoralVision-AI-v2/test"],
    )
    return {
        "repo": "https://github.com/USTP-CoralVision/CoralVision-AI-Datasets",
        "repo_license": None,
        "roboflow_source_license": "CC BY 4.0 (per data.yaml)",
        "images_present_in_repo": False,
        "gitignore_excludes_images": "**/train/images/" in gitignore_txt,
        "label_counts": dict(sorted(counts.items())),
        "v1": {
            "declared_classes": ["Coral Bleaching", "Healthy Coral"],
            "unique_stems": {"train": len(v1_tr), "valid": len(v1_va), "test": 0},
            "augmentation_multiplier": "~3x Roboflow pre-augmented copies in train",
            "cross_split_stem_overlap": {"train_valid": len(v1_tr & v1_va)},
        },
        "v2": {
            "declared_classes": ["Bleached", "Coral Bleaching", "Healthy", "Healthy Coral"],
            "unique_stems": {"train": len(v2_tr), "valid": len(v2_va), "test": len(v2_te)},
            "augmentation_multiplier": "~3x Roboflow pre-augmented copies in train",
            "cross_split_stem_overlap": {
                "train_valid": len(v2_tr & v2_va),
                "train_test": len(v2_tr & v2_te),
                "valid_test": len(v2_va & v2_te),
            },
        },
        "verdict": "REJECTED_FOR_TRAINING",
        "reasons": [
            "Images are gitignored and absent from the GitHub repository.",
            "Roboflow pre-augmented variants leak the same underlying source images across train/valid/test in v2 (115 train∩valid, 64 train∩test, 20 valid∩test) and v1 (4 train∩valid).",
            "v2 class taxonomy duplicates concepts ('Bleached' vs 'Coral Bleaching', 'Healthy' vs 'Healthy Coral').",
        ],
    }


def audit_libreyolo_lwptl() -> dict:
    data_yaml = yaml.safe_load((LWPTL_DIR / "data.yaml").read_text())
    names = data_yaml["names"]
    split_stats = {}
    all_records = []
    md5_map: dict[str, list[tuple[str, str]]] = defaultdict(list)
    dhashes: list[tuple[str, str, int, int | None]] = []

    for split in ("train", "valid", "test"):
        img_dir = LWPTL_DIR / split / "images"
        lbl_dir = LWPTL_DIR / split / "labels"
        imgs = sorted(img_dir.glob("*"))
        class_counts = Counter()
        empty_label_imgs = 0
        box_count = 0
        box_areas = []
        sizes = Counter()
        img_nums = []

        for img_path in imgs:
            md5 = hashlib.md5(img_path.read_bytes()).hexdigest()
            md5_map[md5].append((split, img_path.name))
            with Image.open(img_path) as im:
                sizes[im.size] += 1
            dh = _dhash(img_path)
            m = re.search(r"IMG_(\d+)", img_path.name)
            img_num = int(m.group(1)) if m else None
            if img_num is not None:
                img_nums.append(img_num)
            dhashes.append((split, img_path.name, dh, img_num))

            stem = img_path.stem
            lbl_path = lbl_dir / f"{stem}.txt"
            lines = [ln.strip() for ln in lbl_path.read_text().splitlines() if ln.strip()] if lbl_path.is_file() else []
            if not lines:
                empty_label_imgs += 1
            for ln in lines:
                parts = ln.split()
                cid = int(parts[0])
                w = float(parts[3])
                h = float(parts[4])
                class_counts[names[cid] if 0 <= cid < len(names) else str(cid)] += 1
                box_areas.append(w * h)
                box_count += 1
            all_records.append(
                {
                    "split": split,
                    "filename": img_path.name,
                    "img_num": img_num,
                    "md5": md5,
                    "dhash": dh,
                    "num_boxes": len(lines),
                }
            )

        split_stats[split] = {
            "num_images": len(imgs),
            "num_boxes": box_count,
            "empty_label_images": empty_label_imgs,
            "avg_boxes_per_image": round(box_count / max(1, len(imgs)), 2),
            "median_box_area_frac": round(float(np.median(box_areas)), 5) if box_areas else 0.0,
            "image_sizes": {f"{w}x{h}": c for (w, h), c in sizes.items()},
            "class_counts": dict(class_counts.most_common()),
            "img_num_range": [min(img_nums), max(img_nums)] if img_nums else None,
            "num_with_IMG_prefix": len(img_nums),
        }

    exact_dups = {k: v for k, v in md5_map.items() if len(v) > 1}
    cross_split_exact = [
        v for v in exact_dups.values() if len({sp for sp, _ in v}) > 1
    ]
    near_dups_cross = []
    for i in range(len(dhashes)):
        sp1, fn1, dh1, n1 = dhashes[i]
        for j in range(i + 1, len(dhashes)):
            sp2, fn2, dh2, n2 = dhashes[j]
            if sp1 == sp2:
                continue
            dist = _hamming(dh1, dh2)
            if dist <= 6:
                near_dups_cross.append(
                    {"a": f"{sp1}/{fn1}", "b": f"{sp2}/{fn2}", "dhash_dist": dist}
                )

    # Check sequential frame interleaving across splits
    numbered = sorted(
        [(r["img_num"], r["split"], r["filename"]) for r in all_records if r["img_num"] is not None]
    )
    adjacent_cross_split = 0
    for idx in range(len(numbered) - 1):
        n1, s1, _ = numbered[idx]
        n2, s2, _ = numbered[idx + 1]
        if s1 != s2 and abs(n2 - n1) <= 2:
            adjacent_cross_split += 1

    return {
        "repo": "https://huggingface.co/datasets/LibreYOLO/coral-lwptl",
        "revision": "e31fb6baf7481f11ce7abfea7826903f22ce285f",
        "license": "CC-BY-4.0",
        "num_classes": len(names),
        "classes": names,
        "splits": split_stats,
        "exact_md5_duplicates": len(exact_dups),
        "cross_split_exact_duplicates": len(cross_split_exact),
        "cross_split_near_duplicates_dhash_le_6": len(near_dups_cross),
        "sample_near_duplicates": near_dups_cross[:10],
        "sequential_IMG_interleaving": {
            "total_numbered_images": len(numbered),
            "adjacent_num_diff_le_2_across_different_splits": adjacent_cross_split,
            "finding": (
                "Sequential IMG_xxxx camera frames from the same dive series are randomly interleaved "
                "across Roboflow's train/valid/test splits (e.g. IMG_0957..0959 in train, IMG_0960 in test, IMG_0964 in valid)."
            ),
        },
        "limitations": [
            "Only 594 total images stretched to 640x640, heavily dominated by sequential IMG_xxxx series.",
            "14 fine-grained growth-form classes are severely imbalanced (e.g., 1-15 boxes in test/valid for several classes).",
            "Random split interleaves adjacent sequential camera frames across train/valid/test; evaluation requires sequence-grouped splitting and collapsing to single-class coral detection.",
        ],
    }


def audit_nmfs_icra_detector() -> dict:
    api = HfApi()
    info = api.model_info("NMFS-OSI/yolo11m-esa-coral-icra-detector", files_metadata=True)
    files = {s.rfilename: {"size": s.size, "sha256": s.lfs.sha256 if s.lfs else None} for s in info.siblings}

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    onnx_path = Path(
        hf_hub_download(
            "NMFS-OSI/yolo11m-esa-coral-icra-detector",
            "yolo11-esa-icra-detector.onnx",
            local_dir=str(MODEL_DIR / "nmfs_icra"),
        )
    )
    actual_sha256 = hashlib.sha256(onnx_path.read_bytes()).hexdigest()

    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inputs = [{"name": i.name, "shape": i.shape, "type": i.type} for i in sess.get_inputs()]
    outputs = [{"name": o.name, "shape": o.shape, "type": o.type} for o in sess.get_outputs()]

    # Smoke benchmark on Coralscapes demo scene
    demo_path = REPO_ROOT / "artifacts" / "samples" / "coralscapes_demo_site23.png"
    with Image.open(demo_path) as im:
        rgb = im.convert("RGB").resize((1024, 1024), Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1)[None, ...] / 255.0
    t0 = time.perf_counter()
    out = sess.run(None, {inputs[0]["name"]: arr})[0]
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    # Standard YOLOv8/11 ONNX output shape: (1, 4 + nc, num_anchors)
    raw = out[0]
    max_conf = float(raw[4:, :].max()) if raw.shape[0] > 4 else None
    dets_above_25 = int((raw[4, :] >= 0.25).sum()) if raw.shape[0] == 5 else None

    return {
        "repo": "https://huggingface.co/NMFS-OSI/yolo11m-esa-coral-icra-detector",
        "revision": info.sha,
        "license": "agpl-3.0",
        "architecture": "YOLO11m",
        "classes": {0: "ICRA (Isopora crateriformis)"},
        "single_species_specialist": True,
        "training_dataset": "NMFS-OSI/NOAA-PIFSC-ESD-ESA-CORAL-ICRA-Dataset (470 images from American Samoa)",
        "upstream_reported_val_metrics": {
            "mAP50": 0.80353,
            "mAP50_95": 0.64382,
            "precision": 0.8188,
            "recall": 0.74149,
        },
        "weights_files": {
            "pt": files.get("yolo11-esa-icra-detector.pt"),
            "onnx": files.get("yolo11-esa-icra-detector.onnx"),
        },
        "verified_onnx_local": {
            "path": str(onnx_path.relative_to(REPO_ROOT)),
            "sha256": actual_sha256,
            "inputs": inputs,
            "outputs": outputs,
            "cpu_latency_ms_1024": elapsed_ms,
            "demo_site23_max_conf": round(max_conf, 4) if max_conf is not None else None,
            "demo_site23_dets_ge_0.25": dets_above_25,
        },
        "verdict": "SPECIALIST_ONLY_NOT_GENERAL_CORAL",
        "reasons": [
            "Trained solely on ESA-listed Isopora crateriformis (American Samoa); nc=1.",
            "Must NOT be exposed as a general coral colony detector in ReefGuard AI.",
            "ONNX format (80.9 MB) loads cleanly via onnxruntime without pickle risk.",
        ],
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "phase": "Phase 4 — Coral Detection Audit",
        "ultralytics_policy": {
            "package_license": "AGPL-3.0",
            "isolation": "ultralytics isolated in experiments/.venv-train; root .venv uses onnxruntime only",
            "pickle_safety": "Never load untrusted .pt weights in production; verify SHA-256 and export to .onnx",
            "generic_coco_prohibition": "Generic COCO yolo11n.pt does not contain coral classes and is strictly prohibited",
        },
        "candidates": {
            "coralvision_ai_datasets": audit_coralvision_github(),
            "libreyolo_coral_lwptl": audit_libreyolo_lwptl(),
            "nmfs_osi_icra_detector": audit_nmfs_icra_detector(),
        },
    }
    out_path = OUT_DIR / "coral_detection_audit.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"Wrote {out_path}")
    print(json.dumps(report, indent=2)[:4000])


if __name__ == "__main__":
    main()
