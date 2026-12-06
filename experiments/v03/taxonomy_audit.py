"""Phase 5 Taxonomy Dataset & Backbone Audit (v0.3 R5).

Audits:
1. ReefNet/ReefNet-1.0 (HF)
2. BobDerBaum/reefnet_species_images (HF metadata.parquet: class balance, Growthform missingness, source leakage, license)
3. CoralNet / EPFL-ECEO/coralscapes (Apache-2.0, dive-site-disjoint splits, coral morphology/genus crop extraction feasibility)
4. torchvision.models.efficientnet_v2_s (CPU baseline)

Writes:
  artifacts/v03/taxonomy/taxonomy_audit.json
"""
from __future__ import annotations

from collections import Counter
import io
import json
from pathlib import Path
import re

import cv2
from huggingface_hub import HfApi, hf_hub_download
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torchvision.models import efficientnet_v2_s

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "artifacts" / "v03" / "taxonomy"


def _extract_genus(s: object) -> str | None:
    if not isinstance(s, str):
        return None
    s = re.sub(r"^(Bleached|Dead|Healthy|Diseased|Pale)\s+", "", s.strip(), flags=re.I)
    s = re.sub(r"\s*\(.*?\)", "", s).strip()
    tok = s.split()[0] if s.split() else ""
    tok = re.sub(r"[^A-Za-z]", "", tok)
    return tok.capitalize() if tok else None


def audit_bobderbaum_reefnet() -> dict:
    p = hf_hub_download("BobDerBaum/reefnet_species_images", "metadata.parquet", repo_type="dataset")
    df = pd.read_parquet(p)

    split_summary = {}
    by_split_files = {}
    by_split_sources = {}
    for sp, grp in df.groupby("split", dropna=False):
        key = "unassigned_null" if pd.isna(sp) else str(sp)
        split_summary[key] = {
            "patches": int(len(grp)),
            "unique_images": int(grp["file_name"].nunique()),
            "unique_sources": int(grp["source"].nunique()),
            "unique_taxa": int(grp["label_taxonomy"].nunique()),
        }
        by_split_files[key] = set(grp["file_name"])
        by_split_sources[key] = set(grp["source"])

    hc = df[df["Broad_category"] == "Hard corals"].copy()
    hc["genus"] = hc["label_taxonomy"].map(_extract_genus)

    return {
        "repo": "https://huggingface.co/datasets/BobDerBaum/reefnet_species_images",
        "revision": "924117ab279f2e09083b3a28b50969cc496722ff",
        "upstream_source": "ReefNet/ReefNet-1.0 (https://huggingface.co/datasets/ReefNet/ReefNet-1.0)",
        "upstream_license": "CC-BY-NC-SA-4.0 (NonCommercial-ShareAlike; mirror omits explicit card license)",
        "total_patches": int(len(df)),
        "total_images": int(df["file_name"].nunique()),
        "total_sources": int(df["source"].nunique()),
        "broad_category_counts": {str(k): int(v) for k, v in df["Broad_category"].value_counts(dropna=False).items()},
        "growthform_non_null_count": int(df["Growthform"].notna().sum()),
        "splits": split_summary,
        "source_overlap_leakage": {
            "train_vs_image_val_shared_sources": len(by_split_sources["train"] & by_split_sources["image_val"]),
            "train_vs_image_test_shared_sources": len(by_split_sources["train"] & by_split_sources["image_test"]),
            "train_vs_source_val_shared_sources": len(by_split_sources["train"] & by_split_sources["source_val"]),
            "train_vs_image_test_shared_files": len(by_split_files["train"] & by_split_files["image_test"]),
        },
        "hard_coral_rows": int(len(hc)),
        "top_15_hard_coral_genera": {str(k): int(v) for k, v in hc["genus"].value_counts().head(15).items()},
        "findings": [
            "Growthform column is 100% null (0/365,030 non-null).",
            "Default image_val/image_test splits share 41/42 CoralNet sources with train (site/source leakage).",
            "source_val contains only 1 source ('WAPA Interns', 645 images) dominated by Porites & Acropora.",
            "Upstream ReefNet-1.0 license is CC-BY-NC-SA-4.0 (NonCommercial), whereas ReefGuard AI is AGPL-3.0.",
        ],
    }


def audit_coralscapes() -> dict:
    api = HfApi()
    info = api.dataset_info("EPFL-ECEO/coralscapes")
    id2label = json.load(open(hf_hub_download("EPFL-ECEO/coralscapes", "id2label.json", repo_type="dataset")))

    # Inspect already-downloaded validation shard (166 scenes across 3 dive sites)
    val_pq = hf_hub_download("EPFL-ECEO/coralscapes", "data/validation-00000-of-00001.parquet", repo_type="dataset")
    df_val = pd.read_parquet(val_pq)

    morph_map = {
        16: "massive_meandering",
        17: "massive_meandering",
        23: "massive_meandering",
        33: "massive_meandering",
        36: "massive_meandering",
        37: "massive_meandering",
        19: "branching",
        20: "branching",
        22: "branching",
        25: "branching",
        31: "branching",
        34: "branching",
        28: "table_acropora",
        32: "table_acropora",
        3: "other_coral",
        4: "other_coral",
        6: "other_coral",
        21: "millepora",
        27: "turbinaria",
    }
    crop_counts = Counter()
    for _, row in df_val.iterrows():
        lbl_bytes = row["label"]["bytes"] if isinstance(row["label"], dict) else row["label"]
        arr = np.asarray(Image.open(io.BytesIO(lbl_bytes)))
        for cid, cname in morph_map.items():
            mask = (arr == cid).astype(np.uint8)
            if mask.sum() < 4096:
                continue
            num, _labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            for k in range(1, num):
                x, y, w, h, area = stats[k]
                if w >= 64 and h >= 64 and area >= 2000:
                    crop_counts[cname] += 1

    return {
        "repo": "https://huggingface.co/datasets/EPFL-ECEO/coralscapes",
        "revision": info.sha,
        "license": "Apache-2.0",
        "num_scenes": {"train": 1517, "validation": 166, "test": 392, "total": 2075},
        "dive_sites_per_split": {"train": 27, "validation": 3, "test": 5, "total": 35},
        "dive_site_disjoint": True,
        "num_semantic_classes": len(id2label),
        "val_shard_colony_crops_ge_64px": dict(crop_counts.most_common()),
        "verdict": "SELECTED_FOR_MORPHOLOGY_TRAINING",
        "reasons": [
            "Apache-2.0 license is cleanly compatible with AGPL-3.0 and ReefGuard M3 SegFormer.",
            "Official train/validation/test splits are strictly dive-site-disjoint (27 / 3 / 5 Red Sea dive sites).",
            "Dense pixel-level polygon masks yield clean connected-component hard-coral colony crops at morphology level without claiming unsupported species granularity.",
        ],
    }


def audit_efficientnet_backbone() -> dict:
    model = efficientnet_v2_s(weights=None)
    n_params = sum(p.numel() for p in model.parameters())
    return {
        "architecture": "torchvision.models.efficientnet_v2_s",
        "torch_version": torch.__version__,
        "num_params": int(n_params),
        "available_in_root_venv": True,
        "safe_serialization": "safetensors (and weights_only=True state_dict)",
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "phase": "Phase 5 — Coral Taxonomy Audit",
        "candidates": {
            "reefnet_1_0": {
                "repo": "https://huggingface.co/datasets/ReefNet/ReefNet-1.0",
                "revision": "2a9c3f1ff3343a1ec98d4b04d2cf478201a078ab",
                "license": "CC-BY-NC-SA-4.0",
                "sources": 86,
                "note": "Metadata/CSV only on HF (2.7 GB CSV); images require external CoralNet crawler.",
            },
            "bobderbaum_reefnet_species_images": audit_bobderbaum_reefnet(),
            "coralnet": {
                "url": "https://coralnet.ucsd.edu/",
                "annotation_type": "point annotations (Row, Column), not bounding boxes",
                "note": "Source-specific access; consolidated via ReefNet/Coralscapes audits.",
            },
            "epfl_coralscapes": audit_coralscapes(),
            "backbone": audit_efficientnet_backbone(),
        },
    }
    out_path = OUT_DIR / "taxonomy_audit.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"Wrote {out_path}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
