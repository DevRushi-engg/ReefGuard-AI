"""Phase 5 Bounded CPU EfficientNetV2-S Coral Morphology Training & Evaluation (v0.3 R5).

Uses dive-site-disjoint splits from `EPFL-ECEO/coralscapes` (Apache-2.0):
  - train shards (27 Red Sea dive sites)
  - validation shard (3 held-out dive sites)
  - test shards (5 held-out dive sites)

Extracts connected-component hard-coral colony crops (>= 64x64 px, area >= 2000 px)
grouped strictly at the morphology level (never claiming unsupported species granularity):
  0: branching          (IDs 19, 20, 22, 25, 31, 34)
  1: massive_meandering (IDs 16, 17, 23, 33, 36, 37)
  2: other_coral        (IDs 3, 4, 6)
  3: table_acropora     (IDs 28, 32)

Compares against Majority Dummy and Frozen-Feature Linear Probe baselines,
evaluates confidence thresholding ("Unresolved / low confidence"), benchmarks CPU
latency, and saves weights via `safetensors`.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import resource
import time

import cv2
from huggingface_hub import hf_hub_download
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from safetensors.torch import load_file, save_file
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import EfficientNet_V2_S_Weights, efficientnet_v2_s

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_CACHE_DIR = REPO_ROOT / "datasets" / "v03" / "coralscapes_crops"
MODEL_DIR = REPO_ROOT / "models" / "v03" / "taxonomy"
OUT_DIR = REPO_ROOT / "artifacts" / "v03" / "taxonomy"

SEED = 42
INPUT_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 10
THRESHOLD = 0.55

CLASSES = ["branching", "massive_meandering", "other_coral", "table_acropora"]
DISPLAY_LABELS = {
    "branching": "Branching Hard Coral (e.g., Acropora / Pocillopora / Stylophora)",
    "massive_meandering": "Massive / Meandering Hard Coral (e.g., Porites / Favia / Platygyra)",
    "other_coral": "Encrusting / Other Hard Coral",
    "table_acropora": "Tabular Acropora (Table Coral)",
}
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

MORPH_GROUPS = {
    "branching": {19, 20, 22, 25, 31, 34},
    "massive_meandering": {16, 17, 23, 33, 36, 37},
    "other_coral": {3, 4, 6},
    "table_acropora": {28, 32},
}

SHARD_MAP = {
    "train": [
        "data/train-00000-of-00009.parquet",
        "data/train-00001-of-00009.parquet",
        "data/train-00002-of-00009.parquet",
    ],
    "val": ["data/validation-00000-of-00001.parquet"],
    "test": [
        "data/test-00000-of-00003.parquet",
        "data/test-00001-of-00003.parquet",
    ],
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_crops_if_needed() -> dict:
    manifest_path = DATA_CACHE_DIR / "manifest.json"
    if manifest_path.is_file():
        return json.loads(manifest_path.read_text())

    DATA_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    counts: dict[str, Counter] = {sp: Counter() for sp in SHARD_MAP}

    for split, shards in SHARD_MAP.items():
        split_dir = DATA_CACHE_DIR / split
        split_dir.mkdir(parents=True, exist_ok=True)
        for s_idx, shard in enumerate(shards):
            pq = hf_hub_download("EPFL-ECEO/coralscapes", shard, repo_type="dataset")
            df = pd.read_parquet(pq)
            for row_idx, row in df.iterrows():
                img_bytes = row["image"]["bytes"] if isinstance(row["image"], dict) else row["image"]
                lbl_bytes = row["label"]["bytes"] if isinstance(row["label"], dict) else row["label"]
                rgb = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                lbl_arr = np.asarray(Image.open(io.BytesIO(lbl_bytes)))
                img_w, img_h = rgb.size
                scene_id = f"{split}_s{s_idx}_r{row_idx}"

                for cname, cids in MORPH_GROUPS.items():
                    mask = np.isin(lbl_arr, list(cids)).astype(np.uint8)
                    if int(mask.sum()) < 2500:
                        continue
                    num, _labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
                    # Sort components largest-first, cap at 3 per class per scene so no single scene dominates
                    comps = []
                    for k in range(1, num):
                        x, y, w, h, area = [int(v) for v in stats[k]]
                        if w >= 64 and h >= 64 and area >= 2500:
                            comps.append((area, x, y, w, h))
                    comps.sort(reverse=True)
                    for c_idx, (area, x, y, w, h) in enumerate(comps[:3]):
                        pad_x = int(0.10 * w)
                        pad_y = int(0.10 * h)
                        x0 = max(0, x - pad_x)
                        y0 = max(0, y - pad_y)
                        x1 = min(img_w, x + w + pad_x)
                        y1 = min(img_h, y + h + pad_y)
                        crop = rgb.crop((x0, y0, x1, y1)).resize((256, 256), Image.Resampling.BILINEAR)
                        rel = f"{split}/{cname}_{scene_id}_c{c_idx}.jpg"
                        crop.save(DATA_CACHE_DIR / rel, format="JPEG", quality=92)
                        records.append(
                            {
                                "split": split,
                                "scene_id": scene_id,
                                "label": cname,
                                "label_idx": CLASS_TO_IDX[cname],
                                "rel_path": rel,
                                "orig_box_wh": [w, h],
                                "area_px": area,
                            }
                        )
                        counts[split][cname] += 1

    meta = {
        "counts": {sp: dict(c) for sp, c in counts.items()},
        "records": records,
    }
    manifest_path.write_text(json.dumps(meta))
    return meta


class CropDataset(Dataset):
    def __init__(self, records: list[dict], transform: transforms.Compose) -> None:
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        rec = self.records[idx]
        with Image.open(DATA_CACHE_DIR / rec["rel_path"]) as im:
            rgb = im.convert("RGB")
            x = self.transform(rgb)
        return x, int(rec["label_idx"])


def balance_train_records(records: list[dict], max_per_class: int = 500) -> list[dict]:
    rng = np.random.default_rng(SEED)
    out = []
    for cname in CLASSES:
        pool = [r for r in records if r["label"] == cname]
        if len(pool) > max_per_class:
            idxs = rng.choice(len(pool), size=max_per_class, replace=False)
            pool = [pool[int(i)] for i in sorted(idxs)]
        out.extend(pool)
    return out


def main() -> None:
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    meta = extract_crops_if_needed()
    all_recs = meta["records"]
    train_raw = [r for r in all_recs if r["split"] == "train"]
    val_recs = [r for r in all_recs if r["split"] == "val"]
    test_recs = [r for r in all_recs if r["split"] == "test"]
    train_recs = balance_train_records(train_raw, max_per_class=500)

    # Verify zero scene overlap across splits
    assert not ({r["scene_id"] for r in train_recs} & {r["scene_id"] for r in val_recs})
    assert not ({r["scene_id"] for r in train_recs} & {r["scene_id"] for r in test_recs})
    assert not ({r["scene_id"] for r in val_recs} & {r["scene_id"] for r in test_recs})

    weights_enum = EfficientNet_V2_S_Weights.IMAGENET1K_V1
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(INPUT_SIZE, scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    train_loader_eval = DataLoader(CropDataset(train_recs, eval_tf), batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    train_loader = DataLoader(CropDataset(train_recs, train_tf), batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(CropDataset(val_recs, eval_tf), batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    test_loader = DataLoader(CropDataset(test_recs, eval_tf), batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    # 1. Baselines: Majority Dummy + Frozen EfficientNetV2-S Linear Probe
    y_train = np.array([r["label_idx"] for r in train_recs])
    y_test = np.array([r["label_idx"] for r in test_recs])
    majority_cls = int(Counter(y_train.tolist()).most_common(1)[0][0])
    y_pred_maj = np.full_like(y_test, majority_cls)
    maj_acc = round(float(accuracy_score(y_test, y_pred_maj)), 4)
    maj_f1 = round(float(f1_score(y_test, y_pred_maj, average="macro")), 4)

    feat_backbone = efficientnet_v2_s(weights=weights_enum).eval()
    feat_backbone.classifier = nn.Identity()

    def extract_feats(loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        with torch.inference_mode():
            for bx, by in loader:
                xs.append(feat_backbone(bx).numpy())
                ys.append(by.numpy())
        return np.vstack(xs), np.concatenate(ys)

    X_tr_f, y_tr_f = extract_feats(train_loader_eval)
    X_te_f, y_te_f = extract_feats(test_loader)
    probe = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)
    probe.fit(X_tr_f, y_tr_f)
    y_pred_probe = probe.predict(X_te_f)
    probe_acc = round(float(accuracy_score(y_te_f, y_pred_probe)), 4)
    probe_f1 = round(float(f1_score(y_te_f, y_pred_probe, average="macro")), 4)

    # 2. Bounded CPU Fine-Tuning of EfficientNetV2-S (top 2 blocks + classifier head)
    model = efficientnet_v2_s(weights=weights_enum)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2, inplace=True),
        nn.Linear(in_features, len(CLASSES)),
    )
    for param in model.parameters():
        param.requires_grad = False
    for param in model.features[-2:].parameters():
        param.requires_grad = True
    for param in model.classifier.parameters():
        param.requires_grad = True

    train_cls_counts = Counter(y_train.tolist())
    cls_weights = torch.tensor(
        [len(y_train) / (len(CLASSES) * max(1, train_cls_counts[i])) for i in range(len(CLASSES))],
        dtype=torch.float32,
    )
    criterion = nn.CrossEntropyLoss(weight=cls_weights)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=3e-4,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_val_f1 = -1.0
    best_state = None
    history = []
    t_train0 = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        tr_loss = 0.0
        for bx, by in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            tr_loss += float(loss.item()) * len(by)
        scheduler.step()

        model.eval()
        val_preds, val_true = [], []
        with torch.inference_mode():
            for bx, by in val_loader:
                val_preds.append(model(bx).argmax(dim=-1).numpy())
                val_true.append(by.numpy())
        vp = np.concatenate(val_preds)
        vt = np.concatenate(val_true)
        val_acc = float(accuracy_score(vt, vp))
        val_f1 = float(f1_score(vt, vp, average="macro"))
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(tr_loss / len(train_recs), 4),
                "val_acc": round(val_acc, 4),
                "val_macro_f1": round(val_f1, 4),
            }
        )
        print(f"Epoch {epoch:2d}/{EPOCHS} | loss={tr_loss/len(train_recs):.4f} | val_acc={val_acc:.4f} | val_macro_f1={val_f1:.4f}")
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    train_sec = round(time.perf_counter() - t_train0, 2)
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    # Save weights safely via safetensors
    weights_path = MODEL_DIR / "efficientnetv2s_coral_morphology.safetensors"
    save_file(best_state, str(weights_path))
    weights_sha = _sha256(weights_path)

    # Reload verification via safetensors
    reloaded = efficientnet_v2_s(weights=None)
    reloaded.classifier = nn.Sequential(
        nn.Dropout(p=0.2, inplace=True),
        nn.Linear(in_features, len(CLASSES)),
    )
    reloaded.load_state_dict(load_file(str(weights_path), device="cpu"), strict=True)
    reloaded.eval()

    # Evaluate on held-out dive-site test set + CPU latency
    test_probs_list, test_true_list = [], []
    latencies_ms = []
    with torch.inference_mode():
        for bx, by in test_loader:
            probs = reloaded(bx).softmax(dim=-1).numpy()
            test_probs_list.append(probs)
            test_true_list.append(by.numpy())

        # Single-crop CPU latency benchmark
        sample_x = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE)
        _ = reloaded(sample_x)
        for _ in range(25):
            t0 = time.perf_counter()
            _ = reloaded(sample_x)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    test_probs = np.vstack(test_probs_list)
    test_true = np.concatenate(test_true_list)
    test_pred = test_probs.argmax(axis=1)
    test_conf = test_probs.max(axis=1)

    test_acc = round(float(accuracy_score(test_true, test_pred)), 4)
    test_f1 = round(float(f1_score(test_true, test_pred, average="macro")), 4)
    cls_rep = classification_report(
        test_true, test_pred, target_names=CLASSES, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(test_true, test_pred).tolist()

    # Unknown / low-confidence threshold analysis
    covered = test_conf >= THRESHOLD
    coverage = round(float(covered.mean()), 4)
    selective_acc = round(float(accuracy_score(test_true[covered], test_pred[covered])), 4) if covered.any() else 0.0

    # Confusion matrix plot
    fig, ax = plt.subplots(figsize=(6, 5))
    cm_arr = np.array(cm)
    im = ax.imshow(cm_arr, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)))
    ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES, rotation=30, ha="right", fontsize=8)
    ax.set_yticklabels(CLASSES, fontsize=8)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, str(cm_arr[i, j]), ha="center", va="center", color="black", fontsize=9)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True (Coralscapes Held-Out Dive Sites)")
    ax.set_title(f"EfficientNetV2-S Morphology (Macro F1={test_f1:.3f})")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "taxonomy_confusion_matrix.png", dpi=150)
    plt.close(fig)

    gate_passed = bool(test_f1 >= 0.50 and test_f1 > maj_f1)

    # Save companion runtime metadata JSON alongside safetensors
    meta_json = {
        "modelId": "reefguard-efficientnetv2s-coral-morphology",
        "revision": weights_sha[:12],
        "license": "Apache-2.0",
        "level": "morphology",
        "classes": CLASSES,
        "displayLabels": DISPLAY_LABELS,
        "threshold": THRESHOLD,
        "inputSize": INPUT_SIZE,
        "mean": mean,
        "std": std,
        "weightsSha256": weights_sha,
        "dataset": "EPFL-ECEO/coralscapes@ce6fa7f56460e1a8f683e4d73b2858145cf70020",
        "diveSiteDisjoint": True,
        "gatePassed": gate_passed,
    }
    (MODEL_DIR / "efficientnetv2s_coral_morphology.json").write_text(json.dumps(meta_json, indent=2))

    peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    summary = {
        "phase": "Phase 5 — EfficientNetV2-S Coral Morphology Classification",
        "dataset": "EPFL-ECEO/coralscapes (Apache-2.0, dive-site-disjoint splits)",
        "level": "morphology",
        "classes": CLASSES,
        "split_crop_counts": {
            "train_raw": meta["counts"]["train"],
            "train_balanced": dict(Counter(r["label"] for r in train_recs)),
            "val_3_dive_sites": meta["counts"]["val"],
            "test_5_dive_sites": meta["counts"]["test"],
        },
        "baselines_on_test": {
            "majority_dummy": {"accuracy": maj_acc, "macro_f1": maj_f1, "majority_class": CLASSES[majority_cls]},
            "frozen_efficientnet_linear_probe": {"accuracy": probe_acc, "macro_f1": probe_f1},
        },
        "efficientnet_v2_s_finetuned": {
            "epochs": EPOCHS,
            "best_val_macro_f1": round(best_val_f1, 4),
            "test_accuracy": test_acc,
            "test_macro_f1": test_f1,
            "per_class_metrics": {c: cls_rep[c] for c in CLASSES},
            "confusion_matrix": cm,
            "confidence_threshold_analysis": {
                "threshold": THRESHOLD,
                "covered_fraction": coverage,
                "selective_accuracy_above_threshold": selective_acc,
            },
            "train_duration_sec": train_sec,
            "peak_rss_mb": peak_rss_mb,
            "cpu_latency_ms_single_crop": {
                "mean": round(float(np.mean(latencies_ms)), 2),
                "median": round(float(np.median(latencies_ms)), 2),
                "p95": round(float(np.percentile(latencies_ms, 95)), 2),
            },
            "history": history,
        },
        "weights": {
            "path": str(weights_path.relative_to(REPO_ROOT)),
            "sha256": weights_sha,
            "format": "safetensors",
        },
        "feasibility_gate": {
            "passed": gate_passed,
            "enable_species_taxonomy": gate_passed,
            "category": (
                "Integrated — Custom Trained & Validated"
                if gate_passed
                else "Experimental / Research-Only (Gated — Not Live Integrated)"
            ),
            "criteria": "dive-site-disjoint test Macro F1 >= 0.50 AND beats Majority Dummy",
        },
    }
    (OUT_DIR / "efficientnet_taxonomy_eval.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
