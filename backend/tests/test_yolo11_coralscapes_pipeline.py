"""Milestone M1 pipeline, leakage, letterbox parity, and external-GPU script tests."""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parent
for p in (BACKEND_DIR, REPO_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from app.config import Settings  # noqa: E402
from app.services.coral_detection import CoralDetectorService  # noqa: E402
from app.services.vision import VisionClassifier  # noqa: E402
from experiments.v03 import coralscapes_to_yolo_boxes as cs_pipe  # noqa: E402
from experiments.v03 import verify_yolo11_onnx_parity as parity  # noqa: E402
from experiments.v03 import yolo11_external_gpu_train as gpu_train  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Coralscapes connected-component extraction, filters & quality flags
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cc_backend", ["cv2", "scipy"])
def test_coralscapes_connected_component_extraction_and_quality_flags(cc_backend: str) -> None:
    allowlist = cs_pipe.load_hard_coral_allowlist()
    hard_ids = [int(x) for x in allowlist["hardCoralIds"]]
    assert len(hard_ids) == 13

    cfg = cs_pipe.ExtractionConfig(cc_backend=cc_backend)

    # Synthetic 512x1024 semantic mask:
    # - valid branching alive (22): 140x180 px
    # - merged multi-class large patch: massive (17) + acropora (25) touching
    # - tiny 4x4 speckle (19): filtered by min_area_px / min_dim_px
    # - extreme thin line 400x4 (6): filtered by morph_open / min_dim_px / aspect
    # - edge-clipped table acropora (28) touching x=0, y=512
    # - fragmented pair of small colonies (16) separated by 6 px gap (<12 px)
    # - excluded dead coral (20) & millepora (21) -> must NEVER emit boxes
    mask = np.zeros((512, 1024), dtype=np.int32)
    mask[60:200, 100:280] = 22
    mask[120:360, 420:700] = 17
    mask[160:390, 680:900] = 25
    mask[15:19, 15:19] = 19
    mask[30:36, 300:700] = 6
    mask[420:512, 0:100] = 28
    # Two small boxes (<1.5% image area = 7864 px^2) 6 px apart horizontally
    mask[300:340, 150:190] = 16
    mask[300:340, 196:236] = 16
    # Excluded non-hard-coral classes
    mask[40:180, 920:1010] = 20  # branching_dead
    mask[250:370, 30:120] = 21  # millepora

    cands, stats = cs_pipe.extract_candidate_boxes_from_mask(mask, hard_ids, cfg)

    assert stats["kept_boxes"] == len(cands)
    assert len(cands) == 5
    assert any(c["touches_edge"] for c in cands)
    assert any(c["merged_colony_suspect"] for c in cands)
    assert any(c["fragmented_cluster_suspect"] for c in cands)

    # Validate strict YOLO normalized 1-class line format & exclusion of classes 20, 21
    for c in cands:
        parts = c["yolo_line"].split()
        assert len(parts) == 5
        assert parts[0] == "0"
        cx, cy, bw, bh = map(float, parts[1:])
        assert 0.0 < cx < 1.0 and 0.0 < cy < 1.0
        assert 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0
        assert set(c["present_coral_class_ids"]).issubset(set(hard_ids))
        assert 20 not in c["present_coral_class_ids"]
        assert 21 not in c["present_coral_class_ids"]


def test_coralscapes_empty_and_negative_frames_emit_zero_boxes() -> None:
    allowlist = cs_pipe.load_hard_coral_allowlist()
    hard_ids = [int(x) for x in allowlist["hardCoralIds"]]
    cfg = cs_pipe.ExtractionConfig()

    all_zero = np.zeros((256, 512), dtype=np.int32)
    c0, s0 = cs_pipe.extract_candidate_boxes_from_mask(all_zero, hard_ids, cfg)
    assert c0 == []
    assert s0["kept_boxes"] == 0
    assert s0["raw_components"] == 0

    non_hard_coral = np.zeros((256, 512), dtype=np.int32)
    non_hard_coral[20:180, 20:180] = 20  # dead coral
    non_hard_coral[50:200, 220:380] = 21  # millepora
    non_hard_coral[180:250, 10:400] = 5  # sand
    c1, s1 = cs_pipe.extract_candidate_boxes_from_mask(non_hard_coral, hard_ids, cfg)
    assert c1 == []
    assert s1["kept_boxes"] == 0


# ---------------------------------------------------------------------------
# 2. Pseudo-label & site/sequence/hash leakage guards
# ---------------------------------------------------------------------------


def _make_pseudo_dir(base: Path, filename: str, color: tuple[int, int, int] = (20, 90, 130)) -> tuple[Path, str]:
    pseudo_dir = base / "pseudo"
    (pseudo_dir / "images").mkdir(parents=True, exist_ok=True)
    (pseudo_dir / "labels").mkdir(parents=True, exist_ok=True)
    img_path = pseudo_dir / "images" / filename
    Image.new("RGB", (64, 64), color).save(img_path, format="PNG")
    lbl_path = pseudo_dir / "labels" / f"{Path(filename).stem}.txt"
    lbl_path.write_text("0 0.500000 0.500000 0.250000 0.250000\n", encoding="utf-8")
    return pseudo_dir, hashlib.sha256(img_path.read_bytes()).hexdigest()


def test_pseudo_label_leakage_error_blocks_val_or_test_overlap(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    (out_dir / "train" / "images").mkdir(parents=True)
    (out_dir / "train" / "labels").mkdir(parents=True)

    # Case A: Overlapping stem ID in val/test
    p_dir, sha = _make_pseudo_dir(tmp_path / "case_id", "site99_000001_000005.png")
    with pytest.raises(cs_pipe.PseudoLabelLeakageError):
        cs_pipe.validate_and_ingest_pseudo_labels(
            p_dir,
            out_dir=out_dir,
            protected_val_test_ids={"site99_000001_000005"},
            protected_val_test_sites=set(),
            protected_val_test_seqs=set(),
            protected_val_test_hashes=set(),
            split_records={"train": [], "val": [], "test": []},
        )

    # Case B: Overlapping dive site ID in val/test
    with pytest.raises(cs_pipe.PseudoLabelLeakageError):
        cs_pipe.validate_and_ingest_pseudo_labels(
            p_dir,
            out_dir=out_dir,
            protected_val_test_ids=set(),
            protected_val_test_sites={"site99"},
            protected_val_test_seqs=set(),
            protected_val_test_hashes=set(),
            split_records={"train": [], "val": [], "test": []},
        )

    # Case C: Overlapping sequence ID in val/test
    with pytest.raises(cs_pipe.PseudoLabelLeakageError):
        cs_pipe.validate_and_ingest_pseudo_labels(
            p_dir,
            out_dir=out_dir,
            protected_val_test_ids=set(),
            protected_val_test_sites=set(),
            protected_val_test_seqs={"site99_000001"},
            protected_val_test_hashes=set(),
            split_records={"train": [], "val": [], "test": []},
        )

    # Case D: Overlapping image SHA-256 hash in val/test
    with pytest.raises(cs_pipe.PseudoLabelLeakageError):
        cs_pipe.validate_and_ingest_pseudo_labels(
            p_dir,
            out_dir=out_dir,
            protected_val_test_ids=set(),
            protected_val_test_sites=set(),
            protected_val_test_seqs=set(),
            protected_val_test_hashes={sha},
            split_records={"train": [], "val": [], "test": []},
        )

    # Case E: Clean train-only pseudo-label succeeds and stays exclusively in train
    split_records: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    res = cs_pipe.validate_and_ingest_pseudo_labels(
        p_dir,
        out_dir=out_dir,
        protected_val_test_ids={"site1_000001_000001"},
        protected_val_test_sites={"site1", "site29"},
        protected_val_test_seqs={"site1_000001"},
        protected_val_test_hashes={"deadbeef"},
        split_records=split_records,
    )
    assert res["split_assignment"] == "train_only"
    assert res["leakage_guard_passed"] is True
    assert res["ingested_images"] == 1
    assert len(split_records["train"]) == 1
    assert split_records["train"][0]["is_pseudo_label"] is True
    assert split_records["val"] == [] and split_records["test"] == []


def test_site_sequence_hash_disjoint_provenance_and_synthetic_splits() -> None:
    # 1. Check real provenance/manifest on disk if present
    ds_dir = REPO_ROOT / "datasets" / "v03" / "coralscapes_yolo_1cls"
    for fname in ("provenance.json", "manifest.json"):
        p = ds_dir / fname
        if p.is_file():
            doc = json.loads(p.read_text(encoding="utf-8"))
            leak = doc.get("leakage_audit", {})
            assert leak.get("leakage_free") is True
            for pair in ("train_vs_val", "train_vs_test", "val_vs_test"):
                ov = leak["overlaps"][pair]
                assert ov["shared_sites"] == 0
                assert ov["shared_sequences"] == 0
                assert ov["shared_image_hashes"] == 0
            for eval_sp in ("val", "test"):
                assert doc["final_counts"][eval_sp]["pseudo_label_images"] == 0

    # 2. Synthetic multi-site / multi-sequence fixture -> 0 overlap passes
    clean_splits = {
        "train": [
            {"site_id": "site10", "sequence_id": "site10_000001", "image_sha256": "h1"},
            {"site_id": "site11", "sequence_id": "site11_000002", "image_sha256": "h2"},
        ],
        "val": [
            {"site_id": "site29", "sequence_id": "site29_000001", "image_sha256": "h3"},
        ],
        "test": [
            {"site_id": "site01", "sequence_id": "site01_000001", "image_sha256": "h4"},
        ],
    }
    audit = cs_pipe.validate_no_split_leakage(clean_splits)
    assert audit["leakage_free"] is True
    for pair in ("train_vs_val", "train_vs_test", "val_vs_test"):
        assert audit["overlaps"][pair] == {
            "shared_sites": 0,
            "shared_sequences": 0,
            "shared_image_hashes": 0,
        }

    # 3. Overlapping site, sequence, or hash raises SplitLeakageError
    bad_site = {
        **clean_splits,
        "test": [{"site_id": "site10", "sequence_id": "site10_000999", "image_sha256": "h9"}],
    }
    with pytest.raises(cs_pipe.SplitLeakageError):
        cs_pipe.validate_no_split_leakage(bad_site)

    bad_seq = {
        **clean_splits,
        "val": [{"site_id": "site88", "sequence_id": "site11_000002", "image_sha256": "h8"}],
    }
    with pytest.raises(cs_pipe.SplitLeakageError):
        cs_pipe.validate_no_split_leakage(bad_seq)

    bad_hash = {
        **clean_splits,
        "test": [{"site_id": "site89", "sequence_id": "site89_000001", "image_sha256": "h1"}],
    }
    with pytest.raises(cs_pipe.SplitLeakageError):
        cs_pipe.validate_no_split_leakage(bad_hash)


# ---------------------------------------------------------------------------
# 3. CoralDetectorService vs verify_yolo11_onnx_parity letterbox math parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "orig_w,orig_h,lb_cx,lb_cy,lb_bw,lb_bh",
    [
        (2048, 1024, 320.0, 320.0, 320.0, 160.0),  # 2:1 landscape -> pad_top=160, pad_bottom=160
        (640, 480, 260.0, 320.0, 200.0, 180.0),    # 4:3 landscape -> pad_top=80, pad_bottom=80
        (480, 640, 320.0, 280.0, 160.0, 200.0),    # 3:4 portrait  -> pad_left=80, pad_right=80
    ],
)
def test_detector_letterbox_unpad_rescale_matches_parity_script(
    tmp_path: Path,
    orig_w: int,
    orig_h: int,
    lb_cx: float,
    lb_cy: float,
    lb_bw: float,
    lb_bh: float,
) -> None:
    """Verify CoralDetectorService._infer_sync matches verify_yolo11_onnx_parity letterbox & unpad math (no stretch)."""
    img_np = np.zeros((orig_h, orig_w, 3), dtype=np.uint8)
    img_np[:, :, 0] = 40
    img_np[:, :, 1] = 135
    img_np[:, :, 2] = 175
    rgb_pil = Image.fromarray(img_np, mode="RGB")

    captured_tensors: list[np.ndarray] = []

    class _MockOnnxSession:
        def run(self, _out, feed):
            arr = next(iter(feed.values()))
            captured_tensors.append(arr.copy())
            raw = np.zeros((1, 5, 1), dtype=np.float32)
            raw[0, :, 0] = [lb_cx, lb_cy, lb_bw, lb_bh, 0.91]
            return [raw]

    settings = Settings(
        app_env="test",
        database_url=f"sqlite+pysqlite:///{tmp_path / 'lb.sqlite3'}",
        data_dir=tmp_path / "artifacts",
        skip_model_load=True,
        enable_coral_detection=True,
    )
    vision = VisionClassifier(settings)
    detector = CoralDetectorService(settings, vision)
    detector._session = _MockOnnxSession()
    detector._input_name = "images"
    detector._imgsz = 640
    detector._classes = ["hard_coral"]

    boxes, _ = detector._infer_sync(rgb_pil, conf_threshold=0.25)
    assert len(boxes) == 1
    assert len(captured_tensors) == 1

    # 1. Input tensor parity with verify_yolo11_onnx_parity.preprocess_letterbox_nchw
    ref_tensor, r, pad_left, pad_top = parity.preprocess_letterbox_nchw(img_np, imgsz=640)
    assert captured_tensors[0].shape == ref_tensor.shape == (1, 3, 640, 640)
    np.testing.assert_allclose(captured_tensors[0], ref_tensor, atol=1e-6)

    # Confirm 114 gray padding exists in letterbox margin (proving aspect preservation, not stretch)
    expected_pad_val = 114.0 / 255.0
    if pad_top > 0:
        assert np.allclose(captured_tensors[0][0, :, 0, :], expected_pad_val, atol=1e-5)
    if pad_left > 0:
        assert np.allclose(captured_tensors[0][0, :, :, 0], expected_pad_val, atol=1e-5)

    # 2. Output unpad/rescale parity with verify_yolo11_onnx_parity.unpad_boxes_to_normalized
    xyxy_lb = np.array(
        [[lb_cx - lb_bw / 2.0, lb_cy - lb_bh / 2.0, lb_cx + lb_bw / 2.0, lb_cy + lb_bh / 2.0]],
        dtype=np.float32,
    )
    ref_norm = parity.unpad_boxes_to_normalized(
        xyxy_lb,
        orig_w=orig_w,
        orig_h=orig_h,
        r=r,
        pad_left=pad_left,
        pad_top=pad_top,
    )[0]
    b = boxes[0]
    assert b.x == pytest.approx(float(ref_norm[0]), abs=1e-5)
    assert b.y == pytest.approx(float(ref_norm[1]), abs=1e-5)
    assert b.x + b.w == pytest.approx(float(ref_norm[2]), abs=1e-5)
    assert b.y + b.h == pytest.approx(float(ref_norm[3]), abs=1e-5)

    # 3. Explicitly verify non-stretch behavior on 2048x1024 (stretch y would be 240/640=0.375, letterbox is 0.25)
    if (orig_w, orig_h) == (2048, 1024):
        assert b.y == pytest.approx(0.25, abs=1e-5)
        assert b.h == pytest.approx(0.50, abs=1e-5)


# ---------------------------------------------------------------------------
# 4. External GPU training script CLI & Colab notebook JSON validation
# ---------------------------------------------------------------------------


def test_external_gpu_train_help_and_dry_run_and_integrity_checks(tmp_path: Path) -> None:
    script = REPO_ROOT / "experiments" / "v03" / "yolo11_external_gpu_train.py"

    help_proc = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0, help_proc.stderr
    assert "--variants" in help_proc.stdout
    assert "--dry-run" in help_proc.stdout
    assert "--imgsz" in help_proc.stdout

    # Run --dry-run pointing --data-yaml to a synthetic non-existent yaml or valid temp yaml
    fake_ds = tmp_path / "ds"
    for sp in ("train", "val", "test"):
        (fake_ds / sp / "images").mkdir(parents=True)
        Image.new("RGB", (64, 64), (10, 100, 120)).save(fake_ds / sp / "images" / f"{sp}_0.jpg")
    data_yaml = fake_ds / "data.yaml"
    data_yaml.write_text(
        f"path: {fake_ds}\ntrain: train/images\nval: val/images\ntest: test/images\nnc: 1\nnames: ['hard_coral']\n",
        encoding="utf-8",
    )
    (fake_ds / "manifest.json").write_text(
        json.dumps(
            {
                "leakage_audit": {"leakage_free": True},
                "final_counts": {
                    "train": {"pseudo_label_images": 0},
                    "val": {"pseudo_label_images": 0},
                    "test": {"pseudo_label_images": 0},
                },
            }
        ),
        encoding="utf-8",
    )

    dry_proc = subprocess.run(
        [sys.executable, str(script), "--dry-run", "--data-yaml", str(data_yaml)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry_proc.returncode == 0, dry_proc.stderr
    payload = json.loads(dry_proc.stdout)
    assert payload["dry_run_passed"] is True
    assert payload["acceptance_gate"] == {"min_mAP50": 0.45, "min_recall": 0.45}
    assert payload["dataset_check"]["image_counts"] == {"train": 1, "val": 1, "test": 1}

    # Verify dataset integrity fails closed if pseudo-labels leak into val/test
    (fake_ds / "manifest.json").write_text(
        json.dumps(
            {
                "leakage_audit": {"leakage_free": True},
                "final_counts": {
                    "train": {"pseudo_label_images": 0},
                    "val": {"pseudo_label_images": 2},
                    "test": {"pseudo_label_images": 0},
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Pseudo-labels found in val"):
        gpu_train.verify_dataset_integrity(data_yaml)


def test_yolo11_coral_colab_notebook_structure() -> None:
    nb_path = REPO_ROOT / "experiments" / "v03" / "yolo11_coral_colab.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))

    assert nb["nbformat"] == 4
    assert isinstance(nb.get("cells"), list) and len(nb["cells"]) >= 5
    assert nb["metadata"]["language_info"]["name"] == "python"

    all_source = []
    for cell in nb["cells"]:
        assert cell["cell_type"] in ("markdown", "code", "raw")
        src = "".join(cell["source"]) if isinstance(cell["source"], list) else str(cell["source"])
        all_source.append(src)
        if cell["cell_type"] == "code":
            # Strip Jupyter shell/magic lines (! / %) before AST syntax validation
            py_lines = [
                ln for ln in src.splitlines() if not ln.lstrip().startswith(("!", "%"))
            ]
            # Handle line continuations left behind by stripped shell commands
            if py_lines and not any(ln.strip().startswith("--") for ln in py_lines):
                ast.parse("\n".join(py_lines))

    joined = "\n".join(all_source)
    assert "coralscapes_to_yolo_boxes.py" in joined
    assert "yolo11_external_gpu_train.py" in joined
    assert "verify_yolo11_onnx_parity.py" in joined
    assert "mAP50 >= 0.45" in joined
