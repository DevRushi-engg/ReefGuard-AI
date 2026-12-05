# Phase 0 — Runnable smoke tests
These scripts are original scaffolds for checking public resources on the target machine; not a trained model, complete app or tested network integration. Python 3.11 recommended. Only the standard-library station parser tests were run while preparing this pack. Run all relevant smoke tests locally before claiming success.

## 1. Environment and permissions
```bash
python3 --version
free -h; df -h .; nvidia-smi || true
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m unittest discover -s tests -v
```
For Windows, use PowerShell `.venv\Scripts\Activate.ps1` and check equivalent hardware details. Decide model and image license obligations first. For CPU PyTorch use the official [installation selector](https://pytorch.org/get-started/locally/) for the target OS; example for Linux CPU:
```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r experiments/requirements-vision.txt
python -m pip check
```
The constraints are starting ranges, not a tested lockfile. Resolve and pin exact versions after local smoke success. Avoid installing all ML frameworks if optional segmentation is deferred.

## 2. NOAA data smoke (no extra dependencies)
```bash
python experiments/noaa_station.py --region lakshadweep --days 90 --out artifacts/noaa
python experiments/noaa_station.py --region gulf_of_kutch --days 90 --out artifacts/noaa
python experiments/noaa_station.py --region gulf_of_mannar --days 90 --out artifacts/noaa
python experiments/noaa_station.py --region lakshadweep --days 30 --out artifacts/noaa --offline
```
Inspect JSON output, raw files, date, marker and hash. Offline reads a previously verified raw snapshot only; it fails if none. Parser intentionally returns raw alert code, not unverified label. Verify source missing-value conventions before production. Compare latest actual values to official source file. If network blocked, do not invent values. The script does not silently fall back when live fetch fails; explicitly use `--offline` to distinguish mode. Adapt to service TTL/retry behavior in docs/05.

## 3. Real image fixtures and model revision
Download only a small permitted sample from the [NOAA ESD dataset](https://huggingface.co/datasets/NMFS-OSI/NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset) after checking terms. Use its dataset viewer or `datasets` library (install separately) to obtain held-out images and labels. Store `artifacts/samples/manifest.csv` with source URLs, sample IDs, split, rights, expected label, image origin and actual paths. Do not confuse an unknown coral image with a labelled hard-coral patch. Do not use model-card demo images as evidence of independent generalization.

Resolve immutable revisions (requires HF access):
```bash
python -c "from huggingface_hub import HfApi; print(HfApi().model_info('NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1').sha)"
python -c "from huggingface_hub import HfApi; print(HfApi().model_info('EPFL-ECEO/segformer-b2-finetuned-coralscapes-1024-1024').sha)"
```
Set `HF_HOME` to a persistent cache (e.g. `export HF_HOME="$PWD/models/hf-cache"`). Substitute verified revision and actual local patch paths below; do not use the literal placeholder.
```bash
python experiments/health_smoke.py --revision ACTUAL_HEALTH_SHA --image artifacts/samples/healthy.jpg --image artifacts/samples/bleached.jpg --out artifacts/health.json
# After successful download, repeat with --offline and the same revision.
```
Each image must be a user-confirmed hard-coral patch. The experiment uses actual model processor and safetensors; it returns score and review flag, not a disease or species diagnosis. If file/revision missing it fails. Record model artifact hashes from the actual HF snapshot, pin versions, measure cold/warm latency; `pip freeze > artifacts/pip-freeze.txt`. If unable to use ViT, evaluate M2 from docs/03 manually after license gate and update status.

## 4. Segmentation (optional, not a blocker)
```bash
python experiments/segment_smoke.py --revision ACTUAL_SEGFORMER_SHA --image artifacts/samples/reef_scene.jpg --out artifacts/segmentation
```
It writes original-size label mask, preview overlay, palette and metadata. Inspect config labels and choose a reviewed explicit allowlist for hard coral IDs; rerun using `--hard-coral-id ID` (repeat per ID) only after verifying taxonomy. The mask is semantic, not instance detection. No allowlist means no coral fraction. It does not create fake masks or auto-classify patches. If CPU too slow or dependencies fail, manual ROI remains P0.

## Evidence to bring back
- Actual output files, model/dataset provenance, licenses and pinned revisions; real sample manifest.
- Actual runtime/memory and error logs; no made-up success metrics.
- NOAA snapshot source/date/hash, offline re-read, row/schema checks.
- Decision: ViT or verified fallback; optional segmentation yes/no; proceed or blocker.
