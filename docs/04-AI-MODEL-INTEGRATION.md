# 04 | Computer vision engineering specification

## Design goals
CPU-first, no training in initial scope, deterministic model evaluation, reversible integration decisions. Do not send user imagery to a hosted inference endpoint. Use one persistent model instance per worker, loaded from an approved local model cache; one inference job at a time on modest RAM. Do not initialize models for every request. Measure actual performance and peak memory. Enable GPU only if available and working.

## Health classifier (P0)
Use M1 from docs/03. Transformers `AutoImageProcessor` + `AutoModelForImageClassification`, official safetensors, `trust_remote_code=False`, `model.eval()`, `torch.inference_mode()`. Load processor and model from identical pinned revision. M1 outputs CORAL/CORAL_BL. Map only exact known labels; reject incompatible configs. Input contract: RGB hard-coral patch, source ROI recorded. Output: top class, per-class softmax scores, method, model id/revision, runtime, elapsed milliseconds, and review status.

```python
processor = AutoImageProcessor.from_pretrained(model_id, revision=sha, trust_remote_code=False)
model = AutoModelForImageClassification.from_pretrained(model_id, revision=sha,
    trust_remote_code=False, use_safetensors=True).to(device).eval()
with torch.inference_mode():
    inputs = processor(images=patch.convert('RGB'), return_tensors='pt')
    logits = model(**{k: v.to(device) for k, v in inputs.items()}).logits
    probabilities = logits.softmax(dim=-1)[0].cpu().tolist()
```
Softmax scores are not a calibrated probability of ecological health. Config labels must be checked at startup. Default illustrative review threshold `0.70` (engineering heuristic, not validation threshold): if top score < threshold, `review_required=true`; otherwise still display decision-support disclaimer. No model claim for diseases/dead coral, soft coral, fish, sand or other unsupported objects.

### Input safeguards
- Multipart JPEG or PNG only; verify decoded format independently from extension/MIME; reject >10 MB or >16 MP; Pillow decompression bomb protection; catch corrupt files and animated PNG if multi-frame. No SVG or arbitrary URL.
- Apply EXIF orientation, convert RGB, strip metadata in derivative, do not automatically color-correct health inference (color is an important signal). OpenCV enhancement only optional separately labelled preview. Preserve a hash of original bytes and original image dimensions after orientation. Avoid storing raw EXIF location/private metadata.
- User selects crop on oriented image; send normalized x,y,w,h in [0,1], server validates positive area within bounds, converts consistently to pixel coordinates and checks minimum 64×64 (initial usability limit, not training guarantee). Preview exact patch. User explicitly confirms hard coral; this is a domain assumption, not automatic proof.
- No-coral photo: do not force inference; require confirmation or mark no supported ROI. For poor-quality or unsupported image, user can mark review required. Classifier is closed-set and cannot reliably reject noncoral on score alone.

## Optional auto segmentation (P1)
Load M3 with `SegformerImageProcessor` and `SegformerForSemanticSegmentation`. Read config id2label and original dataset documentation. Build explicit reviewed allowlist of hard-coral classes (no soft coral, algae, rubble or generic unknown); never use substring 'coral' as the only selection rule. Store allowlist and rationale in versioned JSON; if labels unclear, disable automatic hard-coral selection. For each photo:
1. Apply model processor, `eval()` and inference mode.
2. `processor.post_process_semantic_segmentation(outputs,target_sizes=[(height,width)])`; verify shape equals oriented image.
3. Save lossless label PNG and alpha overlay (palette/legend per class), optionally output binary hard-coral mask. No JPEG for categorical masks. Show original/mask toggle.
4. Calculate `visible_hard_coral_fraction = count(mask in reviewed hard_coral_ids) / (height*width)`; label it **visible image pixel fraction**, not actual reef coverage. No value if allowlist unresolved. No instance counts from semantic masks.
5. Use connected components only as ROI candidates; do not call them individual colonies. Choose a candidate patch with sufficient hard-coral occupancy (initial heuristic >=70%, require user confirmation); do not feed an arbitrary full scene to M1. Crop original RGB, not false-color overlay. Show candidates and allow manual override. If no valid candidate, skip and present manual crop.

SegFormer was trained at 1024x1024. Simple full image resize may distort and reduce accuracy; use source-recommended tiling only if time and measured RAM permit. Benchmark on 2–3 real full images before promoting. Keep image size bounds, one worker, avoid tiling huge photos. Do not imply SAM2/YOLO detection is implemented.

## Lightweight fallback
M2 NOAA YOLO11n-cls is also a binary patch classifier. Verify current file list and checksum; official card uses `yolov11n-cls-noaa-esd-coral-bleaching-classifier.pt`, `imgsz=224`, `result.probs` and `result.names`. Do not load arbitrary pickles; only trusted publisher after license gate. Run with CPU or approved GPU; validate exact score normalization and labels. ONNX model available; test preprocessing parity before replacing Torch inference. This is not an object detector. Fallback requires new pinned model manifest and UI name change. Do not fall back silently mid-survey.

## Result contract (types, not actual predictions)
```typescript
interface HealthResult {
  status: 'complete'|'unavailable'|'failed';
  rawLabel: 'CORAL'|'CORAL_BL'|null;
  displayLabel: 'Healthy hard coral'|'Bleached hard coral'|null;
  scores: Record<string, number>|null;
  reviewRequired: boolean;
  threshold: number;
  modelId: string; revision: string; device: string;
  roi: {x:number;y:number;w:number;h:number};
  roiMethod:'manual'|'segmentation_assisted';
  elapsedMs: number|null; warnings: string[];
}
```
Record model preprocessing and runtime version; include error code if failed. Do not populate predictions on failure. Store immutable completed analysis; rerun creates a new record/version.

## Evaluation and evidence
- Run experiment script with one or more actual labelled images. Retain per-sample output and elapsed time. Then run a balanced convenience set of >=5 examples per class if accessible; preferably 20–30 per class. Report sample count, accuracy, per-class recall, confusion matrix and selection method, including failures. This is a smoke test, not new generalization research. Do not claim published test accuracy as local.
- For independent regional validation use group splits by survey/site/time to avoid leakage. Check out-of-distribution photos and manual ROI behavior. Original model training imagery mostly Hawaiian; uncertain transfer to Indian reefs.
- Validate same input twice for near-consistent scores; check expected score sum and finite values. Measure cold start and warm inference separately. Target warm classifier <30s on demo hardware (goal, not guarantee). If too slow, timebox fallback. Retain failure logs.
- Optional attribution: only implement real attention rollout or transformer-specific attribution with method documentation and limitations. Standard CNN Grad-CAM cannot be blindly applied to ViT. Transparent evidence statements are not XAI model attribution. No decorative heatmaps.

## Semester II research plan
Train or fine-tune coral-specific YOLO11 detector from licensed box data; SAM2 prompt masks validated vs expert annotation; curated genus taxonomy with unknown class; multiclass health with disease/dead ground truth; site-separated evaluation (mAP, mask IoU, macro F1, uncertainty/calibration). Treat each as independent deliverable with baseline before cascading. No performance targets represented as achieved.
