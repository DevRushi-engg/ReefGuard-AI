"""Run real binary patch classification with a pinned NOAA ViT checkpoint."""
import argparse, json, time, hashlib
from pathlib import Path
from vision_common import check_revision, open_image

MODEL='NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1'
LABELS={'CORAL':'Healthy hard coral','CORAL_BL':'Bleached hard coral'}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--revision',required=True); p.add_argument('--image',type=Path,action='append',required=True)
    p.add_argument('--out',type=Path,default=Path('artifacts/health.json'))
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu'); p.add_argument('--offline',action='store_true')
    a=p.parse_args(); check_revision(a.revision)
    import torch, transformers
    from transformers import AutoImageProcessor, AutoModelForImageClassification
    start=time.perf_counter()
    opts=dict(revision=a.revision,local_files_only=a.offline,trust_remote_code=False)
    processor=AutoImageProcessor.from_pretrained(MODEL,**opts)
    model=AutoModelForImageClassification.from_pretrained(MODEL,use_safetensors=True,**opts).to(a.device).eval()
    labels={int(k):v for k,v in model.config.id2label.items()}
    if labels!={0:'CORAL',1:'CORAL_BL'}: raise ValueError('Unexpected classifier label mapping')
    load_ms=round((time.perf_counter()-start)*1000,2); results=[]
    for path in a.image:
        image=open_image(path); t=time.perf_counter()
        inputs=processor(images=image,return_tensors='pt')
        with torch.inference_mode():
            scores=model(**{k:v.to(a.device) for k,v in inputs.items()}).logits.softmax(dim=-1)[0].cpu()
        if scores.shape!=(2,) or not torch.isfinite(scores).all(): raise ValueError('Invalid model output')
        best=int(scores.argmax()); confidence=float(scores[best]); elapsed=round((time.perf_counter()-t)*1000,2)
        item={'image':str(path),'imageSha256':hashlib.sha256(path.read_bytes()).hexdigest(),'rawLabel':labels[best],
              'displayLabel':LABELS[labels[best]],'scores':{labels[i]:float(scores[i]) for i in labels},
              'reviewRequired':confidence<0.70,'threshold':0.70,'elapsedMs':elapsed}
        results.append(item); print(json.dumps(item,indent=2))
    result={'modelId':MODEL,'revision':a.revision,'device':a.device,'loadMs':load_ms,'torch':torch.__version__,
            'transformers':transformers.__version__,'results':results,
            'limitation':'User-supplied hard coral patches only. Scores are not calibrated ecological certainty.'}
    a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps(result,indent=2,allow_nan=False))

if __name__=='__main__': main()
