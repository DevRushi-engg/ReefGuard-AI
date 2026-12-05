"""Run optional real semantic segmentation; never invent masks."""
import argparse, json, time, hashlib
from pathlib import Path
from vision_common import check_revision, open_image

MODEL='EPFL-ECEO/segformer-b2-finetuned-coralscapes-1024-1024'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--revision',required=True); p.add_argument('--image',type=Path,required=True)
    p.add_argument('--out',type=Path,default=Path('artifacts/segmentation'))
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu'); p.add_argument('--offline',action='store_true')
    p.add_argument('--hard-coral-id',type=int,action='append',default=[])
    a=p.parse_args(); check_revision(a.revision)
    import numpy as np, torch, transformers
    from PIL import Image
    from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
    image=open_image(a.image)
    if image.width * image.height > 4_000_000:
        raise ValueError("For this CPU smoke test, use a scene <=4 MP; resize a copy explicitly first.")
    start=time.perf_counter()
    opts=dict(revision=a.revision,local_files_only=a.offline,trust_remote_code=False)
    processor=SegformerImageProcessor.from_pretrained(MODEL,**opts)
    model=SegformerForSemanticSegmentation.from_pretrained(MODEL,use_safetensors=True,**opts).to(a.device).eval()
    labels={int(k):str(v) for k,v in model.config.id2label.items()}
    if not set(a.hard_coral_id)<=set(labels): raise ValueError('Invalid hard-coral class id')
    load_ms=round((time.perf_counter()-start)*1000,2); t=time.perf_counter()
    inputs=processor(images=image,return_tensors='pt')
    with torch.inference_mode():
        outputs=model(**{k:v.to(a.device) for k,v in inputs.items()})
        mask=processor.post_process_semantic_segmentation(outputs,target_sizes=[(image.height,image.width)])[0].cpu().numpy()
    if mask.shape!=(image.height,image.width): raise ValueError('Unexpected mask dimensions')
    ids,counts=np.unique(mask,return_counts=True)
    if not set(map(int,ids))<=set(labels) or min(ids)<0 or max(ids)>65535: raise ValueError('Unexpected mask classes')
    # Deterministic display palette (not research labels); actual pixels from model.
    palette={int(i):[int((int(i)*53+73)%256),int((int(i)*97+41)%256),int((int(i)*149+109)%256)] for i in ids}
    colors=np.zeros((*mask.shape,3),dtype=np.uint8)
    for i,rgb in palette.items(): colors[mask==i]=rgb
    overlay=Image.blend(image,Image.fromarray(colors),0.45)
    a.out.mkdir(parents=True,exist_ok=True)
    Image.fromarray(mask.astype(np.uint16)).save(a.out/'semantic-mask.png')
    overlay.save(a.out/'overlay.png')
    fraction=None
    if a.hard_coral_id:
        binary=np.isin(mask,a.hard_coral_id); fraction=float(binary.mean())
        Image.fromarray(binary.astype(np.uint8)*255).save(a.out/'hard-coral-mask.png')
    result={'modelId':MODEL,'revision':a.revision,'device':a.device,'loadMs':load_ms,
            'elapsedMs':round((time.perf_counter()-t)*1000,2),'imageSha256':hashlib.sha256(a.image.read_bytes()).hexdigest(),
            'imageSize':[image.width,image.height],'labels':labels,'palette':palette,
            'pixelCounts':{int(i):int(n) for i,n in zip(ids,counts)},'hardCoralIds':a.hard_coral_id,
            'visibleHardCoralFraction':fraction,'torch':torch.__version__,'transformers':transformers.__version__,
            'limitation':'Semantic mask, no colony count; simple resize baseline. Fraction is visible image area only; IDs require expert review.'}
    (a.out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)); print(json.dumps(result,indent=2))

if __name__=='__main__': main()
