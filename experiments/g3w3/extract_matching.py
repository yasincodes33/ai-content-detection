"""Resumable final-layer CLS/AVG extraction using the existing Realis backbone.

No model training, no augmentation and no modification of source image files.
"""
import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,required=True); p.add_argument('--project',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True); p.add_argument('--model',choices=['dinov3_l16','clip_l14'],required=True)
    p.add_argument('--batch',type=int,default=32); p.add_argument('--workers',type=int,default=8)
    p.add_argument('--pilot',type=int,default=0); p.add_argument('--candidate-list',type=Path)
    a=p.parse_args(); sys.path.insert(0,str(a.repo))
    import torch
    from src.features.backbones import Backbone
    from src.features.preprocess import Preprocess,read_rgb,to_tensor
    source=a.repo/'results/g3w3'; candidates=a.candidate_list or source/'w3b/disjoint_real_pools.csv'
    real=pd.read_csv(candidates,usecols=['path','pool']); real['kind']='real'
    qwen=pd.read_csv(source/'w3a/inventory.csv',usecols=['path']); qwen['kind']='ai'; qwen['pool']='unassigned'
    rows=pd.concat([qwen,real],ignore_index=True)
    if a.pilot: rows=rows.sample(a.pilot,random_state=42).sort_index().reset_index(drop=True)
    out=a.out/a.model; out.mkdir(parents=True,exist_ok=True)
    payload=rows.to_csv(index=False).encode(); checksum=hashlib.sha256(payload).hexdigest()
    index=out/'rows.csv'
    if index.is_file() and hashlib.sha256(index.read_bytes()).hexdigest()!=checksum: raise ValueError('Existing feature rows differ')
    index.write_bytes(payload)
    backbone=Backbone(a.model,device='cuda'); prep=Preprocess(res=backbone.spec.res)
    def array(name,shape,dtype):
        path=out/name
        if path.is_file():
            arr=np.load(path,mmap_mode='r+'); assert arr.shape==shape and arr.dtype==dtype; return arr
        return np.lib.format.open_memmap(path,mode='w+',dtype=dtype,shape=shape)
    cls=array('cls.npy',(len(rows),backbone.dim),np.float16)
    avg=array('avg.npy',(len(rows),backbone.dim),np.float16) if a.model=='dinov3_l16' else None
    done=array('done.npy',(len(rows),),np.uint8)
    def decode(i):
        row=rows.iloc[i]; folder='GenImage' if row.kind=='real' else 'Qwen-Image-Bench'
        try: return to_tensor(prep.geometry(read_rgb(a.project/folder/row.path)))
        except (OSError,ValueError): return None
    @torch.inference_mode()
    def forward(x):
        x=x.to('cuda',non_blocking=True).float().div_(255)
        x=((x-backbone._mean)/backbone._std).to(backbone.spec.dtype)
        model=backbone.model(pixel_values=x,output_hidden_states=False)
        tokens=model.last_hidden_state
        if a.model=='clip_l14': tokens=backbone._post_ln(tokens)
        c=torch.nn.functional.normalize(tokens[:,0].float(),dim=-1).half().cpu().numpy()
        v=torch.nn.functional.normalize(tokens[:,1+backbone.n_reg:].float().mean(1),dim=-1).half().cpu().numpy() if avg is not None else None
        return c,v
    start_time=time.monotonic(); completed=0; pending=np.flatnonzero(done==0)
    with ThreadPoolExecutor(max_workers=a.workers) as threads:
        # Bound submitted items to 6 batches to keep decoded images and futures small.
        chunk_size=a.batch*6
        for start in range(0,len(pending),chunk_size):
            section=pending[start:start+chunk_size]; decoded=list(threads.map(decode,section))
            for j in range(0,len(section),a.batch):
                pairs=[(int(i),image) for i,image in zip(section[j:j+a.batch],decoded[j:j+a.batch]) if image is not None]
                failed=[int(i) for i,image in zip(section[j:j+a.batch],decoded[j:j+a.batch]) if image is None]
                if failed: done[failed]=2
                if not pairs: continue
                def infer(part):
                    try:
                        indices=[i for i,_ in part]; c,v=forward(torch.stack([im for _,im in part])); cls[indices]=c
                        if avg is not None: avg[indices]=v
                        done[indices]=1
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        if len(part)==1: raise
                        mid=len(part)//2; infer(part[:mid]); infer(part[mid:])
                infer(pairs); completed+=len(pairs)
            cls.flush(); done.flush()
            if avg is not None: avg.flush()
            if start//chunk_size%8==0 or start+chunk_size>=len(pending):
                print(f'{a.model}: {int((done==1).sum())}/{len(rows)}; {completed/max(time.monotonic()-start_time,1):.1f} img/s; failed {int((done==2).sum())}',flush=True)
    revision=backbone.revision
    if not revision and a.model=='clip_l14':
        from src.config import model_cache
        revision=(Path(model_cache())/'models--openai--clip-vit-large-patch14'/'refs/main').read_text().strip()
    info=dict(model=a.model,revision=revision,preprocess=prep.tag,rows=len(rows),row_sha256=checksum,
              successful=int((done==1).sum()),failed=int((done==2).sum()),new_rows=completed,elapsed_seconds=round(time.monotonic()-start_time,2))
    (out/'protocol.json').write_text(json.dumps(info,indent=2)+'\n'); print(info,flush=True)
    if info['failed']: raise SystemExit('Failed images need review before use')


if __name__=='__main__': main()
