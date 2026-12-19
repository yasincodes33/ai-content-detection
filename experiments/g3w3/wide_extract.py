"""Verify cached DINO view parity; reuse only exact-enough origin groups and extract others."""
import argparse,hashlib,json,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd
from wide_replay import Replay

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--project',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--features',type=Path,required=True);p.add_argument('--cache',type=Path,required=True);p.add_argument('--model',choices=['dino','clip'],required=True);a=p.parse_args();sys.path[:0]=[str(a.repo),str(a.repo/'experiments/g3w3')];import torch
 from src.features.backbones import Backbone
 from src.features.preprocess import Preprocess
 rows=pd.read_csv(a.out/'roster.csv');replay=Replay(a.repo,a.project,a.cache,rows);model=Backbone('dinov3_l16' if a.model=='dino' else 'clip_l14');prep=Preprocess(res=model.spec.res);keys=['L18_avg','L23_avg','L24_avg'] if a.model=='dino' else ['L18_cls'];dim=len(keys)*1024
 dest=a.features/f'{a.model}.npy';donepath=a.features/f'{a.model}_done.npy';x=np.load(dest,mmap_mode='r+') if dest.exists() else np.lib.format.open_memmap(dest,mode='w+',dtype=np.float16,shape=(len(rows),2,dim));done=np.load(donepath,mmap_mode='r+') if donepath.exists() else np.lib.format.open_memmap(donepath,mode='w+',dtype=np.uint8,shape=(len(rows),));a.features.mkdir(exist_ok=True)
 def forward(ims):
  z=torch.from_numpy(np.stack(ims)).permute(0,3,1,2).contiguous();o=model.safe_call(z);f=torch.cat([o[k] for k in keys],1).cpu().numpy();assert np.isfinite(f).all();return f
 def render(i):return [np.asarray(prep.geometry(im)) for im in replay.native(next(rows.iloc[[i]].itertuples(index=False)))]
 start=time.monotonic();reused=0;checks=[]
 if a.model=='dino':
  # Previous partial extraction used a different legacy train recipe; reset only origin groups whose parity fails.
  rng=np.random.default_rng(42)
  for origin,g in rows.groupby('origin'):
   chosen=rng.choice(g.index,min(12,len(g)),replace=False);ims=[];expected=[]
   for i in chosen:
    ims.extend(render(i));expected.extend(replay.cached(next(rows.iloc[[i]].itertuples(index=False))))
   actual=np.concatenate([forward(ims[k:k+32]) for k in range(0,len(ims),32)]).astype(np.float32);expected=np.asarray(expected,np.float32);cos=(actual*expected).sum(1)/np.maximum(np.linalg.norm(actual,axis=1)*np.linalg.norm(expected,axis=1),1e-12);maxdiff=float(np.abs(actual-expected).max());ok=bool(cos.min()>.9999 and maxdiff<.025);checks.append(dict(origin=origin,views=len(ims),min_cos=float(cos.min()),max_abs_diff=maxdiff,reuse=ok));print(checks[-1],flush=True)
   if ok:
    for i in g.index:
     v=replay.cached(next(rows.iloc[[i]].itertuples(index=False)));x[i,:len(v)]=v;done[i]=1
    reused+=len(g)
   else:done[g.index]=0
   x.flush();done.flush()
  pd.DataFrame(checks).to_csv(a.out/'dino_cache_parity.csv',index=False)
 if a.model=='clip':
  h=a.repo/'results/g3w3/w3h/feature';hrows=pd.read_csv(h/'roster.csv');hval=hrows[hrows.split.ne('train')];hv=np.load(a.repo/'features/g3w3/w3h/feature/clip_l14/features.npy',mmap_mode='r');index=pd.Series(hval.index.to_numpy(),index=hval.path);candidates=rows[rows.split.ne('train')&rows.raw_path.isin(index.index)]
  sample=candidates.sample(min(32,len(candidates)),random_state=42);actual=forward([render(i)[0] for i in sample.index]).astype(np.float32);expected=np.asarray(hv[index.loc[sample.raw_path]],dtype=np.float32);cos=(actual*expected).sum(1)/np.maximum(np.linalg.norm(actual,axis=1)*np.linalg.norm(expected,axis=1),1e-12);ok=bool(cos.min()>.9999 and np.abs(actual-expected).max()<.025);(a.out/'clip_cache_parity.json').write_text(json.dumps(dict(rows=len(candidates),sample=len(sample),min_cos=float(cos.min()),max_abs_diff=float(np.abs(actual-expected).max()),reuse=ok),indent=2));print('CLIP clean cache',len(candidates),ok,flush=True)
  if ok:
   x[candidates.index,0]=hv[index.loc[candidates.raw_path]];done[candidates.index]=1;reused+=len(candidates);x.flush();done.flush()
 pending=np.flatnonzero(done==0);views=0
 with ThreadPoolExecutor(max_workers=6) as pool:
  for offset in range(0,len(pending),96):
   ids=pending[offset:offset+96];imgs=list(pool.map(render,ids));flat=[(int(i),j,v) for i,ims in zip(ids,imgs) for j,v in enumerate(ims)]
   for k in range(0,len(flat),32):
    batch=flat[k:k+32];f=forward([v for _,_,v in batch]);
    for (i,j,_),v in zip(batch,f):x[i,j]=v
   x.flush();done[ids]=1;done.flush();views+=len(flat)
   if offset%1152==0 or offset+len(ids)>=len(pending):print(a.model,int(done.sum()),len(rows),'views/sec',round(views/max(time.monotonic()-start,1),2),flush=True)
 assert done.all();report=dict(model=a.model,rows=len(rows),new_views=views,reused_rows=reused,revision=model.revision,features=keys,seconds=time.monotonic()-start,roster_sha256=sha(a.out/'roster.csv'),feature_sha256=sha(dest));(a.out/f'{a.model}_protocol.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
if __name__=='__main__':main()
