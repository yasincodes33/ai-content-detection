"""Fixed clean feature-family pilot on locally available balanced development sources."""
import argparse,hashlib,json,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd


def roster(repo,out):
 p=out/'roster.csv';g=pd.read_csv(repo/'results/g3w/genimage_64k.csv');v=pd.read_csv(repo/'configs/splits/v2_val_sel.csv');q=pd.read_csv(repo/'results/g3w3/w3f/w3f_train_M2.csv');d=pd.read_csv(repo/'results/g3w3/w3d/dataset_M2_D1.csv');rng=np.random.default_rng(42)
 selected=rng.choice(np.sort(q.prompt_id.unique()),50,replace=False);q=q[q.prompt_id.isin(selected)].copy();q['source']='qwen';d=d[d.split.isin(['select','calibration'])].copy();d['source']='qwen'
 parts=[q,d]
 for frame,split,label in [(g,'train','y'),(v,'oldval','label')]:
  rows=pd.concat([x.sample(1024,random_state=42) for _,x in frame.groupby(label)]).copy();rows['y']=rows[label];rows['split']=split;rows['source']='genimage';rows['path']='GenImage/'+rows.path;rows['pair_id']=rows.path;rows['prompt_id']=-1;rows['model']='genimage';parts.append(rows)
 rows=pd.concat([x[['path','split','y','source','pair_id','prompt_id','model']] for x in parts],ignore_index=True).sort_values(['split','path']).reset_index(drop=True);assert rows.path.is_unique and not rows.split.eq('test').any();payload=rows.to_csv(index=False,lineterminator='\n').encode()
 if p.exists():assert p.read_bytes()==payload
 else:p.write_bytes(payload)
 return rows


def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--project',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--features',type=Path,required=True);p.add_argument('--model',choices=['dinov3_l16','clip_l14'],required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);sys.path.insert(0,str(a.repo));import torch
 from src.features.backbones import Backbone
 from src.features.preprocess import Preprocess,read_rgb
 rows=roster(a.repo,a.out);dest=a.features/a.model;dest.mkdir(parents=True,exist_ok=True);keys=['L18_avg','L23_avg','L24_avg','L24_cls'] if a.model=='dinov3_l16' else ['L18_cls'];dim=len(keys)*1024
 def mm(name,shape,dtype):
  path=dest/name
  return np.load(path,mmap_mode='r+') if path.exists() else np.lib.format.open_memmap(path,mode='w+',dtype=dtype,shape=shape)
 x=mm('features.npy',(len(rows),dim),np.float16);done=mm('done.npy',(len(rows),),np.uint8);backbone=Backbone(a.model);prep=Preprocess(res=backbone.spec.res);pending=np.flatnonzero(done==0);start=time.monotonic()
 def render(i):return np.asarray(prep.geometry(read_rgb(a.project/rows.iloc[i].path)))
 with ThreadPoolExecutor(max_workers=6) as pool:
  for offset in range(0,len(pending),32*4):
   ix=pending[offset:offset+128];images=list(pool.map(render,ix))
   for j in range(0,len(ix),32):
    part=ix[j:j+32];batch=torch.from_numpy(np.stack(images[j:j+32])).permute(0,3,1,2).contiguous();o=backbone.safe_call(batch);val=torch.cat([o[k] for k in keys],1).cpu().numpy();assert np.isfinite(val).all();x[part]=val
   x.flush();done[ix]=1;done.flush()
   if offset%1280==0:print(a.model,int(done.sum()),len(rows),flush=True)
 assert done.all();report=dict(rows=len(rows),counts=rows.split.value_counts().to_dict(),features=keys,revision=backbone.revision,seconds=time.monotonic()-start,roster_sha256=hashlib.sha256((a.out/'roster.csv').read_bytes()).hexdigest(),feature_sha256=hashlib.sha256((dest/'features.npy').read_bytes()).hexdigest(),view='clean anchor only; no old extras or augmentation in feature comparison');(a.out/f'{a.model}_protocol.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
if __name__=='__main__':main()
