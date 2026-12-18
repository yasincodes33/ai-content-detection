"""W3-G extract only distinct augmentation views; reuse the exact W3-F A0 cache."""
import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd

ARMS=('A1','A2','A1R');KEYS=('L18_avg','L23_avg','L24_avg')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def mmap(path,shape,dtype):
    if path.exists():
        x=np.load(path,mmap_mode='r+');assert x.shape==shape and x.dtype==dtype;return x
    return np.lib.format.open_memmap(path,mode='w+',dtype=dtype,shape=shape)


def index_file(path,rows):
    payload=rows.to_csv(index=False,lineterminator='\n').encode()
    if path.exists() and path.read_bytes()!=payload:raise ValueError('Feature row roster differs from existing cache')
    path.write_bytes(payload)


def extract_train(repo,project,output,features,batch,workers,backbone):
    import torch
    from w3e_augmentation import plan_for,render_views,read_training_image
    froot=repo/'features/g3w3/w3f';rroot=repo/'results/g3w3/w3f';train=pd.read_csv(rroot/'w3f_train_M2.csv').sort_values('path').reset_index(drop=True)
    assert len(train)==7200 and train.path.is_unique and train.split.eq('train').all()
    assert train.y.value_counts().to_dict()=={0:3600,1:3600}
    bounds=pd.read_csv(repo/'results/g3w3/w3e/w3e_shared_bounds.csv').set_index('pair_id').shared_short_bound.to_dict()
    plans=[]
    for row in train.itertuples(index=False):
        for arm in ('A0',*ARMS):plans.append(dict(y=row.y,**plan_for(row,arm,bounds[row.pair_id])))
    pd.DataFrame(plans).groupby(['arm','y']).agg(n=('y','size'),jpeg_rate=('jpeg_applied','mean'),crop_rate=('crop_applied','mean'),rotation_rate=('rotation',lambda x:x.gt(0).mean()),median_retained_crop_area=('area_retained',lambda x:x[x.lt(1)].median()),median_output_short=('output_short','median'),actual_downscale_rate=('scale_ratio',lambda x:x.lt(1).mean())).to_csv(output/'w3g_pilot_augmentation_summary.csv')
    prior=json.loads((froot/'D1/protocol.json').read_text());assert backbone.revision==prior['revision'] and tuple(prior['feature_keys'])==KEYS
    source=pd.read_csv(froot/'D1/rows.csv');old=np.load(froot/'D1/features.npy',mmap_mode='r');old_done=np.load(froot/'D1/done.npy');assert old_done.all();where=pd.Series(np.arange(len(source)),index=source.feature_key);old_ix=where.loc['train|'+train.path].to_numpy();assert np.array_equal(source.iloc[old_ix].sha256.to_numpy(),train.sha256.to_numpy())
    index_file(features/'train_rows.csv',train);values=mmap(features/'train_A1_A2_A1R.npy',(len(train),len(ARMS),2,3072),np.float16);done=mmap(features/'train_done.npy',(len(train),),np.uint8);counts=mmap(features/'train_view_counts.npy',(len(train),3),np.int16)
    pending=np.flatnonzero(done==0);start=time.monotonic();new_count=0
    def render(i):
        row=SimpleNamespace(**train.iloc[i].to_dict());image=read_training_image(project,row);row.width,row.height=image.size;minimum=bounds[row.pair_id]
        arrays={};refs={};a0=render_views(image,plan_for(row,'A0',minimum))
        for v,im in enumerate(a0):
            pixels=np.asarray(im,dtype=np.uint8);key=hashlib.sha256(pixels.tobytes()).digest();refs[key]=('old',v)
        slots=[]
        for arm in ARMS:
            pair=[]
            for im in render_views(image,plan_for(row,arm,minimum)):
                pixels=np.asarray(im,dtype=np.uint8);key=hashlib.sha256(pixels.tobytes()).digest()
                if key not in refs:refs[key]=('new',len(arrays));arrays[key]=pixels
                pair.append(refs[key])
            slots.append(pair)
        return list(arrays.values()),slots
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for offset in range(0,len(pending),batch*2):
            ids=pending[offset:offset+batch*2];results=list(pool.map(render,ids));flat=[(q,j,img) for q,(imgs,slots) in enumerate(results) for j,img in enumerate(imgs)];fresh={}
            for begin in range(0,len(flat),batch):
                part=flat[begin:begin+batch];x=torch.from_numpy(np.stack([i[2] for i in part])).permute(0,3,1,2).contiguous();o=backbone.safe_call(x);matrix=torch.cat([o[k] for k in KEYS],dim=1).cpu().numpy();assert np.isfinite(matrix).all()
                fresh.update({(q,j):v for (q,j,_),v in zip(part,matrix)})
            for q,(i,(imgs,slots)) in enumerate(zip(ids,results)):
                old_reuse=0
                for arm,views in enumerate(slots):
                    for v,(kind,index) in enumerate(views):
                        if kind=='old':values[i,arm,v]=old[old_ix[i],index];old_reuse+=1
                        else:values[i,arm,v]=fresh[q,index]
                counts[i]=[len(imgs),old_reuse,6-len(imgs)-old_reuse]
            values.flush();counts.flush();done[ids]=1;done.flush();new_count+=len(flat)
            if offset%(batch*2*12)==0 or offset+len(ids)>=len(pending):print('W3-G train',int(done.sum()),'/',len(train),'new views/sec',round(new_count/max(time.monotonic()-start,1),2),flush=True)
    assert done.sum()==len(train) and (counts.sum(1)==6).all();report={'rows':len(train),'requested_views':len(train)*6,'new_views':int(counts[:,0].sum()),'A0_reused_views':int(counts[:,1].sum()),'shared_new_views':int(counts[:,2].sum()),'elapsed_this_run_seconds':time.monotonic()-start,'revision':backbone.revision,'feature_sha256':sha(features/'train_A1_A2_A1R.npy'),'rows_sha256':sha(features/'train_rows.csv')};(output/'w3g_train_feature_protocol.json').write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True)


def extract_stress(repo,project,output,features,batch,workers,backbone):
    import torch
    from src.features import transforms as t
    from src.features.preprocess import read_rgb
    froot=repo/'features/g3w3/w3f';rroot=repo/'results/g3w3/w3f';base=pd.read_csv(rroot/'w3f_dev_D1.csv');frames=[];rng=np.random.default_rng(20261219)
    for split in ['select','calibration']:
        ids=np.sort(base[base.split.eq(split)].prompt_id.unique());selected=rng.choice(ids,50,replace=False);frames.append(base[base.split.eq(split)&base.prompt_id.isin(selected)])
    sample=pd.concat(frames,ignore_index=True).sort_values(['split','pair_id','y']);manifest=pd.read_csv(repo/'results/g3w3/w3d/dataset_M2_D1.csv');manifest=manifest[manifest.split.isin(['select','calibration'])];rows=sample.merge(manifest[['pair_id','y','path','sha256','width','height']],on=['pair_id','y'],validate='one_to_one');assert len(rows)==3600 and not rows.split.eq('test').any();rows=rows.reset_index(drop=True);index_file(features/'stress_rows.csv',rows);rows[['pair_id','prompt_id','model','content_domain','y','split','feature_key']].to_csv(output/'w3g_stress_val_rows.csv',index=False)
    names=['jpeg50','scale384'];values=mmap(features/'stress.npy',(len(rows),2,3072),np.float16);done=mmap(features/'stress_done.npy',(len(rows),),np.uint8);pending=np.flatnonzero(done==0);start=time.monotonic();new_count=0
    def render(i):
        row=rows.iloc[i];im=read_rgb(project/row.path);return [np.asarray(t.rc256(t.jpeg(im,50,'4:2:0'))),np.asarray(t.rc256(t.limit_short(im,384)))]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for offset in range(0,len(pending),batch*2):
            ids=pending[offset:offset+batch*2];images=list(pool.map(render,ids));flat=[(int(i),v,im) for i,views in zip(ids,images) for v,im in enumerate(views)]
            for begin in range(0,len(flat),batch):
                part=flat[begin:begin+batch];x=torch.from_numpy(np.stack([v[2] for v in part])).permute(0,3,1,2).contiguous();o=backbone.safe_call(x);matrix=torch.cat([o[k] for k in KEYS],dim=1).cpu().numpy();assert np.isfinite(matrix).all()
                for (i,v,_),feature in zip(part,matrix):values[i,v]=feature
            values.flush();done[ids]=1;done.flush();new_count+=len(flat)
            if offset%(batch*2*12)==0 or offset+len(ids)>=len(pending):print('W3-G stress',int(done.sum()),'/',len(rows),'views/sec',round(new_count/max(time.monotonic()-start,1),2),flush=True)
    report=dict(conditions=names,rows=len(rows),prompts_per_split=50,total_views=len(rows)*2,elapsed_this_run_seconds=time.monotonic()-start,feature_sha256=sha(features/'stress.npy'),rows_sha256=sha(features/'stress_rows.csv'));(output/'w3g_stress_feature_protocol.json').write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,required=True);p.add_argument('--project',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--features',type=Path,required=True);p.add_argument('--batch',type=int,default=32);p.add_argument('--workers',type=int,default=6);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);a.features.mkdir(parents=True,exist_ok=True);sys.path[:0]=[str(a.repo),str(a.repo/'experiments/g3w3')];from src.features.backbones import Backbone
    model=Backbone('dinov3_l16');extract_train(a.repo,a.project,a.out,a.features,a.batch,a.workers,model);extract_stress(a.repo,a.project,a.out,a.features,a.batch,a.workers,model)

if __name__=='__main__':main()
