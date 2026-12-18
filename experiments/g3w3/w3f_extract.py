"""W3-F balanced model-selection pilot, resumable A0/clean DINO 3AVG extraction."""
import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

METHODS=('M0','M1','M2','M3')
KEYS=('L18_avg','L23_avg','L24_avg')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda:stream.read(1024*1024),b''):h.update(part)
    return h.hexdigest()


def choose_prompts(base,n):
    prompts=base.query("split=='train' and y==1").groupby('prompt_id').content_domain.agg(lambda x:x.mode().iloc[0]).reset_index();assert prompts.prompt_id.is_unique
    assert 1<=n<=len(prompts);rng=np.random.default_rng(20261218);groups=list(prompts.groupby('content_domain'));target=np.array([len(g)*n/len(prompts) for _,g in groups]);counts=np.floor(target).astype(int);counts[np.argsort(-(target-counts),kind='stable')[:n-counts.sum()]]+=1
    chosen=[]
    for (_,group),count in zip(groups,counts):chosen.extend(rng.choice(np.sort(group.prompt_id),int(count),replace=False))
    return sorted(map(int,chosen))


def manifests(repo):
    root=repo/'results/g3w3/w3d'; return {m:pd.read_csv(root/f'dataset_{m}_D1.csv') for m in METHODS}


def prepare(repo,out,features,n,mode,winner):
    frames=manifests(repo);base=frames['M2'];selected=choose_prompts(base,n);sample=pd.DataFrame({'prompt_id':selected});sample.to_csv(out/'w3f_train_prompt_sample.csv',index=False)
    sampled={m:frame[frame.split.eq('train')&frame.prompt_id.isin(selected)].copy() for m,frame in frames.items()};assert all(len(f)==36*n for f in sampled.values())
    for m,frame in sampled.items():
        assert frame.query('y==1').groupby('model').size().eq(n).all(); frame[['pair_id','prompt_id','model','content_domain','y','path','source_path','source_sha256','sha256','width','height','split']].to_csv(out/f'w3f_train_{m}.csv',index=False)
    if mode=='D1':
        train_union=pd.concat([f.assign(method=m) for m,f in sampled.items()],ignore_index=True);union=pd.concat([train_union,base[base.split.ne('train')]],ignore_index=True);audit={}
        for key in ['source_path','source_sha256','sha256','pair_id','prompt_id']:
            count=int((union.groupby(key).split.nunique()>1).sum());assert count==0;audit[key+'_cross_split']=count
        ai=train_union[train_union.y.eq(1)];assert ai.groupby('path').method.nunique().eq(4).all();audit.update(common_ai_paths=int(ai.path.nunique()),unique_train_paths=int(train_union.path.nunique()),test_files_opened=0,source_manifest_hashes={m:sha(repo/'results/g3w3/w3d'/f'dataset_{m}_D1.csv') for m in METHODS},g3w2_baseline_sha256=sha(repo/'results/g3w/params_g3w2.npz'));(out/'w3f_split_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
        unique=pd.concat(sampled.values(),ignore_index=True).drop_duplicates('path').sort_values('path').copy();unique['kind']='train';unique['feature_key']='train|'+unique.path
        dev=base[base.split.isin(['select','calibration'])].copy(); dev['kind']='clean';dev['feature_key']='clean|'+dev.path; raw=dev.copy();raw['path']=raw.source_path;raw['sha256']=raw.source_sha256;raw['feature_key']='clean|'+raw.path
        dev[['pair_id','prompt_id','model','content_domain','y','split','feature_key']].assign(format_condition='D1').to_csv(out/'w3f_dev_D1.csv',index=False);raw[['pair_id','prompt_id','model','content_domain','y','split','feature_key']].assign(format_condition='original').to_csv(out/'w3f_dev_original.csv',index=False)
        rows=pd.concat([unique,dev,raw],ignore_index=True).drop_duplicates('feature_key');rows['d2_quality']=0;rows['d2_subsampling']='none'
    else:
        if winner not in METHODS:raise ValueError('Winner required for D2')
        rows=sampled[winner].copy();rows['kind']='train';rows['feature_key']='train|'+rows.path
        dev=base[base.split.isin(['select','calibration'])].copy();dev['kind']='clean';dev['feature_key']='d2clean|'+dev.path
        rows=pd.concat([rows,dev],ignore_index=True)
        profiles=pd.read_csv(repo/'results/g3w3/w3d/d1_joint_profile.csv').query('quality>=30').reset_index(drop=True);prob=profiles['count']/profiles['count'].sum();pairs=rows[['pair_id','split']].drop_duplicates().sort_values('pair_id').reset_index(drop=True);
        for split,seed in [('train',1202),('select',1203),('calibration',1204)]:
            mask=pairs.split.eq(split);rng=np.random.default_rng(seed);ix=rng.choice(len(profiles),int(mask.sum()),p=prob);pairs.loc[mask,'d2_quality']=profiles.quality.iloc[ix].astype(int).to_numpy();pairs.loc[mask,'d2_subsampling']=profiles.subsampling.iloc[ix].to_numpy()
        pairs['d2_quality']=pairs.d2_quality.astype(int);pairs.to_csv(out/'w3f_d2_pair_plan.csv',index=False);rows=rows.merge(pairs,on=['pair_id','split'],validate='many_to_one');dev[['pair_id','prompt_id','model','content_domain','y','split','feature_key']].assign(format_condition='D2').to_csv(out/'w3f_dev_D2.csv',index=False)
    columns=['feature_key','kind','pair_id','path','source_path','sha256','width','height','split','y','d2_quality','d2_subsampling'];rows=rows[columns].sort_values(['kind','feature_key']).reset_index(drop=True);assert rows.feature_key.is_unique and not rows.split.eq('test').any()
    dest=features/('D1' if mode=='D1' else 'D2_'+winner);dest.mkdir(parents=True,exist_ok=True);payload=rows.to_csv(index=False,lineterminator='\n').encode();index=dest/'rows.csv';
    if index.exists() and index.read_bytes()!=payload:raise ValueError('Feature job list changed')
    index.write_bytes(payload);return dest,rows


def extract(repo,project,dest,rows,mode,batch,workers):
    sys.path[:0]=[str(repo),str(repo/'experiments/g3w3')];import torch
    from src.features.backbones import Backbone
    from src.features.preprocess import Preprocess,read_rgb
    from src.features import transforms as transforms
    from w3e_augmentation import plan_for,render_views,read_training_image
    from types import SimpleNamespace
    prep=Preprocess(res=256);bounds=pd.read_csv(repo/'results/g3w3/w3e/w3e_shared_bounds.csv').set_index('pair_id').shared_short_bound.to_dict();size=len(rows)
    def mmap(name,shape,dtype):
        path=dest/name
        if path.exists():
            arr=np.load(path,mmap_mode='r+');assert arr.shape==shape and arr.dtype==dtype;return arr
        return np.lib.format.open_memmap(path,mode='w+',dtype=dtype,shape=shape)
    values=mmap('features.npy',(size,2,3072),np.float16);done=mmap('done.npy',(size,),np.uint8);pending=np.flatnonzero(done==0)
    if not len(pending):print('Already complete',dest,flush=True);return
    backbone=Backbone('dinov3_l16');start=time.monotonic();completed=0;views_done=0
    def render(i):
        row=rows.iloc[i];r=SimpleNamespace(**row.to_dict())
        if r.kind=='clean':
            image=read_rgb(project/r.path)
            if mode=='D2':image=transforms.jpeg(image,int(r.d2_quality),r.d2_subsampling)
            return [np.asarray(prep.geometry(image),dtype=np.uint8)]
        image=read_training_image(project,r)
        if mode=='D2':image=transforms.jpeg(image,int(r.d2_quality),r.d2_subsampling)
        if image.size!=(r.width,r.height):r.width,r.height=image.size
        plan=plan_for(r,'A0',bounds[r.pair_id]);return [np.asarray(v,dtype=np.uint8) for v in render_views(image,plan)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for offset in range(0,len(pending),batch*3):
            ids=pending[offset:offset+batch*3];rendered=list(pool.map(render,ids));flat=[(int(i),j,image) for i,images in zip(ids,rendered) for j,image in enumerate(images)]
            for begin in range(0,len(flat),batch):
                part=flat[begin:begin+batch];x=torch.from_numpy(np.stack([item[2] for item in part])).permute(0,3,1,2).contiguous();out=backbone.safe_call(x);matrix=torch.cat([out[k] for k in KEYS],dim=1).cpu().numpy();assert matrix.shape==(len(part),3072) and np.isfinite(matrix).all()
                for (i,j,_),v in zip(part,matrix):values[i,j]=v
            done[ids]=1;values.flush();done.flush();completed+=len(ids);views_done+=len(flat)
            if offset%(batch*3*12)==0 or offset+len(ids)>=len(pending):print(mode,int(done.sum()),'/',size,'views/sec',round(views_done/max(1,time.monotonic()-start),2),flush=True)
    assert done.sum()==size;protocol=dict(rows=size,total_views=int(rows.kind.eq('train').sum()*2+rows.kind.eq('clean').sum()),elapsed_seconds=time.monotonic()-start,revision=backbone.revision,rows_sha256=sha(dest/'rows.csv'),feature_keys=KEYS,mode=mode,feature_sha256=sha(dest/'features.npy'));(dest/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');print(protocol,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,required=True);p.add_argument('--project',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--features',type=Path,required=True);p.add_argument('--prompts',type=int,default=200);p.add_argument('--mode',choices=['D1','D2'],default='D1');p.add_argument('--winner');p.add_argument('--batch',type=int,default=32);p.add_argument('--workers',type=int,default=6);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);dest,rows=prepare(a.repo,a.out,a.features,a.prompts,a.mode,a.winner);extract(a.repo,a.project,dest,rows,a.mode,a.batch,a.workers)

if __name__=='__main__':main()
