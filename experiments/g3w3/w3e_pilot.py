"""W3-E full manifest plan audit and small actual render/backbone throughput pilot."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from w3e_augmentation import ARMS,shared_bounds,plan_for,render_views,read_training_image

METHODS=('M0','M1','M2','M3')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,required=True);p.add_argument('--project',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--batch',type=int,default=24);a=p.parse_args();out=a.out;out.mkdir(parents=True,exist_ok=True);sys.path.insert(0,str(a.repo));source=a.repo/'results/g3w3/w3d'
    manifests={m:pd.read_csv(source/f'dataset_{m}_D1.csv') for m in METHODS};bounds=shared_bounds(manifests);pd.DataFrame(sorted(bounds.items()),columns=['pair_id','shared_short_bound']).to_csv(out/'w3e_shared_bounds.csv',index=False)
    tables=[];pilot_records=[];gpu_images=[];gpu_keys=[];rng=np.random.default_rng(42);base=manifests['M2'].query("split=='train' and y==1");samples=set()
    for _,group in base.groupby('model'):samples.update(rng.choice(group.pair_id,2,replace=False))
    pd.DataFrame({'pair_id':sorted(samples)}).to_csv(out/'w3e_render_pilot_pairs.csv',index=False)
    for method,manifest in manifests.items():
        rows=manifest[manifest.split.eq('train')];records=[]
        for row in rows.itertuples(index=False):
            for arm in ARMS:
                plan=plan_for(row,arm,bounds[row.pair_id]);records.append(dict(method=method,pair_id=row.pair_id,y=row.y,source_path=row.source_path,**plan))
                if row.pair_id not in samples:continue
                upright=read_training_image(a.project,row)
                if upright.size!=(row.width,row.height):
                    # Rotated EXIF may swap dimensions; use actual upright dimensions, common short bound is invariant.
                    row=row._replace(width=upright.width,height=upright.height);plan=plan_for(row,arm,bounds[row.pair_id])
                start=time.perf_counter();first,second=render_views(upright,plan);elapsed=time.perf_counter()-start
                assert first.size==second.size==(256,256)
                arrays=[np.asarray(first),np.asarray(second)];hashes=[hashlib.sha256(x.tobytes()).hexdigest() for x in arrays]
                pilot_records.append(dict(method=method,arm=arm,pair_id=row.pair_id,y=row.y,source_path=row.source_path,view1_hash=hashes[0],view2_hash=hashes[1],render_ms=elapsed*1000))
                if method=='M2' and arm=='A0':gpu_images.extend(arrays);gpu_keys.extend([(row.pair_id,row.y,1),(row.pair_id,row.y,2)])
        table=pd.DataFrame(records);tables.append(table);print('planned',method,len(table),flush=True)
    plans=pd.concat(tables,ignore_index=True);summary=plans.groupby(['method','arm','y']).agg(rows=('y','size'),jpeg_rate=('jpeg_applied','mean'),crop_selected=('branch',lambda x:x.eq('crop').mean()),crop_rate=('crop_applied','mean'),rotation_rate=('rotation',lambda x:x.gt(0).mean()),scale_gate_rate=('scale_target',lambda x:x.gt(0).mean()),actual_downscale_rate=('scale_ratio',lambda x:x.lt(1).mean()),median_scale_ratio=('scale_ratio','median'),mean_retained_crop_area=('area_retained',lambda v:float(v[v.lt(1)].mean())),median_retained_crop_area=('area_retained',lambda v:float(v[v.lt(1)].median())),median_output_short=('output_short','median')).reset_index();summary.to_csv(out/'w3e_plan_summary.csv',index=False)
    # Pair-level synchronization invariants and cross-method identical AI plans.
    paired=plans[plans.arm.ne('A0')];g=paired.groupby(['method','arm','pair_id']);assert g.size().eq(2).all();assert g[['jpeg_applied','jpeg_quality','branch','crop_applied','rotation','scale_target']].nunique().max().max()==1
    common=plans[plans.y.eq(1)].groupby(['arm','pair_id']);assert common[['jpeg_applied','jpeg_quality','branch','crop_side','crop_left','crop_top','rotation','scale_target']].nunique().max().max()==1
    pilots=pd.DataFrame(pilot_records);pilots.to_csv(out/'w3e_render_pilot.csv',index=False);assert pilots[pilots.y.eq(1)].groupby(['arm','pair_id'])[['view1_hash','view2_hash']].nunique().max().max()==1
    # Benchmark the actual W2 3-AVG features on new A0 views, no classifier training.
    import torch
    from src.features.backbones import Backbone
    if not torch.cuda.is_available():raise RuntimeError('GPU speed pilot needs CUDA')
    backbone=Backbone('dinov3_l16');keys=('L18_avg','L23_avg','L24_avg');features=[];torch.cuda.synchronize();start=time.perf_counter()
    for offset in range(0,len(gpu_images),a.batch):
        x=torch.from_numpy(np.stack(gpu_images[offset:offset+a.batch])).permute(0,3,1,2).contiguous();output=backbone.safe_call(x);features.append(torch.cat([output[k] for k in keys],dim=1).cpu().numpy())
    torch.cuda.synchronize();seconds=time.perf_counter()-start;matrix=np.concatenate(features);assert matrix.shape==(len(gpu_images),3072) and np.isfinite(matrix).all();np.save(out/'w3e_feature_pilot.npy',matrix.astype(np.float16));pd.DataFrame(gpu_keys,columns=['pair_id','y','view']).to_csv(out/'w3e_feature_pilot_rows.csv',index=False)
    report=dict(arms=ARMS,train_rows_per_method=21600,planned_rows=len(plans),rendered_images=len(pilots)*2,common_ai_hashes=True,paired_sync=True,calibration_test_opened=False,render_ms_mean=float(pilots.render_ms.mean()),gpu_views=len(matrix),gpu_seconds=seconds,gpu_views_per_second=len(matrix)/seconds,features_shape=list(matrix.shape),feature_recipe=list(keys),backbone_revision=backbone.revision,augmentation_seed=42,d1_manifests_sha256={m:hashlib.sha256((source/f'dataset_{m}_D1.csv').read_bytes()).hexdigest() for m in METHODS},baseline_for_w3f='A0',data='D1 manifests; D2 pilot does not overwrite data')
    (out/'w3e_summary.json').write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True)

if __name__=='__main__':main()
