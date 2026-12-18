"""Small D2: re-encode both D1 pair members with one shared JPEG profile, in memory."""
import argparse
import hashlib
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, JpegImagePlugin
from sklearn.metrics import roc_auc_score
from skimage.metrics import structural_similarity
from prepare_d1 import load_manifests, METHODS, SAMPLING
from probe_d0_d1 import metadata, technical, fit_probe, report_metrics

PILOT_METHODS=('M2','M3')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,required=True);p.add_argument('--project',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=a.out;out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(a.repo));from src.features.preprocess import Preprocess
    prep=Preprocess(mode='rc',res=256,interp='bicubic');source=a.repo/'results/g3w3/w3d'
    raw=load_manifests(a.repo);d1={m:pd.read_csv(source/f'dataset_{m}_D1.csv') for m in METHODS};meta=metadata(raw,d1,a.repo,source)
    train_ids=pd.read_csv(source/'rc256_train_prompt_sample.csv').prompt_id.to_numpy();select_ids=np.sort(raw['M2'].query("split=='select'").prompt_id.unique());rng=np.random.default_rng(1202)
    chosen={'train':rng.choice(train_ids,60,replace=False),'select':rng.choice(select_ids,40,replace=False)}
    sample=pd.DataFrame([(split,int(pid)) for split,ids in chosen.items() for pid in sorted(ids)],columns=['split','prompt_id']);sample.to_csv(out/'d2_prompt_sample.csv',index=False)
    frames={m:meta[m,'D1'].merge(sample,on=['split','prompt_id'],validate='many_to_one') for m in PILOT_METHODS}
    assert all(len(x)==3600 for x in frames.values())
    profiles=pd.read_csv(source/'d1_joint_profile.csv').query('quality>=30').copy();profiles['probability']=profiles['count']/profiles['count'].sum();pairs=frames['M2'][['pair_id','split']].drop_duplicates().sort_values('pair_id').reset_index(drop=True)
    picked=rng.choice(len(profiles),len(pairs),p=profiles.probability.to_numpy());pairs['d2_quality']=profiles.quality.iloc[picked].astype(int).to_numpy();pairs['d2_subsampling']=profiles.subsampling.iloc[picked].to_numpy();pairs.to_csv(out/'d2_pair_plan.csv',index=False)
    joined=pd.concat([x.assign(method=m) for m,x in frames.items()],ignore_index=True).merge(pairs,on=['pair_id','split'],validate='many_to_one')
    work=joined[['pair_id','path','d2_quality','d2_subsampling']].drop_duplicates().sort_values(['pair_id','path']).reset_index(drop=True);results=[]
    def apply(row):
        with Image.open(a.project/row.path) as im: image=im.convert('RGB')
        buf=io.BytesIO();image.save(buf,format='JPEG',quality=int(row.d2_quality),subsampling=SAMPLING[row.d2_subsampling]);encoded=buf.getvalue()
        with Image.open(io.BytesIO(encoded)) as jpg:
            assert jpg.format=='JPEG' and image.size==jpg.size and JpegImagePlugin.get_sampling(jpg)==SAMPLING[row.d2_subsampling];converted=jpg.convert('RGB')
        old=prep.geometry(image);new=prep.geometry(converted);x=np.asarray(old,dtype=np.float32);y=np.asarray(new,dtype=np.float32);mse=float(np.mean((x-y)**2));psnr=float(10*np.log10(255**2/max(mse,1e-12)));ssim=float(structural_similarity(np.asarray(old.convert('L')),np.asarray(new.convert('L')),data_range=255))
        return dict(pair_id=row.pair_id,path=row.path,d2_bytes=len(encoded),rc256_psnr=psnr,rc256_ssim=ssim,**technical(new))
    with ThreadPoolExecutor(max_workers=5) as pool:
        for start in range(0,len(work),100):
            results.extend(pool.map(apply,work.iloc[start:start+100].itertuples(index=False)))
            if start%1000==0:print('D2',len(results),'/',len(work),flush=True)
    processed=pd.DataFrame(results);processed.to_csv(out/'d2_pixel_quality_features.csv',index=False,float_format='%.8g');pixel_columns=[c for c in processed if c not in ['pair_id','path','d2_bytes','rc256_psnr','rc256_ssim']]
    combined=joined.merge(processed,on=['pair_id','path'],validate='many_to_one');quality=combined[['method','pair_id','split','prompt_id','y','path','d2_quality','d2_subsampling','rc256_psnr','rc256_ssim']];quality.to_csv(out/'d2_quality_rows.csv',index=False)
    quality.groupby(['method','split','y']).agg(n=('y','size'),psnr_mean=('rc256_psnr','mean'),psnr_median=('rc256_psnr','median'),ssim_mean=('rc256_ssim','mean'),ssim_p05=('rc256_ssim',lambda x:x.quantile(.05))).to_csv(out/'d2_quality_summary.csv')
    d1_pixels=pd.read_csv(source/'rc256_features.csv');predictions=[]
    definitions={'format_only':(['format'],['format']),'codec_only':(['format','quality','subsampling'],['format','subsampling']),'codec_bpp':(['format','quality','subsampling','log_bytes_per_pixel'],['format','subsampling']),'geometry_only':(['width','height','short_side','long_side','aspect_ratio'],[]),'rc256_pixels':(pixel_columns,[])}
    for m in PILOT_METHODS:
        first=frames[m].merge(d1_pixels,on='path',validate='one_to_one');second=combined[combined.method.eq(m)].copy();second['quality']=second.d2_quality;second['subsampling']=second.d2_subsampling;second['log_bytes_per_pixel']=np.log1p(second.d2_bytes/(second.width*second.height));assert len(first)==len(second)==3600
        for stage,frame in [('D1',first),('D2',second)]:
            for probe,(cols,cats) in definitions.items():
                train=frame[frame.split.eq('train')];select=frame[frame.split.eq('select')].copy();select['score']=fit_probe(train,select,cols,cats);select['method']=m;select['stage']=stage;select['probe']=probe;predictions.append(select[['method','stage','probe','pair_id','prompt_id','y','score']]);print(m,stage,probe,roc_auc_score(select.y,select.score),flush=True)
    pred=pd.concat(predictions,ignore_index=True);pred.to_csv(out/'d2_predictions.csv',index=False,float_format='%.8f');report_metrics(pred).to_csv(out/'d2_metrics.csv',index=False)
    boot=[]
    for (m,probe),g in pred.groupby(['method','probe']):
        wide=g.pivot(index=['prompt_id','pair_id','y'],columns='stage',values='score').reset_index();ids=wide.prompt_id.unique();groups={i:np.flatnonzero(wide.prompt_id.to_numpy()==i) for i in ids};y=wide.y.to_numpy();d1v=wide.D1.to_numpy();d2v=wide.D2.to_numpy();gen=np.random.default_rng(42);values=[]
        for _ in range(500):
            ix=np.concatenate([groups[i] for i in gen.choice(ids,len(ids),replace=True)]);values.append(roc_auc_score(y[ix],d2v[ix])-roc_auc_score(y[ix],d1v[ix]))
        boot.append(dict(method=m,probe=probe,delta_auc=roc_auc_score(y,d2v)-roc_auc_score(y,d1v),ci_low=np.quantile(values,.025),ci_high=np.quantile(values,.975)))
    pd.DataFrame(boot).to_csv(out/'d2_bootstrap.csv',index=False)
    (out/'d2_protocol.json').write_text(json.dumps(dict(methods=PILOT_METHODS,train_prompts=60,select_prompts=40,train_rows_per_method=2160,select_rows_per_method=1440,unique_pair_path_reencodes=len(work),quality_min=30,profile='joint training-only D1 pool with Q>=30; paired draws across methods',d1_manifests_sha256={m:hashlib.sha256((source/f'dataset_{m}_D1.csv').read_bytes()).hexdigest() for m in PILOT_METHODS},dimensions_preserved=True,test_and_calibration_opened=False,derived_files_written=False,selection_rule='Compare codec and RC256 technical probe, paired uncertainty and fidelity; no detector performance assertion.'),indent=2)+'\n')

if __name__=='__main__':main()
