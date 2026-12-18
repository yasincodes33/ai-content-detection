"""Measure D0/D1 file/codec and RC256 technical-only probes on train/select."""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from scipy.fft import dctn
from scipy.ndimage import gaussian_filter
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, accuracy_score, confusion_matrix
from sklearn.preprocessing import OrdinalEncoder
from prepare_d1 import METHODS, DERIVED_PREFIX, load_manifests


def technical(image):
    rgb=np.asarray(image,dtype=np.float32)/255
    y=.299*rgb[:,:,0]+.587*rgb[:,:,1]+.114*rgb[:,:,2]
    channels=[y,rgb[:,:,0]-y,rgb[:,:,2]-y]
    result={}
    for name,plane in zip(('luma','red_chroma','blue_chroma'),channels):
        dx=np.abs(np.diff(plane,axis=1));dy=np.abs(np.diff(plane,axis=0)); lap=4*plane[1:-1,1:-1]-plane[:-2,1:-1]-plane[2:,1:-1]-plane[1:-1,:-2]-plane[1:-1,2:]
        noise=plane-gaussian_filter(plane,1.0);dct=dctn(plane-plane.mean(),norm='ortho')**2;total=max(float(dct.sum()),1e-10)
        result.update({f'{name}_grad_mean':float((dx.mean()+dy.mean())/2),f'{name}_grad_q90':float((np.quantile(dx,.90)+np.quantile(dy,.90))/2),f'{name}_lap_std':float(lap.std()),f'{name}_noise_std':float(noise.std()),f'{name}_high_dct':float((dct[128:,:].sum()+dct[:128,128:].sum())/total),f'{name}_mid_dct':float((dct[32:128,:128].sum()+dct[:32,32:128].sum())/total),f'{name}_zero_gradient':float(((dx<1/255).mean()+(dy<1/255).mean())/2)})
        for axis,gradient in [('x',dx),('y',dy.T)]:
            offsets=np.array([gradient[:,i::8].mean() for i in range(8)]);den=max(float(offsets.mean()),1e-10)
            result[f'{name}_{axis}_block_phase_max']=float(offsets.max()/den)
            result[f'{name}_{axis}_block_phase_std']=float(offsets.std()/den)
    return result


def extract_pixel(repo,project,derived,out,original,d1,sample):
    sys.path.insert(0,str(repo));from src.features.preprocess import Preprocess
    geometry=Preprocess(mode='rc',res=256,interp='bicubic')
    lookup={}
    for method in METHODS:
        for stage,frame in [('D0',original[method]),('D1',d1[method])]:
            subset=frame[(frame.prompt_id.isin(sample[0])&frame.split.eq('train'))|frame.split.eq('select')]
            for row in subset.itertuples(index=False): lookup[row.path]=row.path
    cache=out/'rc256_features.csv'
    existing=pd.read_csv(cache) if cache.exists() else pd.DataFrame()
    known=set(existing.path) if len(existing) else set()
    if not known.issubset(lookup): raise ValueError('Unexpected cached RC256 paths')
    paths=sorted(set(lookup)-known); result=[]
    def run(path):
        physical=derived/Path(path).relative_to(DERIVED_PREFIX.rstrip('/')) if path.startswith(DERIVED_PREFIX) else project/path
        with Image.open(physical) as im:
            image=geometry.geometry(im.convert('RGB'))
            values=technical(image)
        return dict(path=path,**values)
    with ThreadPoolExecutor(max_workers=5) as pool:
        for start in range(0,len(paths),100):
            result.extend(pool.map(run,paths[start:start+100]))
            if start%1000==0: print('RC256',len(result),'/',len(paths),flush=True)
    features=pd.concat([existing,pd.DataFrame(result)],ignore_index=True);assert features.path.is_unique and len(features)==len(lookup)
    features.to_csv(out/'rc256_features.csv',index=False,float_format='%.8g');return features


def metadata(original,d1,repo,out):
    w=repo/'results/g3w3';ai=pd.read_csv(w/'w3a/inventory.csv',usecols=['path','bytes']);ai.path='Qwen-Image-Bench/'+ai.path
    real=pd.read_csv(w/'w3c/real_candidate_assignment.csv',usecols=['path','bytes']);real.path='GenImage/'+real.path
    derived=pd.read_csv(out/'d1_conversion_index.csv',usecols=['derived_path','bytes']).rename(columns={'derived_path':'path'})
    sizes=pd.concat([ai,real,derived]);assert sizes.path.is_unique
    frames={}
    for method in METHODS:
        for stage,source in [('D0',original[method]),('D1',d1[method])]:
            df=source[source.split.isin(['train','select'])].copy().merge(sizes,on='path',validate='one_to_one')
            assert len(df)==25200
            old_qwen=df.y.eq(1)&df.format.eq('JPEG')&df.quality.isna();df.loc[old_qwen,'quality']=95;df.loc[old_qwen,'subsampling']='4:2:0'
            df['log_bytes_per_pixel']=np.log1p(df.bytes/(df.width*df.height));df['aspect_ratio']=df.width/df.height;df['short_side']=df[['width','height']].min(axis=1);df['long_side']=df[['width','height']].max(axis=1)
            df['format']=df.format.fillna('unknown');df['subsampling']=df.subsampling.fillna('none');df['quality']=df.quality.fillna(-1)
            frames[method,stage]=df
    return frames


def profile_alignment(meta):
    records=[]
    for (method,stage),data in meta.items():
        for split,group in data.groupby('split'):
            values=group.groupby(['y','format','quality','subsampling']).size().unstack('y',fill_value=0)
            distributions=values/values.sum(axis=0)
            q95=group[group.quality.eq(95)&group.subsampling.eq('4:2:0')].groupby('y').size()
            counts=group.groupby('y').size()
            records.append(dict(method=method,stage=stage,split=split,joint_profile_tv=float(.5*(distributions[0]-distributions[1]).abs().sum()),q95_420_real=float(q95.get(0,0)/counts[0]),q95_420_ai=float(q95.get(1,0)/counts[1])))
    return pd.DataFrame(records)

def fit_probe(train,select,features,categorical):
    numeric=[name for name in features if name not in categorical]
    encoder=ColumnTransformer([('category',OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=-1),categorical),('number','passthrough',numeric)])
    x=encoder.fit_transform(train[features]);z=encoder.transform(select[features]);model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,l2_regularization=1,random_state=42).fit(x,train.y)
    return model.predict_proba(z)[:,1]


def report_metrics(predictions):
    records=[]
    for (method,stage,probe),g in predictions.groupby(['method','stage','probe']):
        hard=g.score.ge(.5);tn,fp,fn,tp=confusion_matrix(g.y,hard,labels=[0,1]).ravel()
        records.append(dict(method=method,stage=stage,probe=probe,n=len(g),auc=roc_auc_score(g.y,g.score),balanced_accuracy=balanced_accuracy_score(g.y,hard),accuracy=accuracy_score(g.y,hard),tpr=tp/(tp+fn),fpr=fp/(fp+tn)))
    return pd.DataFrame(records)


def bootstrap(predictions):
    records=[]
    for (method,probe),g in predictions.groupby(['method','probe']):
        wide=g.pivot(index=['prompt_id','pair_id','y'],columns='stage',values='score').reset_index();assert not wide.isna().any().any()
        ids=wide.prompt_id.unique();groups={i:np.flatnonzero(wide.prompt_id.to_numpy()==i) for i in ids};rng=np.random.default_rng(42);y=wide.y.to_numpy();p0=wide.D0.to_numpy();p1=wide.D1.to_numpy();values=[]
        for _ in range(500):
            sample=np.concatenate([groups[i] for i in rng.choice(ids,len(ids),replace=True)]);values.append(roc_auc_score(y[sample],p1[sample])-roc_auc_score(y[sample],p0[sample]))
        records.append(dict(method=method,probe=probe,delta_auc=roc_auc_score(y,p1)-roc_auc_score(y,p0),ci_low=np.quantile(values,.025),ci_high=np.quantile(values,.975)))
    return pd.DataFrame(records)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,required=True);p.add_argument('--project',type=Path,required=True);p.add_argument('--derived',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=a.out
    original=load_manifests(a.repo);d1={m:pd.read_csv(out/f'dataset_{m}_D1.csv') for m in METHODS};meta=metadata(original,d1,a.repo,out);profile_alignment(meta).to_csv(out/'technical_profile_alignment.csv',index=False)
    # Common random 100 train prompt IDs; full fixed select (100 prompts). No calibration/test fitted or scored.
    ids=np.sort(original['M2'].query("split=='train'").prompt_id.unique());sample=(np.random.default_rng(42).choice(ids,100,replace=False),)
    pd.DataFrame({'prompt_id':sorted(sample[0])}).to_csv(out/'rc256_train_prompt_sample.csv',index=False)
    features=extract_pixel(a.repo,a.project,a.derived,out,original,d1,sample)
    assert features.path.is_unique and np.isfinite(features.drop(columns='path')).all().all()
    pixel_cols=[c for c in features if c!='path']; definitions={'format_only':(['format'],['format']), 'codec_only':(['format','quality','subsampling'],['format','subsampling']), 'codec_bpp':(['format','quality','subsampling','log_bytes_per_pixel'],['format','subsampling']),'geometry_only':(['width','height','short_side','long_side','aspect_ratio'],[]),'all_file':(['format','quality','subsampling','width','height','aspect_ratio','log_bytes_per_pixel'],['format','subsampling']),'rc256_pixels':(pixel_cols,[])}
    predictions=[];profiles=[]
    for (method,stage),df in meta.items():
        for (split,y),g in df.groupby(['split','y']):
            profiles.append(dict(method=method,stage=stage,split=split,y=y,n=len(g),png=int(g.format.eq('PNG').sum()),jpeg=int(g.format.eq('JPEG').sum()),q95=int(g.quality.eq(95).sum()),q96=int(g.quality.eq(96).sum()),sub420=int(g.subsampling.eq('4:2:0').sum()),square=int(g.width.eq(g.height).sum()),size1024=int((g.width.eq(1024)&g.height.eq(1024)).sum()),median_short=float(g.short_side.median()),median_bytes_per_pixel=float(np.expm1(g.log_bytes_per_pixel.median()))))
        for probe,(cols,cats) in definitions.items():
            if probe=='rc256_pixels':
                data=df[(df.split.eq('select'))|(df.split.eq('train')&df.prompt_id.isin(sample[0]))].merge(features,on='path',validate='one_to_one');assert len(data)==7200
            else: data=df
            train=data[data.split.eq('train')];select=data[data.split.eq('select')].copy();assert len(select)==3600
            select['score']=fit_probe(train,select,cols,cats);select['method']=method;select['stage']=stage;select['probe']=probe;predictions.append(select[['method','stage','probe','pair_id','prompt_id','y','score']]);print(method,stage,probe,roc_auc_score(select.y,select.score),flush=True)
    pd.DataFrame(profiles).to_csv(out/'technical_profiles.csv',index=False)
    allpred=pd.concat(predictions,ignore_index=True);allpred.to_csv(out/'technical_probe_predictions.csv',index=False,float_format='%.8f');report_metrics(allpred).to_csv(out/'technical_probe_metrics.csv',index=False);bootstrap(allpred).to_csv(out/'technical_probe_bootstrap.csv',index=False)
    original_format=original['M2'].query("split=='select' and y==1")[['pair_id','format']].rename(columns={'format':'original_ai_format'})
    labeled=allpred.merge(original_format,on='pair_id',validate='many_to_one'); groups=[]
    for (method,stage,probe),group in labeled.groupby(['method','stage','probe']):
        for fmt in ['PNG','JPEG']:
            subset=group[group.y.eq(0)|(group.y.eq(1)&group.original_ai_format.eq(fmt))]
            groups.append(dict(method=method,stage=stage,probe=probe,original_ai_format=fmt,n_ai=int(subset.y.sum()),n_real=int(subset.y.eq(0).sum()),auc=roc_auc_score(subset.y,subset.score),tpr=float(subset[subset.y.eq(1)].score.ge(.5).mean())))
    pd.DataFrame(groups).to_csv(out/'technical_probe_original_format.csv',index=False)
    protocol=dict(fit='train only',evaluate='fixed select only',calibration_and_test='no scoring',metadata_train_rows=21600,rc256_train_rows=3600,select_rows=3600,rc256_features=pixel_cols,model='HistGradientBoosting, fixed settings',bootstrap='500 paired prompt-cluster draws, seed 42',warning='RC256 technical features can also capture content/generative signals; source confounding remains and probe scores are not final detector performance')
    (out/'technical_probe_protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')

if __name__=='__main__':main()
