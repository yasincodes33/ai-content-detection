"""W3-F fixed-pilot MLP training and validation; separate candidate artifacts, no deployment."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, roc_curve

METHODS=('M0','M1','M2','M3');SEEDS=(0,1,2);QWEN_SHARE=.0725


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def threshold(scores,labels,fpr=.05):
    real=np.sort(np.asarray(scores,dtype=np.float64)[labels==0]);allowed=int(np.floor(len(real)*fpr+1e-9));return float(np.nextafter(real[len(real)-allowed-1],np.inf))


def feature_index(folder):
    rows=pd.read_csv(folder/'rows.csv');values=np.load(folder/'features.npy',mmap_mode='r');done=np.load(folder/'done.npy');assert len(rows)==len(values)==len(done) and (done==1).all() and rows.feature_key.is_unique
    return values,pd.Series(np.arange(len(rows)),index=rows.feature_key)


def read_views(folder,frame):
    values,lookup=feature_index(folder);keys='train|'+frame.path;ix=lookup.loc[keys].to_numpy();return np.asarray(values[ix]),frame.y.to_numpy()


def read_clean(folder,path):
    frame=pd.read_csv(path);values,lookup=feature_index(folder);ix=lookup.loc[frame.feature_key].to_numpy();return np.asarray(values[ix,0]),frame


def group_weights(labels,source,total):
    weights=np.where(np.asarray(source)=='fodb',2.,1.);y=np.asarray(labels)
    for c in [0,1]:weights[y==c]*=total/2/weights[y==c].sum()
    return weights


def base_data(repo):
    from experiments.g3w.train_mlp_arms import load_new_copies
    copies=load_new_copies('B2t');old=[];labels=[];weights=[];share=(1-QWEN_SHARE)/2
    for c in copies:
        old.extend([c.genimage,c.new]);labels.extend([c.genimage_y,c.new_y]);weights.extend([group_weights(c.genimage_y,np.full(len(c.genimage_y),'genimage'),share/2),group_weights(c.new_y,c.new_source,share/2)])
    x=np.concatenate(old);y=np.concatenate(labels);w=np.concatenate(weights);assert np.isclose(w.sum(),1-QWEN_SHARE)
    return x,y,w,dict(genimage_rows=int(sum(len(c.genimage_y) for c in copies)),extra_rows=int(sum(len(c.new_y) for c in copies)),genimage_share=share,extra_share=share,qwen_share=QWEN_SHARE,extra_sources=pd.Series(copies[0].new_source).value_counts().to_dict())


def train_matrix(old_x,old_y,old_w,new_x,new_y):
    from src.models.logistic import standardize_inplace
    flat=new_x.reshape(-1,new_x.shape[-1]);ly=np.repeat(new_y,2);weights=group_weights(ly,np.full(len(ly),'qwen'),QWEN_SHARE);x=np.empty((len(old_x)+len(flat),old_x.shape[1]),dtype=np.float32);x[:len(old_x)]=old_x;x[len(old_x):]=flat
    y=np.r_[old_y,ly];w=np.r_[old_w,weights];assert np.isclose(w.sum(),1) and np.isclose(w[y==0].sum(),.5);mean,std=standardize_inplace(x);return x,y,w/w.mean(),mean,std


def old_stats(dev,scores,t):
    from experiments.g3w import common as E
    res=E.evaluate(dev,scores);return dict(old_M=res['M'],old_genimage_auc=res['val'],old_reddit_still_auc=res['still'],old_reddit_video_auc=res['video'],old_photo_auc=res['photos'],old_fodb_fpr=float((scores['photos'][dev.photos_source=='fodb']>=t).mean()),old_genimage_fpr=float((scores['val'][dev.val_y==0]>=t).mean()),old_reddit_fpr=float((scores['reddit'][dev.real]>=t).mean()))




def metrics_from_scores(label,scores,frame,cal_t=None):
    cal=frame.split.eq('calibration').to_numpy();sel=frame.split.eq('select').to_numpy();y=frame.y.to_numpy();t=threshold(scores[cal],y[cal]) if cal_t is None else cal_t;pred=scores[sel]>=t;ys=y[sel];selected=frame[sel].copy();selected['score']=scores[sel];selected['alarm']=pred;ai=selected[selected.y.eq(1)];real=selected[selected.y.eq(0)];rev=threshold(scores[sel],ys);cal_tpr=(scores[cal][y[cal]==1]>=rev).mean();fpr,tpr,_=roc_curve(ys,scores[sel]);
    return dict(run=label,threshold=t,cal_fpr=float((scores[cal][y[cal]==0]>=t).mean()),select_fpr=float(real.alarm.mean()),macro_ai_recall=float(ai.groupby('model').alarm.mean().mean()),balanced_accuracy=balanced_accuracy_score(ys,pred),auc=roc_auc_score(ys,scores[sel]),pauc10=roc_auc_score(ys,scores[sel],max_fpr=.1),oracle_tpr5=float(np.interp(.05,fpr,tpr)),swap_macro=float((ai.alarm.mean()+cal_tpr)/2)),selected


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--features',type=Path,required=True);p.add_argument('--mode',choices=['D1','D2'],default='D1');p.add_argument('--winner');a=p.parse_args();sys.path.insert(0,str(a.repo));from experiments.g3w import common as E;from src.models.mlp import fit_mlp,mlp_scores,load_ensemble,save_ensemble
    from experiments.g3w.train_mlp_arms import MLP,EPOCHS_FILE
    out=a.out;feat=a.features;netdir=feat/'candidate_models';netdir.mkdir(parents=True,exist_ok=True);epochs=json.loads(EPOCHS_FILE.read_text());dev=E.load_dev();clean={c:read_clean(feat/'D1',out/f'w3f_dev_{c}.csv') for c in ('D1','original')};
    if a.mode=='D2':clean['D2']=read_clean(feat/('D2_'+a.winner),out/'w3f_dev_D2.csv')
    cache_info=feat/'old_pilot_info.json'
    if cache_info.exists():
        base_info=json.loads(cache_info.read_text());old_x=np.load(feat/'old_pilot_X.npy',mmap_mode='r');old_y=np.load(feat/'old_pilot_y.npy');old_w=np.load(feat/'old_pilot_weights.npy');assert len(old_x)==len(old_y)==len(old_w) and old_x.shape[1]==3072
    else:old_x,old_y,old_w,base_info=base_data(a.repo)
    (out/'w3f_base_training.json').write_text(json.dumps(dict(base_info,epochs=epochs,seeds=SEEDS,architecture=MLP),indent=2,default=int)+'\n');print('old rows',len(old_x),base_info,flush=True)
    arms=list(METHODS) if a.mode=='D1' else [a.winner];assert all(m in METHODS for m in arms)
    if a.mode=='D2':
        for seed in SEEDS:
            model_path=netdir/f'{a.winner}_D1_seed{seed}.npz';fn=load_ensemble(model_path,device='cuda');evaluate_save(out,feat,a.winner+'_D1',seed,fn,dev,clean);del fn
    if a.mode=='D1':
        baseline_path=a.repo/'results/g3w/params_g3w2.npz';ref=load_ensemble(baseline_path,device='cuda');evaluate_save(out,feat,'G3W2',-1,ref,dev,clean);print('Baseline G3W2 recorded',flush=True)
    for method in arms:
        label=f'{method}_{a.mode}';frame=pd.read_csv(out/f'w3f_train_{method}.csv');folder=feat/('D1' if a.mode=='D1' else 'D2_'+method);new_x,new_y=read_views(folder,frame);assert len(new_y)==len(frame) and new_x.shape[1:]==(2,3072)
        x,y,w,mean,std=train_matrix(old_x,old_y,old_w,new_x,new_y);print(label,'train rows',len(y),'new',len(new_y)*2,flush=True)
        for seed in SEEDS:
            run=f'{label}_seed{seed}';model_path=netdir/(run+'.npz');start=time.monotonic()
            if model_path.exists():fn=load_ensemble(model_path,device='cuda')
            else:
                net=fit_mlp(x,y,w,seed=seed,epochs=epochs,**MLP);save_ensemble(model_path,[net],mean,std,arm=label,seed=seed,epochs=epochs);fn=lambda z:mlp_scores(net,z,mean,std)
            result=evaluate_save(out,feat,label,seed,fn,dev,clean);print(run,'macro',result['macro_ai_recall'],'fpr',result['select_fpr'],'old M',result['old_M'],'seconds',round(time.monotonic()-start,2),flush=True)
            del fn
        del x,y,w,new_x


def evaluate_save(out,feat,label,seed,fn,dev,clean):
    run=f'{label}_seed{seed}';records=[];predictions=[];old=dev.score(fn);t_d1=None;primary=None
    for condition in clean:
        features,frame=clean[condition];scores=np.asarray(fn(features),dtype=np.float64);metrics,selected=metrics_from_scores(run,scores,frame);metrics.update(arm=label,seed=seed,condition=condition);metrics.update(old_stats(dev,old,metrics['threshold']));records.append(metrics)
        frame=frame.copy();frame['score']=scores;frame['arm']=label;frame['seed']=seed;frame['condition']=condition;predictions.append(frame[['arm','seed','condition','split','pair_id','prompt_id','model','content_domain','y','score']])
        if condition=='D1':t_d1=metrics['threshold'];primary=metrics
        else:
            transferred,_=metrics_from_scores(run,scores,frame,cal_t=t_d1);transferred.update(arm=label,seed=seed,condition=condition+'_transfer');transferred.update(old_stats(dev,old,t_d1));records.append(transferred)
    pd.DataFrame(records).to_csv(out/f'metrics_{run}.csv',index=False);pd.concat(predictions).to_csv(out/f'predictions_{run}.csv',index=False,float_format='%.9g');np.savez(feat/f'old_scores_{run}.npz',**old);return primary

if __name__=='__main__':main()
