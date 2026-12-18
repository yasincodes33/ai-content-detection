"""W3-G train A1/A2/A1R on exact W3-F M2 pilot; reuse A0 and G3-W2 weights."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

ARMS=('A0','A1','A2','A1R');SEEDS=(0,1,2)


def evaluate(out,feat,label,seed,fn,dev,clean,stats_fn,metrics_fn):
    old=dev.score(fn);records=[];predictions=[];primary=None;t_clean=None
    assert 'D1' in clean
    for condition in ['D1',*[k for k in clean if k!='D1']]:
        features,frame=clean[condition]
        scores=np.asarray(fn(features),dtype=np.float64);row,_=metrics_fn(f'{label}_seed{seed}',scores,frame);row.update(arm=label,seed=seed,condition=condition);row.update(stats_fn(dev,old,row['threshold']));records.append(row)
        frame=frame.copy();frame['score']=scores;frame['arm']=label;frame['seed']=seed;frame['condition']=condition;predictions.append(frame[['arm','seed','condition','split','pair_id','prompt_id','model','content_domain','y','score']])
        if condition=='D1':t_clean=row['threshold'];primary=row
        else:
            transfer,_=metrics_fn(f'{label}_seed{seed}',scores,frame,cal_t=t_clean);transfer.update(arm=label,seed=seed,condition=condition+'_transfer');transfer.update(stats_fn(dev,old,t_clean));records.append(transfer)
    pd.DataFrame(records).to_csv(out/f'metrics_{label}_seed{seed}.csv',index=False);pd.concat(predictions).to_csv(out/f'predictions_{label}_seed{seed}.csv',index=False,float_format='%.9g');np.savez(feat/f'old_scores_{label}_seed{seed}.npz',**old);return primary


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--features',type=Path,required=True);a=p.parse_args();sys.path[:0]=[str(a.repo),str(a.repo/'experiments/g3w3')]
    from w3f_train import read_clean,train_matrix,metrics_from_scores,old_stats
    from src.models.mlp import fit_mlp,mlp_scores,load_ensemble,save_ensemble
    from experiments.g3w import common as E
    from experiments.g3w.train_mlp_arms import MLP,EPOCHS_FILE
    r=a.repo/'results/g3w3/w3f';f=a.repo/'features/g3w3/w3f';out=a.out;features=a.features;netdir=features/'candidate_models';netdir.mkdir(parents=True,exist_ok=True);dev=E.load_dev();epochs=json.loads(EPOCHS_FILE.read_text());clean={c:read_clean(f/'D1',r/f'w3f_dev_{c}.csv') for c in ['D1','original']};clean['D2']=read_clean(f/'D2_M2',r/'w3f_dev_D2.csv')
    stress=np.load(features/'stress.npy',mmap_mode='r');stress_rows=pd.read_csv(features/'stress_rows.csv');assert len(stress_rows)==len(stress) and np.load(features/'stress_done.npy').all();clean['jpeg50']=(stress[:,0],stress_rows);clean['scale384']=(stress[:,1],stress_rows)
    old_x=np.load(f/'old_pilot_X.npy',mmap_mode='r');old_y=np.load(f/'old_pilot_y.npy');old_w=np.load(f/'old_pilot_weights.npy');base=json.loads((f/'old_pilot_info.json').read_text());(out/'w3g_base_training.json').write_text(json.dumps(dict(base,epochs=epochs,seeds=SEEDS,architecture=MLP),indent=2)+'\n')
    train=pd.read_csv(features/'train_rows.csv');original=pd.read_csv(r/'w3f_train_M2.csv');assert set(train.path)==set(original.path);values=np.load(features/'train_A1_A2_A1R.npy',mmap_mode='r');assert np.load(features/'train_done.npy').all() and len(values)==len(train)
    # W3-F's training order must be preserved verbatim for all three seeds.
    ix=pd.Series(np.arange(len(train)),index=train.path).loc[original.path].to_numpy();assert np.array_equal(train.iloc[ix].y.to_numpy(),original.y.to_numpy());y0=original.y.to_numpy();hashes=pd.read_csv(r/'w3f_candidate_model_hashes.csv').set_index('file').sha256
    reference=load_ensemble(a.repo/'results/g3w/params_g3w2.npz',device='cuda');evaluate(out,features,'G3W2',-1,reference,dev,clean,old_stats,metrics_from_scores);del reference
    for seed in SEEDS:
        model=f/'candidate_models'/f'M2_D1_seed{seed}.npz';assert hashlib.sha256(model.read_bytes()).hexdigest()==hashes.loc[model.name];fn=load_ensemble(model,device='cuda');metrics=evaluate(out,features,'A0',seed,fn,dev,clean,old_stats,metrics_from_scores);old=pd.read_csv(r/f'metrics_M2_D1_seed{seed}.csv').query("condition=='D1'").iloc[0]
        for key in ['macro_ai_recall','select_fpr','auc','old_M','old_genimage_auc']:assert abs(metrics[key]-old[key])<1e-6,(key,metrics[key],old[key])
        print('A0 reused',seed,metrics['macro_ai_recall'],metrics['select_fpr'],flush=True);del fn
    for i,arm in enumerate(ARMS[1:]):
        new=np.asarray(values[ix,i]);x,y,w,mean,std=train_matrix(old_x,old_y,old_w,new,y0);print('train',arm,len(y),flush=True)
        for seed in SEEDS:
            path=netdir/f'{arm}_seed{seed}.npz';start=time.monotonic()
            if path.exists():fn=load_ensemble(path,device='cuda')
            else:
                net=fit_mlp(x,y,w,seed=seed,epochs=epochs,**MLP);save_ensemble(path,[net],mean,std,arm=arm,seed=seed,epochs=epochs);fn=lambda z:mlp_scores(net,z,mean,std)
            metrics=evaluate(out,features,arm,seed,fn,dev,clean,old_stats,metrics_from_scores);print(arm,seed,'recall',metrics['macro_ai_recall'],'FPR',metrics['select_fpr'],'old M',metrics['old_M'],'seconds',round(time.monotonic()-start,2),flush=True);del fn
        del x,y,w,new

if __name__=='__main__':main()
