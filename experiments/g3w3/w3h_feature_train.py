import argparse,json,sys
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--features',type=Path,required=True);p.add_argument('--share',type=float,required=True);a=p.parse_args();sys.path[:0]=[str(a.repo),str(a.repo/'experiments/g3w3')];from src.models.mlp import fit_mlp,mlp_scores,save_ensemble,load_ensemble;from src.models.logistic import standardize_inplace;from experiments.g3w.train_mlp_arms import MLP;from w3f_train import metrics_from_scores;from w3f_select import matched_bootstrap
r=pd.read_csv(a.out/'roster.csv');train=r.split.eq('train').to_numpy();old=r.split.eq('oldval').to_numpy();dev=r.split.isin(['select','calibration']).to_numpy();y=r.y.to_numpy();w=np.zeros(train.sum());tr=r[train];
for source,share in [('genimage',1-a.share),('qwen',a.share)]:
 for cls in [0,1]:
  mask=(tr.source.eq(source)&tr.y.eq(cls)).to_numpy();w[mask]=share/2/mask.sum()
w/=w.mean();metrics=[];pred=[];models=a.features/'candidate_models';models.mkdir(exist_ok=True)
for label,model,dim in [('DINO3AVG','dinov3_l16',3072),('DINO3AVG_CLS','dinov3_l16',4096),('CLIP18CLS','clip_l14',1024)]:
 f=a.features/model;assert np.load(f/'done.npy').all();x=np.load(f/'features.npy',mmap_mode='r')[:,:dim];X=np.asarray(x[train],np.float32);mean,std=standardize_inplace(X)
 for seed in [0,1,2]:
  path=models/f'{label}_{seed}.npz'
  if path.exists():fn=load_ensemble(path,device='cuda')
  else:
   net=fit_mlp(X,y[train],w,epochs=8,batch=128,seed=seed,**MLP);save_ensemble(path,[net],mean,std);fn=lambda z:mlp_scores(net,z,mean,std)
  scores=np.asarray(fn(x[dev]),dtype=np.float64);m,_=metrics_from_scores(label,scores,r[dev]);m.update(arm=label,seed=seed,condition='D1',old_genimage_auc=roc_auc_score(y[old],fn(x[old])));metrics.append(m);frame=r[dev][['split','pair_id','prompt_id','model','y']].copy();frame['score']=scores;frame['arm']=label;frame['seed']=seed;frame['condition']='D1';pred.append(frame);print(label,seed,m['macro_ai_recall'],m['select_fpr'],m['old_genimage_auc'],flush=True)
m=pd.DataFrame(metrics);m.to_csv(a.out/'feature_metrics.csv',index=False);pred=pd.concat(pred);pred.to_csv(a.out/'feature_predictions.csv',index=False);s=m.groupby('arm').mean(numeric_only=True);s['eligible']=(s.old_genimage_auc>=s.loc['DINO3AVG','old_genimage_auc']-.003)&(s.select_fpr<=.075);pool=s[s.eligible] if s.eligible.any() else s;winner=pool.macro_ai_recall.idxmax();s.to_csv(a.out/'feature_summary.csv');matched_bootstrap(pred,['DINO3AVG','DINO3AVG_CLS','CLIP18CLS']).to_csv(a.out/'feature_bootstrap.csv',index=False);(a.out/'feature_winner.json').write_text(json.dumps(dict(winner=winner,guard_passed=bool(s.loc[winner,'eligible']),scope='small clean local-only pilot; no legacy extras, no deployment or final selection'),indent=2));print(s.to_string(),winner)

t=m.set_index(['arm','seed']).threshold; records=[]
for (arm,seed),d in pred[pred.split.eq('select')].groupby(['arm','seed']):
    d=d.copy();d['alarm']=d.score.ge(t.loc[arm,seed])
    for k,g in d.groupby('model'):records.append(dict(arm=arm,seed=seed,model=k,ai_recall=g[g.y.eq(1)].alarm.mean(),real_fpr=g[g.y.eq(0)].alarm.mean()))
pd.DataFrame(records).groupby(['arm','model'])[['ai_recall','real_fpr']].mean().to_csv(a.out/'feature_per_model.csv')
