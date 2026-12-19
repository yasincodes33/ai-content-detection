"""Wide matched backbone x classifier factorial; no test or deployment."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score

def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--features',type=Path,required=True);a=p.parse_args();sys.path[:0]=[str(a.repo),str(a.repo/'experiments/g3w3')];from src.models.logistic import standardize_inplace,fit_logistic;from src.models.mlp import fit_mlp,mlp_scores,save_ensemble,load_ensemble;from experiments.g3w.train_mlp_arms import MLP;from w3f_train import metrics_from_scores;from w3f_select import matched_bootstrap
 rows=pd.read_csv(a.out/'roster.csv');train=rows.split.eq('train').to_numpy();dev=rows.split.isin(['select','calibration']).to_numpy();tr=rows[train];y=rows.y.to_numpy();weights=np.zeros(len(tr));groups={'genimage':.325,'extra':.325,'qwen':.35}
 for group,share in groups.items():
  for cls in [0,1]:
   m=(tr.group.eq(group)&tr.y.eq(cls)).to_numpy();rel=np.where(tr[m].origin.eq('fodb_train'),2.,1.);weights[m]=share/2*rel/rel.sum()
 w=np.repeat(weights,2);w/=w.mean();yt=np.repeat(y[train],2);models=a.features/'candidate_models';models.mkdir(exist_ok=True);records=[];predictions=[]
 C=json.loads((a.repo/'results/g2_g3/g2_g3_diffs.json').read_text())['runs']['g3']['C']
 def evaluate(arm,seed,fn,x):
  scores=np.asarray(fn(x[dev,0]),dtype=np.float64);metrics,_=metrics_from_scores(arm,scores,rows[dev]);t=metrics['threshold'];metrics.update(arm=arm,seed=seed,condition='D1');old={}
  for split in ['oldval','old_reddit','old_photo']:
   ix=rows.split.eq(split).to_numpy();old[split]=(rows[ix].copy(),np.asarray(fn(x[ix,0]),dtype=np.float64));g,s=old[split];metrics[split+'_auc']=roc_auc_score(g.y,s);metrics[split+'_real_fpr']=float((s[g.y.eq(0)]>=t).mean());g['score']=s;g['arm']=arm;g['seed']=seed;g['condition']='D1';predictions.append(g[['arm','seed','condition','split','pair_id','prompt_id','model','source','y','score']])
  g,s=old['old_reddit'];real=g.source.eq('reddit_real').to_numpy();still=g.source.eq('reddit_still').to_numpy();video=g.source.eq('reddit_video').to_numpy();metrics['old_M']=np.mean([roc_auc_score(g.y[real|still],s[real|still]),roc_auc_score(g.y[real|video],s[real|video]),metrics['old_photo_auc']]);g,s=old['old_photo'];metrics['old_fodb_fpr']=float((s[g.origin.eq('fodb_dev')]>=t).mean());records.append(metrics);f=rows[dev].copy();f['score']=scores;f['arm']=arm;f['seed']=seed;f['condition']='D1';predictions.append(f[['arm','seed','condition','split','pair_id','prompt_id','model','source','y','score']]);print(arm,seed,metrics['macro_ai_recall'],metrics['select_fpr'],metrics['old_M'],flush=True)
 for model in ['dino','clip']:
  assert np.load(a.features/f'{model}_done.npy').all();x=np.load(a.features/f'{model}.npy',mmap_mode='r');dim=x.shape[-1];X=np.asarray(x[train],np.float32).reshape(-1,dim);mean,std=standardize_inplace(X)
  if model=='dino':
   ref=load_ensemble(a.repo/'results/g3w/params_g3w2.npz',device='cuda');evaluate('G3W2',-1,ref,x)
   for seed in [0,1,2]:
    ref=load_ensemble(a.repo/'features/g3w3/w3h/weights/candidate_models'/f'R3_seed{seed}.npz',device='cuda');evaluate('R3_reference',seed,ref,x)
  for seed in [0,1,2]:
   path=models/f'{model}_MLP_seed{seed}.npz'
   if path.exists():fn=load_ensemble(path,device='cuda')
   else:
    net=fit_mlp(X,yt,w,seed=seed,epochs=8,batch=256,**MLP);save_ensemble(path,[net],mean,std,arm=model,seed=seed);fn=lambda z:mlp_scores(net,z,mean,std)
   evaluate(model+'_MLP',seed,fn,x)
  path=models/f'{model}_LR.npz'
  if path.exists():z=np.load(path);coef=z['w'];bias=float(z['b'])
  else:
   coef,intercept,steps,msg=fit_logistic(X,yt,w,C);coef=coef/std;bias=intercept-coef@mean;np.savez(path,w=coef,b=bias,C=C,steps=steps,message=str(msg));print('logistic',model,'steps',steps,msg,flush=True)
  evaluate(model+'_LR',-1,lambda z:np.asarray(z,np.float32)@coef.astype(np.float32)+np.float32(bias),x);del X
 m=pd.DataFrame(records);m.to_csv(a.out/'wide_metrics.csv',index=False);pred=pd.concat(predictions,ignore_index=True);pred.to_csv(a.out/'wide_predictions.csv',index=False,float_format='%.9g');summ=m.groupby('arm').mean(numeric_only=True);arms=['dino_MLP','dino_LR','clip_MLP','clip_LR'];ref=summ.loc['G3W2'];summ['eligible']=(summ.oldval_auc>=ref.oldval_auc-.003)&(summ.old_M>=ref.old_M-.01)&(summ.select_fpr<=.075);pool=summ.loc[arms];pool=pool[pool.eligible] if pool.eligible.any() else pool;winner=pool.sort_values(['macro_ai_recall','select_fpr'],ascending=[False,True]).index[0];summ.to_csv(a.out/'wide_summary.csv');matched_bootstrap(pred[pred.split.isin(['select','calibration'])],arms).to_csv(a.out/'wide_bootstrap.csv',index=False);(a.out/'wide_winner.json').write_text(json.dumps(dict(winner=winner,guard_passed=bool(summ.loc[winner,'eligible']),C=C,rule='max macro recall among GenImage/old M/FPR guard passes, provisional when none',test_opened=False),indent=2));print(summ.to_string());print(winner)
if __name__=='__main__':main()
