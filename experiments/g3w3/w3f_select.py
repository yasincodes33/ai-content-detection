"""Summarize W3-F validation and select candidates without opening test data."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from w3f_train import threshold

METHODS=('M0','M1','M2','M3');SEEDS=(0,1,2)


def read(out):
    metrics=pd.concat([pd.read_csv(p) for p in sorted(out.glob('metrics_*.csv'))],ignore_index=True);pred=pd.concat([pd.read_csv(p) for p in sorted(out.glob('predictions_*.csv'))],ignore_index=True);assert not pred.split.eq('test').any();return metrics,pred


def matched_bootstrap(pred,arms,condition='D1',nboot=500):
    group=pred[pred.arm.isin(arms)&pred.condition.eq(condition)].copy();ref_seed=int(group[group.arm.eq(arms[0])].seed.min());ref=group[(group.arm==arms[0])&(group.seed==ref_seed)].sort_values(['split','prompt_id','pair_id','y']).reset_index(drop=True);assert len(ref)==7200
    indexes={};scores={};y=ref.y.to_numpy();split=ref.split.to_numpy();prompt=ref.prompt_id.to_numpy()
    for name in ['calibration','select']:
        indexes[name]=[np.flatnonzero((split==name)&(prompt==id)) for id in np.unique(prompt[split==name])]
    for arm in arms:
        values=[]
        for seed in sorted(group[group.arm.eq(arm)].seed.unique()):
            part=group[(group.arm==arm)&(group.seed==seed)].sort_values(['split','prompt_id','pair_id','y']).reset_index(drop=True);assert part[['split','prompt_id','pair_id','y']].equals(ref[['split','prompt_id','pair_id','y']]);values.append(part.score.to_numpy())
        scores[arm]=np.stack(values)
    def score(arm,cal,sel):
        result=[]
        for val in scores[arm]:
            t=threshold(val[cal],y[cal]);result.append((val[sel][y[sel]==1]>=t).mean())
        return np.mean(result)
    original={arm:score(arm,np.flatnonzero(split=='calibration'),np.flatnonzero(split=='select')) for arm in arms};rng=np.random.default_rng(42);draws=[]
    for _ in range(nboot):
        cal=np.concatenate([indexes['calibration'][i] for i in rng.integers(0,len(indexes['calibration']),len(indexes['calibration']))]);sel=np.concatenate([indexes['select'][i] for i in rng.integers(0,len(indexes['select']),len(indexes['select']))]);draws.append([score(arm,cal,sel) for arm in arms])
    draws=np.asarray(draws);result=[]
    for i,a in enumerate(arms):
        for j,b in enumerate(arms):
            if j<=i:continue
            delta=draws[:,j]-draws[:,i];result.append(dict(arm_a=b,arm_b=a,delta=original[b]-original[a],ci_low=np.quantile(delta,.025),ci_high=np.quantile(delta,.975)))
    return pd.DataFrame(result)


def summary(metrics,pred,out):
    cols=['macro_ai_recall','select_fpr','balanced_accuracy','auc','pauc10','oracle_tpr5','swap_macro','old_M','old_genimage_auc','old_reddit_still_auc','old_reddit_video_auc','old_photo_auc','old_fodb_fpr','old_genimage_fpr','old_reddit_fpr'];agg=metrics.groupby(['arm','condition'])[cols].agg(['mean','std']);agg.columns=['_'.join(c) for c in agg.columns];agg.reset_index().to_csv(out/'w3f_summary.csv',index=False)
    records=[];thresholds=metrics.set_index(['arm','seed','condition']).threshold
    for (arm,seed,condition),g in pred[pred.split.eq('select')].groupby(['arm','seed','condition']):
        t=thresholds.loc[arm,seed,condition];g=g.copy();g['alarm']=g.score.ge(t)
        for dim in ['model','content_domain']:
            for key,part in g.groupby(dim):
                ai=part[part.y.eq(1)];real=part[part.y.eq(0)];records.append(dict(arm=arm,seed=seed,condition=condition,group=dim,value=key,n_ai=len(ai),n_real=len(real),ai_recall=ai.alarm.mean(),real_fpr=real.alarm.mean()))
    subgroup=pd.DataFrame(records);subgroup.to_csv(out/'w3f_subgroups_by_seed.csv',index=False);subgroup.groupby(['arm','condition','group','value']).agg(n_ai=('n_ai','first'),n_real=('n_real','first'),ai_recall=('ai_recall','mean'),real_fpr=('real_fpr','mean')).to_csv(out/'w3f_subgroups.csv')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--mode',choices=['D1','D2'],default='D1');a=p.parse_args();out=a.out;metrics,pred=read(out);summary(metrics,pred,out)
    common=metrics[metrics.condition.eq('D1')].groupby('arm').mean(numeric_only=True);ref=common.loc['G3W2'];arms=[m+'_D1' for m in METHODS];assert all(x in common.index for x in arms)
    if a.mode=='D1':
        candidates=common.loc[arms].copy();candidates['genimage_delta']=candidates.old_genimage_auc-ref.old_genimage_auc;candidates['old_M_delta']=candidates.old_M-ref.old_M;candidates['eligible']=(candidates.genimage_delta>=-.003)&(candidates.old_M_delta>=-.01)&(candidates.select_fpr<=.075)
        pool=candidates[candidates.eligible] if candidates.eligible.any() else candidates;winner=pool.sort_values(['macro_ai_recall','pauc10'],ascending=False).index[0];boot=matched_bootstrap(pred,arms);boot.to_csv(out/'w3f_d1_paired_bootstrap.csv',index=False);ref_boot=matched_bootstrap(pred,['G3W2']+arms);ref_boot[ref_boot.arm_b.eq('G3W2')].to_csv(out/'w3f_reference_bootstrap.csv',index=False);candidates.to_csv(out/'w3f_d1_ranking.csv');result=dict(winner=winner.split('_')[0],guard_passed=bool(candidates.loc[winner,'eligible']),selection='highest three-seed mean macro AI recall among guard-passing candidates; if none, provisional highest; partial AUC tie-break',guard='GenImage AUC loss <=.003, old M loss <=.01, select FPR <=.075; G3-W2 full model reference',baseline=ref[['macro_ai_recall','select_fpr','auc','old_M','old_genimage_auc']].to_dict());(out/'w3f_winner.json').write_text(json.dumps(result,indent=2)+'\n');print(candidates[['macro_ai_recall','select_fpr','auc','old_M','old_genimage_auc','eligible']].to_string());print(result)
    else:
        choice=json.loads((out/'w3f_winner.json').read_text())['winner'];names=[choice+'_D1',choice+'_D2'];boot=matched_bootstrap(pred,names);boot.to_csv(out/'w3f_d2_paired_bootstrap.csv',index=False);old,new=common.loc[names[0]],common.loc[names[1]];row=boot.iloc[0];accept=bool(row.ci_low>0 and new.old_genimage_auc>=old.old_genimage_auc-.003 and new.old_M>=old.old_M-.01 and new.select_fpr<=.075);report=dict(winner=choice,preferred_preparation='D2' if accept else 'D1',d2_accept=accept,delta_macro=float(row.delta),ci_low=float(row.ci_low),ci_high=float(row.ci_high),decision='D2 requires positive paired lower CI plus old-val and FPR guards; otherwise retain D1',primary='common fixed D1 select/cal; D2 degraded and raw original are sensitivity only');(out/'w3f_d2_decision.json').write_text(json.dumps(report,indent=2)+'\n');print(common.loc[names,['macro_ai_recall','select_fpr','auc','old_M','old_genimage_auc']].to_string());print(report)

if __name__=='__main__':main()
