"""W3-G paired val selection and robustness diagnostics; no test."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ARMS=('A0','A1','A2','A1R');SEEDS=(0,1,2);STRESS=('D2','jpeg50','scale384')


def robust_bootstrap(pred,arms,threshold_fn,nboot=500):
    group=pred[pred.arm.isin(arms)];base=group[(group.arm.eq(arms[0]))&(group.seed.eq(SEEDS[0]))]
    ref={};indices={};scores={};all_select=None
    for condition in ['D1',*STRESS]:
        frame=base[base.condition.eq(condition)].sort_values(['split','prompt_id','pair_id','y']).reset_index(drop=True);ref[condition]=frame;y=frame.y.to_numpy();spl=frame.split.to_numpy();pid=frame.prompt_id.to_numpy();indices[condition]={s:{p:np.flatnonzero((spl==s)&(pid==p)) for p in np.unique(pid[spl==s])} for s in ['calibration','select']}
        if condition=='D1':all_select=np.array(list(indices[condition]['select']));all_cal=np.array(list(indices[condition]['calibration']))
        for arm in arms:
            vectors=[]
            for seed in SEEDS:
                g=group[(group.arm.eq(arm))&(group.seed.eq(seed))&(group.condition.eq(condition))].sort_values(['split','prompt_id','pair_id','y']).reset_index(drop=True);assert g[['split','prompt_id','pair_id','y']].equals(frame[['split','prompt_id','pair_id','y']]);vectors.append(g.score.to_numpy())
            scores[arm,condition]=vectors
    def metric(arm,cal_ids,sel_ids):
        cal=np.concatenate([indices['D1']['calibration'][p] for p in cal_ids]);ycal=ref['D1'].y.to_numpy();results=[]
        for seed in range(len(SEEDS)):
            t=threshold_fn(scores[arm,'D1'][seed][cal],ycal[cal]);ba=[]
            for cond in STRESS:
                ix=np.concatenate([indices[cond]['select'][p] for p in sel_ids if p in indices[cond]['select']]);y=ref[cond].y.to_numpy()[ix];alarm=scores[arm,cond][seed][ix]>=t;ba.append(((alarm[y==1]).mean()+(~alarm[y==0]).mean())/2)
            results.append(np.mean(ba))
        return np.mean(results)
    point={arm:metric(arm,all_cal,all_select) for arm in arms};rng=np.random.default_rng(43);draws=[]
    # Preserve the fixed 50-prompt stress subset and its overlap with the full D2 view.
    subset=np.array(sorted(indices['jpeg50']['select']));assert set(subset)==set(indices['scale384']['select']) and set(subset)<=set(all_select)
    complement=np.array([p for p in all_select if p not in set(subset)])
    for _ in range(nboot):
        c=rng.choice(all_cal,len(all_cal),replace=True)
        s=np.concatenate([rng.choice(subset,len(subset),replace=True),rng.choice(complement,len(complement),replace=True)])
        draws.append([metric(arm,c,s) for arm in arms])
    draws=np.asarray(draws);records=[]
    for i,a in enumerate(arms):
        for j,b in enumerate(arms):
            if j<=i:continue
            delta=draws[:,j]-draws[:,i];records.append(dict(arm_a=b,arm_b=a,delta=point[b]-point[a],ci_low=np.quantile(delta,.025),ci_high=np.quantile(delta,.975)))
    return pd.DataFrame(records)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--features',type=Path,required=True);a=p.parse_args();out=a.out;sys.path[:0]=[str(a.repo),str(a.repo/'experiments/g3w3')];from w3f_select import matched_bootstrap;from w3f_train import threshold
    metrics=pd.concat([pd.read_csv(p) for p in sorted(out.glob('metrics_*.csv'))],ignore_index=True);pred=pd.concat([pd.read_csv(p) for p in sorted(out.glob('predictions_*.csv'))],ignore_index=True);assert not pred.split.eq('test').any();expected={(x,s) for x in ARMS for s in SEEDS}|{('G3W2',-1)};assert set(metrics[['arm','seed']].itertuples(index=False,name=None))==expected and set(pred[['arm','seed']].itertuples(index=False,name=None))==expected;assert not metrics.duplicated(['arm','seed','condition']).any() and not pred.duplicated(['arm','seed','condition','split','pair_id','y']).any()
    cols=['macro_ai_recall','select_fpr','balanced_accuracy','auc','pauc10','oracle_tpr5','swap_macro','old_M','old_genimage_auc','old_reddit_still_auc','old_reddit_video_auc','old_photo_auc','old_fodb_fpr','old_genimage_fpr','old_reddit_fpr'];summary=metrics.groupby(['arm','condition'])[cols].agg(['mean','std']);summary.columns=['_'.join(c) for c in summary.columns];summary.reset_index().to_csv(out/'w3g_summary.csv',index=False)
    primary=metrics[metrics.condition.eq('D1')].groupby('arm').mean(numeric_only=True);ref=primary.loc['G3W2'];rank=primary.loc[list(ARMS)].copy();rank['genimage_delta']=rank.old_genimage_auc-ref.old_genimage_auc;rank['old_M_delta']=rank.old_M-ref.old_M;rank['eligible']=(rank.genimage_delta>=-.003)&(rank.old_M_delta>=-.01)&(rank.select_fpr<=.075)
    robust=metrics[metrics.condition.isin([x+'_transfer' for x in STRESS])].groupby('arm')[['balanced_accuracy','macro_ai_recall','select_fpr']].mean();rank['robust_balanced_accuracy']=robust.balanced_accuracy;rank['robust_ai_recall']=robust.macro_ai_recall;rank['robust_fpr']=robust.select_fpr
    clean=matched_bootstrap(pred,list(ARMS));clean.to_csv(out/'w3g_clean_paired_bootstrap.csv',index=False);rb=robust_bootstrap(pred,list(ARMS),threshold);rb.to_csv(out/'w3g_robust_paired_bootstrap.csv',index=False)
    pool=rank[rank.eligible] if rank.eligible.any() else rank;top=pool.macro_ai_recall.idxmax();ties=[top]
    for arm in pool.index if rank.eligible.any() else []:
        if arm==top:continue
        row=clean[(clean.arm_a.eq(arm)&clean.arm_b.eq(top))|(clean.arm_a.eq(top)&clean.arm_b.eq(arm))].iloc[0]
        if row.ci_low<=0<=row.ci_high:ties.append(arm)
    winner=pool.loc[ties].sort_values(['robust_balanced_accuracy','macro_ai_recall'],ascending=False).index[0];rank['clean_tie']=rank.index.isin(ties);rank.to_csv(out/'w3g_candidate_ranking.csv');decision=dict(winner=winner,highest_clean=top,clean_tie=ties,guard_passed=bool(rank.loc[winner,'eligible']),reason='Guard then highest clean recall; statistically indistinguishable candidates compared by mean transferred-threshold stress balanced accuracy; tie by clean recall.',production_changed=False);(out/'w3g_winner.json').write_text(json.dumps(decision,indent=2)+'\n');print(rank[['macro_ai_recall','select_fpr','auc','old_M','old_genimage_auc','robust_balanced_accuracy','eligible','clean_tie']].to_string());print(decision)
    # Per producer and content category: clean and all stress variants, including fixed clean threshold.
    threshold_table=metrics.set_index(['arm','seed','condition']).threshold;records=[];resize=[];stress_rows=pd.read_csv(a.features/'stress_rows.csv');shapes=stress_rows[['pair_id','y','width','height']].copy();shapes['resized']=shapes[['width','height']].min(axis=1)>384
    for (arm,seed,condition),frame in pred[pred.split.eq('select')].groupby(['arm','seed','condition']):
        for style in [condition] if condition=='D1' else [condition,condition+'_transfer']:
            g=frame.copy();t=threshold_table.loc[arm,seed,style];g['alarm']=g.score.ge(t)
            for dim in ['model','content_domain']:
                for key,part in g.groupby(dim):
                    ai=part[part.y.eq(1)];real=part[part.y.eq(0)];records.append(dict(arm=arm,seed=seed,condition=style,group=dim,value=key,n_ai=len(ai),n_real=len(real),ai_recall=ai.alarm.mean(),real_fpr=real.alarm.mean()))
            if condition=='scale384':
                for flag,part in g.merge(shapes[['pair_id','y','resized']],on=['pair_id','y'],validate='one_to_one').groupby('resized'):
                    ai=part[part.y.eq(1)];real=part[part.y.eq(0)];resize.append(dict(arm=arm,seed=seed,condition=style,resized=flag,n_ai=len(ai),n_real=len(real),ai_recall=ai.alarm.mean(),real_fpr=real.alarm.mean()))
    sub=pd.DataFrame(records);sub.to_csv(out/'w3g_subgroups_by_seed.csv',index=False);sub.groupby(['arm','condition','group','value']).agg(n_ai=('n_ai','first'),n_real=('n_real','first'),ai_recall=('ai_recall','mean'),real_fpr=('real_fpr','mean')).to_csv(out/'w3g_subgroups.csv');pd.DataFrame(resize).to_csv(out/'w3g_scale_resized_subset.csv',index=False)

if __name__=='__main__':main()
