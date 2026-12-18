"""Freeze Qwen connected-group split and divide real validation candidates."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


SEED=42
SPLITS=('train','select','calibration','test')
CAPACITY=np.array([600,100,100,200])
FLAGS=['real_world_scene','virtual_scene','creative','fidelity','text_rendering']


def assign_groups(table,features):
    """Greedy deficit assignment, groups indivisible, exact capacity with singleton suffix."""
    groups=table[['prompt_id','proposed_group_id']].merge(features,on='prompt_id',validate='one_to_one')
    assert len(groups)==len(table)==CAPACITY.sum()
    cols=[x for x in features.columns if x!='prompt_id']
    agg=groups.groupby('proposed_group_id')[cols].sum(); sizes=groups.groupby('proposed_group_id').size().reindex(agg.index)
    values=agg.to_numpy(float); scale=np.maximum(values.sum(0),1.)
    target=CAPACITY[:,None]/CAPACITY.sum()*scale[None,:]
    rng=np.random.default_rng(SEED); random=rng.random(len(agg))
    # Non-singletons first; the final singleton sequence guarantees exact image-prompt capacities.
    rarity=(values/scale).sum(1)
    order=np.lexsort((random,-rarity,-sizes.to_numpy()))
    balance=np.zeros_like(target); remaining=CAPACITY.copy(); assignments={}; multi_used=np.zeros(len(CAPACITY),dtype=int)
    for ix in order:
        size=int(sizes.iloc[ix]); v=values[ix]
        possible=np.flatnonzero(remaining>=size)
        if not len(possible): raise ValueError('Capacity infeasible')
        # Relative deficits avoid filling the largest split first just because its absolute target is larger.
        deficit=(target-balance)/np.maximum(target,1)
        score=(deficit[possible]@(v/scale))+.001*remaining[possible]/CAPACITY[possible]
        if size>1:
            load=(multi_used[possible]+size)/CAPACITY[possible]
            # Distribute related groups proportionally before using their label deficits as tie-breaker.
            best=possible[np.lexsort((-score,load))[0]]; multi_used[best]+=size
        else: best=possible[np.argmax(score)]
        k=best
        balance[k]+=v; remaining[k]-=size; assignments[agg.index[ix]]=SPLITS[k]
    assert not remaining.any()
    result=table.copy(); result['split']=result.proposed_group_id.map(assignments)
    assert result.split.notna().all() and result.split.value_counts().to_dict()==dict(zip(SPLITS,CAPACITY))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--repo',type=Path,required=True); p.add_argument('--out',type=Path,required=True); a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    source=a.repo/'results/g3w3'; w3a=source/'w3a'; prompts=pd.read_csv(w3a/'prompts.csv'); groups=pd.read_csv(w3a/'prompt_group_proposal.csv')
    images=pd.read_csv(w3a/'inventory.csv',usecols=['path','model','prompt_id','format','sha256'])
    styles=pd.read_csv(w3a/'clip_content_scores.csv',usecols=['path','top_category']); enriched=images.merge(styles,on='path',validate='one_to_one')
    assert len(enriched)==len(images)==18000
    style=pd.crosstab(enriched.prompt_id,enriched.top_category).reset_index()
    png=images.assign(png=images.format.eq('PNG')).groupby('prompt_id').png.sum().rename('png').reset_index()
    features=prompts[['prompt_id',*FLAGS]].merge(style,on='prompt_id',validate='one_to_one').merge(png,on='prompt_id',validate='one_to_one')
    assert len(features)==len(prompts)==1000
    features[FLAGS]=features[FLAGS].astype(int)
    assignment=assign_groups(groups,features); assignment.to_csv(a.out/'prompt_split.csv',index=False,lineterminator='\n')
    ai=enriched.merge(assignment,on='prompt_id',validate='many_to_one').sort_values(['split','prompt_id','model'])
    ai.to_csv(a.out/'ai_split.csv',index=False)
    summary=ai.groupby('split').agg(images=('path','size'),prompts=('prompt_id','nunique'),groups=('proposed_group_id','nunique'),png=('format',lambda x:(x=='PNG').sum()))
    summary.to_csv(a.out/'ai_split_counts.csv')
    pd.crosstab(ai.split,ai.top_category).to_csv(a.out/'ai_style_by_split.csv')
    assignment.merge(prompts[['prompt_id',*FLAGS]],on='prompt_id').groupby('split')[FLAGS].sum().to_csv(a.out/'prompt_strata_by_split.csv')
    real=pd.read_csv(source/'w3b/disjoint_real_pools.csv'); real['split']=real.pool
    def rank(path): return hashlib.sha256(f'{SEED}:calibration:{path}'.encode()).hexdigest()
    idx=real[real.pool.eq('validation')].assign(rank=lambda x:x.path.map(rank)).sort_values(['wnid','side_bucket','rank']).index
    positions=np.arange(len(idx)); real.loc[idx,'split']=np.where(positions%2==0,'select','calibration')
    real.to_csv(a.out/'real_candidate_assignment.csv',index=False)
    assert len(ai)==len(enriched) and not ai.path.duplicated().any() and ai.groupby('proposed_group_id').split.nunique().eq(1).all()
    assert ai.groupby('sha256').split.nunique().eq(1).all()
    assert real.path.is_unique and real.md5.is_unique and real.component.is_unique
    status=dict(seed=SEED,ai_counts=ai.split.value_counts().to_dict(),prompt_counts=assignment.split.value_counts().to_dict(),real_pool_counts=real.split.value_counts().to_dict(),group_count=assignment.proposed_group_id.nunique(),
                prompt_split_sha256=hashlib.sha256((a.out/'prompt_split.csv').read_bytes()).hexdigest(),status='candidate assignment; final test real matches not yet selected')
    (a.out/'split_summary.json').write_text(json.dumps(status,indent=2)+'\n'); print(json.dumps(status,indent=2))


if __name__=='__main__': main()
