"""Summarize human/assistant visual annotations without exposing method until after rating."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=a.out
    key=pd.read_csv(out/'blind_review_key.csv'); scores=pd.read_csv(out/'blind_visual_scores.csv');data=key.merge(scores,on=['review_id','slot'],validate='one_to_one')
    assert len(data)==108 and data.groupby('review_id').method.nunique().eq(3).all() and data.subject_score.isin([0,1,2]).all()
    data.to_csv(out/'blind_visual_results.csv',index=False)
    data.groupby('method').agg(n=('subject_score','size'),mean=('subject_score','mean'),score0=('subject_score',lambda s:s.eq(0).sum()),score1=('subject_score',lambda s:s.eq(1).sum()),score2=('subject_score',lambda s:s.eq(2).sum())).to_csv(out/'blind_visual_metrics.csv')
    data.groupby(['method','content_domain']).subject_score.agg(['count','mean']).to_csv(out/'blind_visual_by_domain.csv')
    wide=data.pivot(index=['prompt_id','review_id'],columns='method',values='subject_score');groups=wide.groupby('prompt_id').mean();rng=np.random.default_rng(42);results=[]
    for first,second in [('M1','M0'),('M2','M0'),('M2','M1')]:
        diff=(groups[first]-groups[second]).to_numpy();draws=diff[rng.integers(0,len(diff),size=(5000,len(diff)))].mean(1)
        results.append(dict(method_a=first,method_b=second,prompt_average_difference=diff.mean(),ci_low=np.quantile(draws,.025),ci_high=np.quantile(draws,.975),distinct_prompts=len(groups)))
    pd.DataFrame(results).to_csv(out/'blind_visual_bootstrap.csv',index=False)
    (out/'blind_visual_protocol.json').write_text(json.dumps(dict(rubric={'0':'No meaningful shared subject or scene','1':'Partially related object, element, theme, setting or medium','2':'Similar principal subject or scene'},sample=36,slots=108,reviewer='one Codex visual reviewer',blind='Method labels randomized and revealed only after scores recorded',content_balance='9 AI examples per CLIP B32 exploratory category, 2 per generator',limitations='Small exploratory sample, subjective single reviewer and thumbnail-scale; no detector performance measured.'),indent=2)+'\n')


if __name__=='__main__': main()
