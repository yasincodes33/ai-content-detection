"""Aggregate M3 blinded scores, DINO lower tail and prompt-cluster intervals."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source',type=Path,required=True);parser.add_argument('--out',type=Path,required=True);a=parser.parse_args()
    scored=pd.read_csv(a.out/'m3_blind_results.csv'); original=pd.read_csv(a.source/'blind_visual_results.csv')
    assert len(scored)==72 and scored.subject_score.isin([0,1,2]).all()
    full=pd.concat([original,scored],ignore_index=True); summary=full.groupby(['method','subject_score']).size().unstack(fill_value=0); summary['mean']=full.groupby('method').subject_score.mean();summary.to_csv(a.out/'m3_blind_summary.csv')
    selection=pd.read_csv(a.out/'m3_selection_comparison.csv'); methods=['M2','M3_soft','M3_strict']; selected=selection[selection.method.isin(methods)]
    metrics=selected.groupby('method').own_cosine.agg(['mean','median',lambda x:x.quantile(.1),lambda x:x.quantile(.05),'min']);metrics.columns=['mean','median','p10','p05','min'];metrics.to_csv(a.out/'m3_dino_tail.csv')
    for val in ['own_cosine','independent_b32_cosine','proxy_top10']:
        data=selected.copy();data[val]=data[val].astype(float); wide=data.pivot(index=['prompt_id','ai_path'],columns='method',values=val).groupby('prompt_id').mean();rng=np.random.default_rng(42);records=[]
        for left,right in [('M3_soft','M2'),('M3_strict','M2'),('M3_soft','M3_strict')]:
            delta=(wide[left]-wide[right]).to_numpy();samples=delta[rng.integers(0,len(delta),(5000,len(delta)))].mean(1);records.append(dict(metric=val,method_a=left,method_b=right,delta=delta.mean(),ci_low=np.quantile(samples,.025),ci_high=np.quantile(samples,.975)))
        pd.DataFrame(records).to_csv(a.out/f'm3_bootstrap_{val}.csv',index=False)

if __name__=='__main__': main()
