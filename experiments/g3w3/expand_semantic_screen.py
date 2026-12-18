"""Screen the remaining full real candidate pool when iterative matching finds more reserves."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from semantic_leakage import legacy_sources,nearest


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--features',type=Path,required=True);a=p.parse_args()
    rows=pd.read_csv(a.features/'dinov3_l16/rows.csv'); vectors=np.load(a.features/'dinov3_l16/avg.npy',mmap_mode='r'); lookup={path:i for i,path in enumerate(rows.path)}
    real=set(rows[rows.kind.eq('real')].path); knownfile=a.out/'semantic_checked.csv'; hitsfile=a.out/'legacy_semantic_candidates.csv'
    known=set(pd.read_csv(knownfile).path) if knownfile.exists() else set(); pending=sorted(real-known); query=vectors[[lookup[x] for x in pending]]
    hits=[]; coverage=[]
    for source,reference,keys in legacy_sources(a.repo):
        coverage.append(dict(source=source,reference_rows=len(reference),new_queries=len(pending)))
        if pending: hits.extend(nearest(query,reference,keys,source,pending))
        print(source,len(reference),flush=True)
    cols=['path','reference_source','reference_key','cosine'];delta=pd.DataFrame(hits,columns=cols)
    allhits=pd.concat([pd.read_csv(hitsfile),delta],ignore_index=True) if hitsfile.exists() else delta
    allhits.to_csv(hitsfile,index=False,float_format='%.6f');pd.DataFrame({'path':sorted(known|set(pending))}).to_csv(knownfile,index=False)
    reservefile=a.out/'semantic_real_reserve.csv'; before=set(pd.read_csv(reservefile).path) if reservefile.exists() else set(); reserve=set(allhits.path)&real
    pd.DataFrame({'path':sorted(before|reserve)}).to_csv(reservefile,index=False)
    pd.DataFrame(coverage).to_csv(a.out/'expanded_semantic_coverage.csv',index=False)
    summary=dict(real_candidates=len(real),previously_checked_real=len(known&real),additional_queries=len(pending),new_candidate_pairs=len(delta),new_real_reserve=len(reserve-before),total_real_reserve=len(before|reserve))
    (a.out/'expanded_semantic_summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(summary,flush=True)


if __name__=='__main__': main()
