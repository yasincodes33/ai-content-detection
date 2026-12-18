"""Public W3-B candidate-pool statistics for subsequent matching and JPEG experiments."""
import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--out',type=Path,required=True); a=p.parse_args(); root=a.out
    initial=pd.read_csv(root/'candidate_pool.csv'); approved=pd.read_csv(root/'disjoint_real_pools.csv')
    rows=[]
    for name,table in [('initial',initial),('approved',approved),*list(approved.groupby('pool'))]:
        for field in ('generator','mode','format','quality','subsampling'):
            for value,n in table[field].value_counts(dropna=False).items(): rows.append(dict(pool=name,field=field,value=str(value),count=int(n)))
    pd.DataFrame(rows).to_csv(root/'pool_technical_profiles.csv',index=False)
    by_class=approved.groupby(['pool','wnid']).size().unstack(0,fill_value=0)
    by_class.to_csv(root/'pool_class_matrix.csv')
    summary={name:dict(total=len(t),wnid=t.wnid.nunique(),short_side_median=float(t.short_side.median()),
                       min_class_support=int(t.groupby('wnid').size().min()),q96=int(t.quality.eq(96).sum()),
                       q95=int(t.quality.eq(95).sum()),gray=int(t['mode'].eq('L').sum()),
                       cmyk=int(t['mode'].eq('CMYK').sum())) for name,t in approved.groupby('pool')}
    (root/'pool_technical_summary.json').write_text(json.dumps(summary,indent=2)+'\n'); print(json.dumps(summary,indent=2))


if __name__=='__main__': main()
