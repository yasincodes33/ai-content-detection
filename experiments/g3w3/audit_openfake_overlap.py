"""Map exact candidate/OpenFake overlaps back to the previously frozen manifests."""
import argparse
from pathlib import Path

import pandas as pd


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--repo',type=Path,required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--reference-dir',type=Path,required=True); a=p.parse_args()
    refs=pd.read_csv(a.reference_dir/'external_reference.local.csv.gz',dtype={'md5':str})
    candidates=pd.read_csv(a.out/'candidate_pool.csv',usecols=['path','md5'])
    same=refs[refs.source.eq('openfake_local')].merge(candidates,on='md5')
    same[['file','row_index']]=same.reference.str.rsplit(':',n=1,expand=True); same.row_index=same.row_index.astype(int)
    manifests=[]
    for split in ('train','dev','test'):
        rows=pd.read_csv(a.repo/f'results/g3w/openfake_{split}.csv',usecols=['file','row_index','y','source']); rows['manifest_split']=split; manifests.append(rows)
    joined=same.merge(pd.concat(manifests),on=['file','row_index'],how='left',suffixes=('_reference','_manifest'),validate='many_to_one')
    result=joined[['path','md5','file','row_index','manifest_split','y','source_manifest']]
    result.to_csv(a.out/'openfake_exact_overlap.csv',index=False)
    result.groupby(['manifest_split','y','source_manifest'],dropna=False).size().rename('count').reset_index().to_csv(a.out/'openfake_overlap_summary.csv',index=False)
    print(result.groupby(['manifest_split','y','source_manifest'],dropna=False).size())


if __name__=='__main__': main()
