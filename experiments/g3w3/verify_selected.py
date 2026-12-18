"""Re-read selected real images, verify old fingerprints and screen canonical split pairs."""
import argparse
import hashlib
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,required=True);p.add_argument('--project',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=6);a=p.parse_args()
    sys.path.insert(0,str(a.repo/'experiments/g3w3')); from inventory import fingerprints; from leakage_screen import joins
    pairs=pd.read_csv(a.out/'matching_variants.csv'); candidate=pd.read_csv(a.out/'real_candidate_assignment.csv',usecols=['path','md5','bytes','split']); candidates=candidate.set_index('path')
    selected=set(pairs.real_path); cache_file=a.out/'selected_physical_hashes.csv'
    cache=pd.read_csv(cache_file,dtype={'md5':str,'sha256':str,'pixel_sha256':str,'phash':str,'dhash':str}) if cache_file.exists() else pd.DataFrame(columns=['path','md5','sha256','pixel_sha256','phash','dhash','bytes','md5_matches'])
    missing=sorted(selected-set(cache.path))
    def work(path):
        raw=(a.project/'GenImage'/path).read_bytes(); md5=hashlib.md5(raw).hexdigest()
        with Image.open(io.BytesIO(raw)) as image:
            rgb=image.convert('RGB'); px=hashlib.sha256(f'{rgb.width}x{rgb.height}:'.encode()+rgb.tobytes()).hexdigest(); ph,dh=fingerprints(rgb.convert('L'))
        return dict(path=path,md5=md5,sha256=hashlib.sha256(raw).hexdigest(),pixel_sha256=px,phash=ph,dhash=dh,bytes=len(raw),md5_matches=md5==candidates.loc[path,'md5'] and len(raw)==candidates.loc[path,'bytes'])
    parts=[]
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for i in range(0,len(missing),64):
            parts.extend(pool.map(work,missing[i:i+64]))
            if i%1024==0: print(f'physical verification {i}/{len(missing)}',flush=True)
    if parts: cache=pd.concat([cache,pd.DataFrame(parts)],ignore_index=True)
    cache.to_csv(cache_file,index=False); real=cache[cache.path.isin(selected)].merge(candidate[['path','split']],on='path',validate='one_to_one');real['kind']='real'
    if not real.md5_matches.all(): raise ValueError('Selected files changed after W3-B')
    w3a=pd.read_csv(a.repo/'results/g3w3/w3a/inventory.csv',usecols=['path','sha256','pixel_sha256','phash','dhash'],dtype=str)
    ai=pd.read_csv(a.out/'ai_split.csv',usecols=['path','split']).merge(w3a,on='path',validate='one_to_one'); ai['kind']='ai'
    allrows=pd.concat([real,ai],ignore_index=True); allrows=allrows.sort_values('path').reset_index(drop=True)
    assert allrows.path.is_unique
    hits=[]
    for i,j,distance in joins(allrows,allrows,True):
        x,y=allrows.iloc[i],allrows.iloc[j]
        if x.split!=y.split:
            hits.append(dict(path_a=x.path,path_b=y.path,split_a=x.split,split_b=y.split,kind_a=x.kind,kind_b=y.kind,hamming=distance,exact_pixels=x.pixel_sha256==y.pixel_sha256))
    cols=['path_a','path_b','split_a','split_b','kind_a','kind_b','hamming','exact_pixels']
    cross=pd.DataFrame(hits,columns=cols); cross.to_csv(a.out/'canonical_cross_split_candidates.csv',index=False)
    # The exact hashes are screened independently even if any pHash implementation changes.
    duplicates=[]
    for key in ['sha256','pixel_sha256']:
        for value,group in allrows[allrows[key].duplicated(keep=False)].groupby(key):
            if group.split.nunique()>1:
                for row in group.itertuples(): duplicates.append(dict(path=row.path,kind=row.kind,split=row.split,hash_type=key,digest=value))
    exact=pd.DataFrame(duplicates,columns=['path','kind','split','hash_type','digest']); exact.to_csv(a.out/'canonical_cross_split_exact.csv',index=False)
    reserve=set(exact[exact.kind.eq('real')].path)
    for row in cross.itertuples():
        if row.kind_a=='real':reserve.add(row.path_a)
        if row.kind_b=='real':reserve.add(row.path_b)
    prior=a.out/'semantic_real_reserve.csv'; before=set(pd.read_csv(prior).path) if prior.exists() else set()
    pd.DataFrame({'path':sorted(before|reserve)}).to_csv(prior,index=False)
    summary=dict(selected_unique_real=len(real),cached_real=len(cache),new_verified=len(missing),ai=len(ai),changed_real=0,canonical_cross_split_pairs=len(cross),canonical_cross_split_exact_rows=len(exact),new_real_reserve=len(reserve-before),qwen_only_cross_pairs=int((cross.kind_a.eq('ai')&cross.kind_b.eq('ai')).sum()))
    (a.out/'canonical_selected_summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(summary,flush=True)


if __name__=='__main__': main()
