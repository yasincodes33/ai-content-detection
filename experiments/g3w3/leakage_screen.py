"""Exact indexed Hamming screen and deterministic disjoint real candidate pools."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit


RADIUS=6
SEED=42


def index_hashes(values):
    orders=[]; offsets=[]
    for band in range(4):
        keys=((values>>np.uint64(16*band))&np.uint64(65535)).astype(np.int32)
        orders.append(np.argsort(keys,kind='stable').astype(np.int32))
        offsets.append(np.r_[0,np.cumsum(np.bincount(keys,minlength=65536))].astype(np.int64))
    return np.asarray(orders),np.asarray(offsets)


@njit
def popcount(value):
    n=0
    while value:
        value &= value-np.uint64(1)
        n+=1
    return n


@njit
def indexed_pairs(query,reference,orders,offsets,radius,self_join):
    """Four 16-bit bands; probe distance 0/1. Complete for total radius <= 7."""
    hits=[]
    mask=np.uint64(65535)
    for i in range(len(query)):
        value=query[i]
        for band in range(4):
            key=np.int64((value>>np.uint64(16*band))&mask)
            for probe in range(17):
                bucket=key if probe==0 else key^(1<<(probe-1))
                for pos in range(offsets[band,bucket],offsets[band,bucket+1]):
                    j=orders[band,pos]
                    if self_join and j<=i: continue
                    xor=value^reference[j]
                    # A pair can occur in several bands; emit it in the first eligible band.
                    repeated=False
                    for previous in range(band):
                        if popcount((xor>>np.uint64(16*previous))&mask)<=1:
                            repeated=True; break
                    if repeated: continue
                    distance=popcount(xor)
                    if distance<=radius: hits.append((i,j,distance))
    return hits


def values(table):
    return np.array([int(str(x),16) for x in table.phash],dtype=np.uint64)


def joins(a,b,self_join=False):
    q,r=values(a),values(b)
    order,offset=index_hashes(r)
    return indexed_pairs(q,r,order,offset,RADIUS,self_join)


def stable(path):
    return hashlib.sha256(f'{SEED}:{path}'.encode()).hexdigest()


def allocate(pool):
    """Stratify by WNID and cycle deterministic rank through a 6:2:2 pattern."""
    table=pool.copy()
    table['rank_key']=table.path.map(stable)
    table['side_bucket']=pd.cut(table.short_side,[383,511,767,1023,float('inf')],labels=['384-511','512-767','768-1023','1024+']).astype(str)
    table=table.sort_values(['wnid','side_bucket','rank_key'])
    # Each class gets one continuous cyclic sequence, retaining coverage in smaller resolution bins.
    ranks=table.groupby('wnid').cumcount().to_numpy()
    pattern=np.array(['train','validation','train','test','train','train','validation','train','test','train'])
    table['pool']=pattern[ranks%len(pattern)]
    return table.drop(columns='rank_key').sort_values('path').reset_index(drop=True)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--out',type=Path,required=True); p.add_argument('--reference-dir',type=Path,required=True); a=p.parse_args(); out=a.out
    pool=pd.read_csv(out/'candidate_pool.csv',dtype={'phash':str,'md5':str})
    legacy=pd.read_csv(a.reference_dir/'protected_reference.local.csv.gz',dtype={'phash':str,'md5':str})
    external=pd.read_csv(a.reference_dir/'external_reference.local.csv.gz',dtype={'phash':str,'md5':str}); external=external[external.ok].reset_index(drop=True)
    legacy['source']='genimage_protected'; legacy['reference']=legacy.path
    refs=pd.concat([legacy[['source','reference','md5','phash']],external[['source','reference','md5','phash']]],ignore_index=True)
    refs=refs.drop_duplicates(['source','md5']).reset_index(drop=True)
    qwen=refs[refs.source.eq('qwen')].reset_index(drop=True)
    protected=refs[~refs.source.eq('qwen')].reset_index(drop=True)
    qwen_records=[]
    for i,j,distance in joins(qwen,protected):
        item=protected.iloc[j]; sample=qwen.iloc[i]
        qwen_records.append(dict(qwen_path=sample.reference,source=item.source,
                                 reference=item.reference if item.source=='genimage_protected' else 'local_reference',
                                 hamming=distance,exact_md5=sample.md5==item.md5))
    qwen_cross=pd.DataFrame(qwen_records,columns=['qwen_path','source','reference','hamming','exact_md5'])
    qwen_cross.to_csv(out/'qwen_vs_legacy_candidates.csv',index=False)
    exact=pool.md5.isin(set(refs.md5))
    records=[]
    print('cross join',len(pool),len(refs),flush=True)
    for i,j,distance in joins(pool,refs):
        item=refs.iloc[j]; private=item.source not in ('qwen','genimage_protected')
        records.append(dict(candidate_path=pool.iloc[i].path,source=item.source,reference='local_reference' if private else item.reference,
                            hamming=distance,exact_md5=pool.iloc[i].md5==item.md5))
    cross=pd.DataFrame(records,columns=['candidate_path','source','reference','hamming','exact_md5'])
    cross.to_csv(out/'cross_phash_candidates.csv',index=False)
    exact_paths=set(pool.loc[exact,'path']); flag_paths=set(cross.candidate_path)|exact_paths
    pool[pool.path.isin(flag_paths)][['path','md5','wnid']].assign(exact_md5=lambda t:t.path.isin(exact_paths)).to_csv(out/'cross_reference_reserve.csv',index=False)
    eligible=pool[~pool.path.isin(flag_paths)].reset_index(drop=True)
    print('internal join',len(eligible),flush=True)
    parent=np.arange(len(eligible),dtype=np.int64)
    def find(i):
        while parent[i]!=i: parent[i]=parent[parent[i]]; i=parent[i]
        return i
    internal=[]
    for i,j,distance in joins(eligible,eligible,True):
        a,b=find(i),find(j); parent[max(a,b)]=min(a,b)
        internal.append((eligible.iloc[i].path,eligible.iloc[j].path,distance))
    pd.DataFrame(internal,columns=['path_a','path_b','hamming']).to_csv(out/'internal_phash_candidates.csv',index=False)
    eligible['component']=[find(i) for i in range(len(eligible))]
    eligible['area']=eligible.width*eligible.height
    ordered=eligible.sort_values(['component','area','path'],ascending=[True,False,True]); duplicate=ordered.component.duplicated()
    ordered.loc[duplicate,['path','md5','wnid','component']].to_csv(out/'internal_component_reserve.csv',index=False)
    final=allocate(ordered.loc[~duplicate].drop(columns='area'))
    final.to_csv(out/'disjoint_real_pools.csv',index=False)
    final.groupby(['pool','wnid']).size().rename('count').reset_index().to_csv(out/'pool_class_counts.csv',index=False)
    final.groupby(['pool','side_bucket']).size().rename('count').reset_index().to_csv(out/'pool_resolution_counts.csv',index=False)
    refs_stats=refs.groupby('source').size().to_dict()
    stats=dict(radius=RADIUS,initial_candidates=len(pool),reference_counts=refs_stats,exact_md5_candidates=int(exact.sum()),
               qwen_vs_legacy_exact_md5=int(qwen.md5.isin(set(protected.md5)).sum()),qwen_vs_legacy_phash_pairs=len(qwen_cross),
               qwen_vs_legacy_flagged_images=int(qwen_cross.qwen_path.nunique()),
               cross_phash_pairs=len(cross),cross_candidates_unique=len(flag_paths),cross_pairs_by_source=cross.source.value_counts().to_dict(),
               after_cross_reserve=len(eligible),internal_phash_pairs=len(internal),internal_component_reserve=int(duplicate.sum()),
               final_pool_candidates=len(final),pool_counts=final.pool.value_counts().to_dict(),pool_wnid_counts=final.groupby('pool').wnid.nunique().to_dict(),
               final_md5_unique=int(final.md5.nunique()),final_stem_unique=int(final.stem.nunique()),
               final_components_unique=int(final.component.nunique()))
    (out/'leakage_summary.json').write_text(json.dumps(stats,indent=2)+'\n',encoding='utf8'); print(json.dumps(stats,indent=2),flush=True)


if __name__=='__main__': main()
