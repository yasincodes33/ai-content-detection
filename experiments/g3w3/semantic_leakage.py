"""Semantic screening of matched new images against old feature stores and split peers.

Scores are review candidates, not duplicate labels. Real candidates with high scores
are reserved conservatively; Qwen candidates are recorded separately for adjudication.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def matrix(x):
    return torch.nn.functional.normalize(torch.from_numpy(np.asarray(x,dtype=np.float32)),dim=1).to('cuda',torch.float16)


def nearest(query,reference,keys,source,query_keys,threshold=.95):
    r=matrix(reference); output=[]
    for start in range(0,len(query),256):
        q=matrix(query[start:start+256]); scores,indices=(q@r.T).topk(min(3,len(r)),dim=1)
        s=scores.float().cpu().numpy(); ix=indices.cpu().numpy()
        for i in np.flatnonzero(s[:,0]>=threshold-.002):
            qv=query[start+i].astype(np.float32); qv/=np.linalg.norm(qv)
            for j in ix[i]:
                rv=np.asarray(reference[j],dtype=np.float32); norm=np.linalg.norm(rv)
                score=float(qv@rv/norm) if norm else 0.
                if score>=threshold:
                    output.append(dict(path=query_keys[start+i],reference_source=source,reference_key=keys[j],cosine=score))
    del r; return output


def legacy_sources(repo):
    root=repo/'features/dinov3_l16/rc256'
    names=['jpeg_only/train_v2','clean/val_v2','clean/val_sd14','clean/test_official','clean/cocoai_test','clean/wildaigc','clean/g7d_K0','clean/fit','clean/dev','clean/test','clean/t2']
    for name in names:
        folder=root/name; fp=folder/'L24_avg.npy'; rp=folder/'rows.csv'
        if not fp.is_file() or not rp.is_file(): continue
        rows=pd.read_csv(rp,usecols=['path']); arr=np.load(fp,mmap_mode='r')
        assert len(rows)==len(arr)
        keys=rows.path.to_numpy()
        if name=='clean/g7d_K0': keys=np.array([f'local_ref_{i}' for i in range(len(rows))])
        yield name,arr,keys
    extra=repo/'features/g3w'; manifest=repo/'results/g3w'
    for name in ['openfake_train','openfake_dev','openfake_test','reddit_train','reddit_dev','modern_train','phone_train','fodb_train','fodb_dev','fodb_test','own60','frontier_test']:
        file=extra/f'{name}.npy'; meta=extra/f'{name}.json'; rows_path=manifest/f'{name}.csv'
        if not all(x.is_file() for x in (file,meta,rows_path)):continue
        arr=np.load(file,mmap_mode='r'); views=json.loads(meta.read_text())['views']; idx=views.index('raw') if 'raw' in views else 0
        rows=pd.read_csv(rows_path,usecols=['key']); assert len(rows)==len(arr)
        keys=np.array([f'local_ref_{i}' for i in range(len(rows))]); data=arr[:,idx,-1024:]
        yield name,data,keys


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--repo',type=Path,required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--features',type=Path,required=True); a=p.parse_args()
    pairs=pd.read_csv(a.out/'matching_variants.csv'); rows=pd.read_csv(a.features/'dinov3_l16/rows.csv'); vectors=np.load(a.features/'dinov3_l16/avg.npy',mmap_mode='r'); lookup={path:i for i,path in enumerate(rows.path)}
    paths=sorted(set(pairs.ai_path)|set(pairs.real_path)); knownfile=a.out/'semantic_checked.csv'; hitsfile=a.out/'legacy_semantic_candidates.csv'
    known=set(pd.read_csv(knownfile).path) if knownfile.exists() else set(); pending=[x for x in paths if x not in known]
    coverage=[]; hits=[]; query=vectors[[lookup[x] for x in pending]]
    for source,reference,keys in legacy_sources(a.repo):
        coverage.append(dict(source=source,reference_rows=len(reference),new_queries=len(pending)))
        if pending: hits.extend(nearest(query,reference,keys,source,pending))
        print('legacy',source,len(reference),flush=True)
    pd.DataFrame(coverage).to_csv(a.out/'semantic_reference_coverage.csv',index=False)
    cols=['path','reference_source','reference_key','cosine']; legacy=pd.DataFrame(hits,columns=cols)
    if hitsfile.exists(): legacy=pd.concat([pd.read_csv(hitsfile),legacy],ignore_index=True)
    legacy.to_csv(hitsfile,index=False,float_format='%.6f'); pd.DataFrame({'path':sorted(known|set(pending))}).to_csv(knownfile,index=False)
    current=legacy[legacy.path.isin(paths)]; current.to_csv(a.out/'semantic_current_legacy_candidates.csv',index=False,float_format='%.6f')
    ai=set(pairs.ai_path); real=set(pairs.real_path)
    # A high score does not establish identity. Given the ample real reserve, avoid rather than rely on such pairs.
    reserve=set(current.path)&real
    splits={}
    for name,group in pairs.groupby('split'): splits[name]=set(group.ai_path)|set(group.real_path)
    cross=[]
    splitnames=sorted(splits)
    clip_rows=pd.read_csv(a.features/'clip_l14/rows.csv'); clip_lookup={path:i for i,path in enumerate(clip_rows.path)}
    clip=np.load(a.features/'clip_l14/cls.npy',mmap_mode='r')
    for i,left in enumerate(splitnames):
        for right in splitnames[i+1:]:
            lp,rp=sorted(splits[left]),sorted(splits[right]); assert set(lp).isdisjoint(rp)
            q=vectors[[lookup[x] for x in lp]]; r=vectors[[lookup[x] for x in rp]]
            cross.extend(nearest(q,r,np.array(rp),f'new_{right}_dino_avg',lp,threshold=.985))
            cq=clip[[clip_lookup[x] for x in lp]]; cr=clip[[clip_lookup[x] for x in rp]]
            cross.extend(nearest(cq,cr,np.array(rp),f'new_{right}_clip_cls',lp,threshold=.985))
    cross=pd.DataFrame(cross,columns=cols); cross.to_csv(a.out/'semantic_cross_split_candidates.csv',index=False,float_format='%.6f')
    for row in cross.itertuples():
        if row.path in real: reserve.add(row.path)
        if row.reference_key in real: reserve.add(row.reference_key)
    prior=a.out/'semantic_real_reserve.csv'; previously=set(pd.read_csv(prior).path) if prior.exists() else set()
    pd.DataFrame({'path':sorted(previously|reserve)}).to_csv(prior,index=False)
    qwen=current[current.path.isin(ai)]; qwen.to_csv(a.out/'qwen_semantic_legacy_candidates.csv',index=False,float_format='%.6f')
    qcross=cross[cross.path.isin(ai)&cross.reference_key.isin(ai)]; qcross.to_csv(a.out/'qwen_semantic_cross_split_candidates.csv',index=False,float_format='%.6f')
    summary=dict(legacy_threshold=.95,cross_split_threshold=.985,unique_new_paths=len(paths),previously_checked=len(known),new_queries=len(pending),legacy_current_pairs=len(current),new_real_reserve=len(reserve-previously),total_real_reserve=len(previously|reserve),qwen_legacy_candidates=len(qwen),qwen_cross_split_candidates=len(qcross),semantic_cross_split_pairs=len(cross))
    (a.out/'semantic_screen_summary.json').write_text(json.dumps(summary,indent=2)+'\n'); print(summary,flush=True)


if __name__=='__main__': main()
