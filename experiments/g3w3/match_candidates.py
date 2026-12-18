"""Capacity-one M0/CLIP/DINO matching; all methods use the identical real pool."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching


def topk_cosine(query,reference,k,device='cuda',batch=128):
    if not len(query) or not len(reference): raise ValueError('Empty query or reference pool')
    ref=torch.nn.functional.normalize(torch.from_numpy(reference).to(device,torch.float32),dim=-1)
    all_index=[]; all_score=[]
    for start in range(0,len(query),batch):
        q=torch.nn.functional.normalize(torch.from_numpy(query[start:start+batch]).to(device,torch.float32),dim=-1)
        scores,indices=(q@ref.T).topk(min(k,len(ref)),dim=1)
        all_index.append(indices.cpu().numpy()); all_score.append(scores.float().cpu().numpy())
    return np.concatenate(all_index),np.concatenate(all_score)


def optimal_assignment(indices,scores,nreference):
    n,k=indices.shape
    if n>nreference: raise ValueError(f'Insufficient candidates: {nreference} < {n}')
    # scipy's sparse solver treats zero entries as absent; cosine costs lie in [1,3].
    costs=2-scores.ravel().astype(np.float64)
    graph=csr_matrix((costs,(np.repeat(np.arange(n),k),indices.ravel())),shape=(n,nreference))
    left,right=min_weight_full_bipartite_matching(graph)
    if len(left)!=n: raise ValueError(f'Incomplete matching: {len(left)} < {n}')
    assignment=np.empty(n,dtype=int); assignment[left]=right
    ranks=(indices==assignment[:,None]).argmax(axis=1)
    assert len(np.unique(assignment))==n
    return assignment,scores[np.arange(n),ranks],ranks+1


def match_embedding(query,reference,device):
    if len(query)>len(reference): raise ValueError('Insufficient real candidates')
    indices,scores=topk_cosine(query,reference,min(800,len(reference)),device)
    for k in (100,200,400,800):
        actual=min(k,len(reference))
        try: return (*optimal_assignment(indices[:,:actual],scores[:,:actual],len(reference)),actual)
        except ValueError:
            if actual==len(reference): break
    raise ValueError('Sparse capacity matching infeasible at top 800; inspect candidates')


def class_random(ai,real,proxy):
    assert proxy.path.is_unique
    if len(ai)>len(real): raise ValueError('Insufficient candidates for random baseline')
    rng=np.random.default_rng(42); lookup={}
    # Stable seeded priorities survive candidate removals, so a reserve update does not
    # arbitrarily redraw every unrelated class in the baseline.
    priority={i:hashlib.sha256(f'42:M0:{path}'.encode()).digest() for i,path in real.path.items()}
    for wnid,part in real.groupby('wnid'):
        lookup[wnid]=sorted(part.index,key=priority.get,reverse=True)
    available=set(real.index); assignments={}; ranks={}
    proxy=proxy.set_index('path')
    for i in rng.permutation(len(ai)):
        row=proxy.loc[ai.iloc[i].path]; selected=None
        for rank in range(1,11):
            wnid=row[f'wnid_{rank}']; choices=lookup.get(wnid,[])
            while choices and choices[-1] not in available: choices.pop()
            if choices: selected=choices.pop(); break
        if selected is None:
            selected=min(available,key=priority.get); rank=0
        available.remove(selected); assignments[i]=selected; ranks[i]=rank
    return np.array([assignments[i] for i in range(len(ai))]),np.array([ranks[i] for i in range(len(ai))])


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--out',type=Path,required=True); p.add_argument('--features',type=Path,required=True)
    p.add_argument('--exclude-real',type=Path); p.add_argument('--device',default='cuda'); a=p.parse_args()
    ai=pd.read_csv(a.out/'ai_split.csv'); real=pd.read_csv(a.out/'real_candidate_assignment.csv'); proxy=pd.read_csv(a.out/'class_proxy_top10.csv')
    if a.exclude_real is not None:
        if not a.exclude_real.is_file(): raise FileNotFoundError(a.exclude_real)
        real=real[~real.path.isin(pd.read_csv(a.exclude_real).path)]
    assert set(ai.split)==set(real.split)=={'train','select','calibration','test'}
    assert ai.path.is_unique and real.path.is_unique and proxy.path.is_unique
    assert set(ai.path)<=set(proxy.path)
    ai=ai.sort_values('path').reset_index(drop=True); real=real.sort_values('path').reset_index(drop=True)
    mappings={}; arrays={}
    for model in ('dinov3_l16','clip_l14'):
        base=a.features/model; row=pd.read_csv(base/'rows.csv'); done=np.load(base/'done.npy')
        if not (done==1).all(): raise ValueError(f'Incomplete extraction {model}')
        assert row.path.is_unique
        mappings[model]={p:i for i,p in enumerate(row.path)}; arrays[model]=np.load(base/'cls.npy',mmap_mode='r')
        assert len(row)==len(done)==len(arrays[model]) and set(ai.path)|set(real.path)<=set(row.path)
    outputs=[]; stats=[]
    for split in ('train','select','calibration','test'):
        left=ai[ai.split.eq(split)].reset_index(drop=True); right=real[real.split.eq(split)].reset_index(drop=True)
        # Prior GenImage pilot chooses fixed validation/calibration/test real lists via DINOv3;
        # compare the alternative methods on training and model-selection images only.
        methods=('M0','M1','M2') if split in ('train','select') else ('M2',)
        for method in methods:
            if method=='M0':
                assignment,ranks=class_random(left,right,proxy); scores=np.full(len(left),np.nan); k=10
            else:
                model='clip_l14' if method=='M1' else 'dinov3_l16'; lookup=mappings[model]; vectors=arrays[model]
                q=vectors[[lookup[x] for x in left.path]]; r=vectors[[lookup[x] for x in right.path]]
                assignment,scores,ranks,k=match_embedding(q,r,a.device)
            pair=pd.DataFrame(dict(split=split,method=method,ai_path=left.path,real_path=right.path.iloc[assignment].to_numpy(),
                prompt_id=left.prompt_id,model=left.model,content_domain=left.top_category,real_wnid=right.wnid.iloc[assignment].to_numpy(),
                own_cosine=scores,rank=ranks,topk=k))
            assert len(pair)==len(left) and pair.real_path.is_unique
            outputs.append(pair)
            stats.append(dict(split=split,method=method,pairs=len(pair),candidate_count=len(right),topk=k,
                 median_own_cosine=None if method=='M0' else float(np.median(scores)),median_rank=float(np.median(ranks)),
                 class_fallback=int((ranks==0).sum()) if method=='M0' else None))
            print(stats[-1],flush=True)
    complete=pd.concat(outputs,ignore_index=True); complete.to_csv(a.out/'matching_variants.csv',index=False,float_format='%.6f')
    pd.DataFrame(stats).to_csv(a.out/'matching_stats.csv',index=False)
    (a.out/'matching_protocol.json').write_text(json.dumps(dict(M0='CLIP B32 ImageNet-class proxy with seeded random capacity-one class sample',M1='CLIP L14 final CLS cosine sparse assignment',M2='DINOv3 L16 final CLS cosine sparse assignment',fixed_development_and_test_real_method='M2 (predeclared based on previous GenImage pilot)',own_cosine_comparable=False),indent=2)+'\n')


if __name__=='__main__': main()
