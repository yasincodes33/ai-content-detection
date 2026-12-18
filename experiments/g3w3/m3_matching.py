"""Evaluate strict and soft ImageNet-proxy constrained DINO matching on select only."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from match_candidates import class_random

BONUS = 0.10
K = 150


def assign(indices, objective, fallback, fallback_scores, nref):
    n, k = indices.shape
    valid = np.isfinite(objective)
    rows = np.broadcast_to(np.arange(n)[:, None], (n, k))[valid]
    cols = indices[valid]
    costs = 3 - objective[valid].astype(np.float64)
    missing = ~((indices == fallback[:, None]) & valid).any(axis=1)
    rows = np.concatenate([rows, np.flatnonzero(missing)])
    cols = np.concatenate([cols, fallback[missing]])
    costs = np.concatenate([costs, 3 - fallback_scores[missing]])
    graph = csr_matrix((costs, (rows, cols)), shape=(n, nref))
    left, right = min_weight_full_bipartite_matching(graph)
    if len(left) != n or len(np.unique(right)) != n:
        raise ValueError('Capacity-one matching incomplete')
    result = np.empty(n, dtype=int)
    result[left] = right
    return result


def compute(left, right, proxy, arrays, lookup, modes):
    fallback, fallback_ranks = class_random(left, right, proxy)
    if (fallback_ranks == 0).any():
        raise ValueError('No guaranteed legal strict assignment; review class capacities')
    classes = {value: index for index, value in enumerate(sorted(set(right.wnid) | set(proxy.filter(regex=r'^wnid_').values.ravel())))}
    allowed = proxy.set_index('path').loc[left.path, [f'wnid_{i}' for i in range(1, 11)]].to_numpy()
    allowed_codes = np.vectorize(classes.get)(allowed)
    ref_codes = np.array([classes[x] for x in right.wnid])
    membership = np.zeros((len(left), len(classes)), dtype=bool)
    membership[np.arange(len(left))[:, None], allowed_codes] = True
    q = np.asarray(arrays[[lookup[x] for x in left.path]], dtype=np.float32)
    r = np.asarray(arrays[[lookup[x] for x in right.path]], dtype=np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    r /= np.linalg.norm(r, axis=1, keepdims=True)
    fallback_cos = (q * r[fallback]).sum(axis=1)
    reference = torch.from_numpy(r).to('cuda')
    codes = torch.from_numpy(ref_codes).to('cuda')
    found = {m: ([], []) for m in modes}
    for start in range(0, len(q), 64):
        query = torch.from_numpy(q[start:start+64]).to('cuda')
        scores = query @ reference.T
        mask = torch.from_numpy(membership[start:start+64]).to('cuda')[:, codes]
        for mode in modes:
            objective = scores.masked_fill(~mask, -torch.inf) if mode == 'strict' else scores + BONUS * mask
            values, indices = objective.topk(min(K, len(right)), dim=1)
            found[mode][0].append(indices.cpu().numpy())
            found[mode][1].append(values.cpu().numpy())
    results = []
    for mode in modes:
        indices, values = [np.concatenate(part) for part in found[mode]]
        assignment = assign(indices, values, fallback, fallback_cos + (BONUS if mode == 'soft' else 0), len(right))
        classes_selected = right.wnid.iloc[assignment].to_numpy()
        agreement = allowed == classes_selected[:, None]
        rank = np.where(agreement.any(axis=1), agreement.argmax(axis=1) + 1, 0)
        if mode == 'strict' and (rank == 0).any():
            raise ValueError('Strict class restriction violated')
        cosine = (q * r[assignment]).sum(axis=1)
        result = pd.DataFrame(dict(split=left.split, method='M3_'+mode, ai_path=left.path, real_path=right.path.iloc[assignment].to_numpy(), prompt_id=left.prompt_id, model=left.model, content_domain=left.top_category, real_wnid=classes_selected, own_cosine=cosine, rank=rank, topk=K))
        assert result.real_path.is_unique
        results.append(result)
        print(mode, len(result), 'top10', (rank>0).mean(), 'dino', cosine.mean(), flush=True)
    return pd.concat(results, ignore_index=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--features',type=Path,required=True)
    p.add_argument('--split',choices=['select','train'],required=True)
    p.add_argument('--mode',choices=['both','strict','soft'],default='both')
    a=p.parse_args()
    ai=pd.read_csv(a.source/'ai_split.csv'); real=pd.read_csv(a.source/'real_candidate_assignment.csv'); proxy=pd.read_csv(a.source/'class_proxy_top10.csv')
    reserve=set(pd.read_csv(a.out/'semantic_real_reserve.csv').path)
    left=ai[ai.split.eq(a.split)].sort_values('path').reset_index(drop=True)
    right=real[real.split.eq(a.split)&~real.path.isin(reserve)].sort_values('path').reset_index(drop=True)
    base=a.features/'dinov3_l16'; rows=pd.read_csv(base/'rows.csv'); arr=np.load(base/'cls.npy',mmap_mode='r'); done=np.load(base/'done.npy')
    assert rows.path.is_unique and len(rows)==len(arr)==len(done) and (done==1).all()
    result=compute(left,right,proxy,arr,dict(zip(rows.path,range(len(rows)))),['strict','soft'] if a.mode=='both' else [a.mode])
    result.to_csv(a.out/f'm3_{a.split}_pairs.csv',index=False,float_format='%.6f')
    (a.out/'m3_protocol.json').write_text(json.dumps(dict(strict='Only top10 proxy WNID',soft=f'DINO cosine + {BONUS} if top10 class',candidate_k=K,capacity_one=True,feasibility='Add unique legal M0 edges to candidate graph',selection='select only; report class and independent B32, visual comparison; common M2 validation/calibration/test preserved'),indent=2)+'\n')


if __name__=='__main__': main()
