"""Independent known-class control using previously recorded GenImage development features."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from threadpoolctl import threadpool_limits


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--repo',type=Path,required=True); p.add_argument('--out',type=Path,required=True); a=p.parse_args()
    base=a.repo/'features'; folders={'M1_clip':base/'clip_l14/rc224/clean/dev','M2_dino':base/'dinov3_l16/rc256/clean/dev'}
    rows=pd.read_csv(folders['M2_dino']/'rows.csv'); assert rows.path.equals(pd.read_csv(folders['M1_clip']/'rows.csv').path)
    query=rows[rows.label.eq(1)].groupby('imagenet_class',group_keys=False).sample(4,random_state=42).sort_index(); real=rows[rows.label.eq(0)].sort_index()
    results=[]; pairs=[]
    for name,folder in folders.items():
        arr=np.load(folder/'L24_cls.npy',mmap_mode='r'); x=arr[query.index].astype(np.float32); y=arr[real.index].astype(np.float32)
        x/=np.linalg.norm(x,axis=1,keepdims=True); y/=np.linalg.norm(y,axis=1,keepdims=True)
        with threadpool_limits(limits=4): similarities=x@y.T
        target=query.imagenet_class.to_numpy(); classes=real.imagenet_class.to_numpy(); top=np.argpartition(-similarities,100,axis=1)[:,:100]; top=np.take_along_axis(top,np.argsort(-np.take_along_axis(similarities,top,axis=1),axis=1),axis=1)
        top_score=np.take_along_axis(similarities,top,axis=1); row_indices=np.repeat(np.arange(len(x)),100)
        graph=csr_matrix((2-top_score.ravel(),(row_indices,top.ravel())),shape=similarities.shape)
        i,j=min_weight_full_bipartite_matching(graph); chosen=np.empty(len(x),dtype=int); chosen[i]=j
        result=dict(method=name,ai=len(x),real_candidates=len(y),top1=float((classes[top[:,0]]==target).mean()),top5=float((classes[top[:,:5]]==target[:,None]).any(axis=1).mean()),top10=float((classes[top[:,:10]]==target[:,None]).any(axis=1).mean()),top30=float((classes[top[:,:30]]==target[:,None]).any(axis=1).mean()),capacity_one_same_class=float((classes[chosen]==target).mean()))
        results.append(result); print(result,flush=True)
        pairs.append(pd.DataFrame(dict(method=name,ai_path=query.path.to_numpy(),ai_class=target,real_path=real.path.to_numpy()[chosen],real_class=classes[chosen],same_class=classes[chosen]==target)))
    data=pd.concat(pairs,ignore_index=True);data.to_csv(a.out/'imagenet_control_pairs.csv',index=False)
    pd.DataFrame(results).to_csv(a.out/'imagenet_control_metrics.csv',index=False)
    wide=data.pivot(index=['ai_class','ai_path'],columns='method',values='same_class').astype(float); grouped=wide.groupby('ai_class').mean(); difference=(grouped['M2_dino']-grouped['M1_clip']).to_numpy();rng=np.random.default_rng(42);boot=difference[rng.integers(0,len(difference),size=(5000,len(difference)))].mean(1)
    pd.DataFrame([dict(metric='capacity_one_same_class',dino_minus_clip=difference.mean(),ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975),resampling='ImageNet class, 5000 seed 42')]).to_csv(a.out/'imagenet_control_bootstrap.csv',index=False)


if __name__=='__main__': main()
