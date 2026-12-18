"""Local S2 semantic audit; private paths/feature data are never written to public outputs."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,required=True);p.add_argument('--project',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--features',type=Path,required=True);a=p.parse_args()
    sys.path.insert(0,str(a.repo)); from src.features.backbones import Backbone; from src.features.preprocess import Preprocess,read_rgb,to_tensor
    from pillow_heif import register_heif_opener;register_heif_opener()
    from semantic_leakage import nearest
    raw=pd.read_csv(a.project/'Sinav Seti/S2.csv',sep=';'); assert len(raw)==118
    cached=a.features/'s2_private_avg.npy'
    if cached.exists(): reference=np.load(cached);assert reference.shape==(len(raw),1024)
    else:
        backbone=Backbone('dinov3_l16',device='cuda'); prep=Preprocess(res=256); vectors=[]
        with torch.inference_mode():
            for start in range(0,len(raw),16):
                x=torch.stack([to_tensor(prep.geometry(read_rgb(a.project/'Sinav Seti'/path))) for path in raw.dosya.iloc[start:start+16]])
                out=backbone.safe_call(x)['L24_avg'].float(); vectors.append(torch.nn.functional.normalize(out,dim=1).half().cpu().numpy())
        reference=np.concatenate(vectors);np.save(cached,reference);del backbone;torch.cuda.empty_cache()
    rows=pd.read_csv(a.features/'dinov3_l16/rows.csv'); paths=rows.path.to_list()
    features=np.load(a.features/'dinov3_l16/avg.npy',mmap_mode='r'); query=features
    hits=nearest(query,reference,np.array([f'private_s2_{i}' for i in range(len(raw))]),'S2_local',paths,threshold=.95)
    data=pd.DataFrame(hits,columns=['path','reference_source','reference_key','cosine']); data.to_csv(a.out/'s2_semantic_candidates.csv',index=False,float_format='%.6f')
    real=set(rows[rows.kind.eq('real')].path); ai=set(rows[rows.kind.eq('ai')].path);reserve=set(data.path)&real; prior=a.out/'semantic_real_reserve.csv'; previous=set(pd.read_csv(prior).path) if prior.exists() else set()
    pd.DataFrame({'path':sorted(previous|reserve)}).to_csv(prior,index=False)
    summary=dict(reference_rows=len(raw),queries=len(paths),candidate_pairs=len(data),new_real_reserve=len(reserve-previous),qwen_candidates=int(data.path.isin(ai).sum()))
    (a.out/'s2_semantic_summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(summary)


if __name__=='__main__': main()
