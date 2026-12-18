"""Verify completion, common row order, finite unit vectors and provenance."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--features',type=Path,required=True); p.add_argument('--out',type=Path,required=True); a=p.parse_args()
    summary={}; hashes=[]
    for model,fields in [('dinov3_l16',['cls','avg']),('clip_l14',['cls'])]:
        folder=a.features/model; meta=json.loads((folder/'protocol.json').read_text()); rows=pd.read_csv(folder/'rows.csv'); done=np.load(folder/'done.npy'); digest=hashlib.sha256((folder/'rows.csv').read_bytes()).hexdigest();hashes.append(digest)
        assert len(rows)==len(done)==meta['successful']==190501 and (done==1).all() and rows.path.is_unique and digest==meta['row_sha256']
        result={'protocol':meta,'fields':{}}
        for name in fields:
            arr=np.load(folder/f'{name}.npy',mmap_mode='r'); assert arr.shape==(len(rows),1024) and arr.dtype==np.float16
            norms=[]; invalid=0
            for start in range(0,len(arr),8192):
                x=arr[start:start+8192].astype(np.float32); invalid+=int((~np.isfinite(x).all(axis=1)).sum()); norms.extend(np.linalg.norm(x,axis=1).tolist())
            assert invalid==0 and min(norms)>.999 and max(norms)<1.001
            result['fields'][name]=dict(shape=list(arr.shape),dtype=str(arr.dtype),nonfinite_rows=invalid,norm_min=min(norms),norm_median=float(np.median(norms)),norm_max=max(norms))
        summary[model]=result
    assert len(set(hashes))==1
    (a.out/'feature_verification.json').write_text(json.dumps(summary,indent=2)+'\n'); print(json.dumps(summary,indent=2))


if __name__=='__main__': main()
