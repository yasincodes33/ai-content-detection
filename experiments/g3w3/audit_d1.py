"""Verify every derived JPEG, source lineage and cross-split exact/pHash candidates."""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
from PIL import Image
from prepare_d1 import METHODS, DERIVED_PREFIX, digest, pixel_digest, load_manifests


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,required=True);p.add_argument('--derived',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=a.out
    sys.path.insert(0,str(a.repo/'experiments/g3w3'));from inventory import fingerprints;from leakage_screen import joins
    conversion=pd.read_csv(out/'d1_conversion_index.csv'); base=load_manifests(a.repo);frames={m:pd.read_csv(out/f'dataset_{m}_D1.csv') for m in METHODS}
    def worker(row):
        path=a.derived/Path(row.derived_path).relative_to(DERIVED_PREFIX.rstrip('/'));raw=path.read_bytes();assert digest(raw)==row.sha256 and len(raw)==row.bytes
        with Image.open(path) as image:
            rgb=image.convert('RGB');assert pixel_digest(rgb)==row.pixel_sha256 and image.size==(row.width,row.height) and image.format=='JPEG';ph,dh=fingerprints(rgb.convert('L'))
        return dict(path=row.derived_path,phash=ph,dhash=dh)
    results=[]
    with ThreadPoolExecutor(max_workers=5) as pool:
        for start in range(0,len(conversion),100):
            results.extend(pool.map(worker,conversion.iloc[start:start+100].itertuples(index=False)))
            if start%1000==0: print('D1 audit JPEG',len(results),'/',len(conversion),flush=True)
    derived=pd.DataFrame(results);derived.to_csv(out/'d1_derived_phash.csv',index=False)
    w=a.repo/'results/g3w3'; old=pd.read_csv(w/'w3a/inventory.csv',usecols=['path','phash','dhash'],dtype=str);old.path='Qwen-Image-Bench/'+old.path
    real=pd.concat([pd.read_csv(w/'w3c/selected_physical_hashes.csv',usecols=['path','phash','dhash'],dtype=str),pd.read_csv(w/'w3c_m3/m3_verified_new_hashes.csv',usecols=['path','phash','dhash'],dtype=str)]).drop_duplicates('path');real.path='GenImage/'+real.path
    lookup=pd.concat([derived,old,real],ignore_index=True);assert lookup.path.is_unique
    combined=pd.concat(frames.values(),ignore_index=True);assert combined.groupby('path').split.nunique().max()==1
    unique=combined.drop_duplicates('path').merge(lookup,on='path',validate='one_to_one');assert len(unique)==combined.path.nunique()
    for key in ['sha256','pixel_sha256','source_sha256','source_pixel_sha256']:
        assert unique.groupby(key).split.nunique().max()==1
    modified=unique[unique.operation.eq('png_to_jpeg')].reset_index(drop=True);unique=unique.reset_index(drop=True);cross=[]
    for i,j,distance in joins(modified,unique):
        left,right=modified.iloc[i],unique.iloc[j]
        if left.split!=right.split: cross.append(dict(path_a=left.path,path_b=right.path,source_a=left.source_path,source_b=right.source_path,split_a=left.split,split_b=right.split,hamming=distance))
    candidates=pd.DataFrame(cross,columns=['path_a','path_b','source_a','source_b','split_a','split_b','hamming']).drop_duplicates();candidates.to_csv(out/'d1_cross_split_phash_candidates.csv',index=False)
    for method,frame in frames.items():
        original=base[method];assert frame[frame.split.eq('test')][original.columns].reset_index(drop=True).equals(original[original.split.eq('test')].reset_index(drop=True))
    summary=dict(derived_verified=len(derived),unique_effective_paths=len(unique),cross_split_exact=0,cross_split_phash_candidates=len(candidates),test_unchanged=True,test_image_files_opened=0,source_unchanged_at_conversion=True)
    (out/'d1_audit_summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(summary,flush=True)

if __name__=='__main__':main()
