"""Recompute historical GenImage-compatible fingerprints for local external images.

Private hashes and identifiers are kept in a local reference file; coverage is public.
"""
import argparse
import hashlib
import io
import json
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image


def hash_bytes(raw, historical_phash):
    with Image.open(io.BytesIO(raw)) as im:
        im.draft('RGB',(128,128))
        rgb=np.asarray(im.convert('RGB').resize((64,64),Image.BILINEAR),dtype=np.float32)
    gray=rgb.mean(axis=2)
    g32=np.asarray(Image.fromarray(gray.astype(np.uint8)).resize((32,32),Image.BILINEAR))
    return hashlib.md5(raw).hexdigest(),historical_phash(g32)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,required=True); p.add_argument('--project',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=6); p.add_argument('--reference-dir',type=Path)
    p.add_argument('--sources',nargs='+',choices=['qwen','s1_local','s2_local','fodb_local','openfake_local','reddit_local'])
    a=p.parse_args(); sys.path.insert(0,str(a.repo)); from src.data.fingerprint import phash
    from pillow_heif import register_heif_opener
    register_heif_opener()
    out=a.out; out.mkdir(parents=True,exist_ok=True); root=a.project
    refdir=a.reference_dir or a.repo/'features/g3w3/w3b'; refdir.mkdir(parents=True,exist_ok=True)
    selected=set(a.sources or ['qwen','s1_local','s2_local','fodb_local','openfake_local','reddit_local'])
    results=[]; counts=[]
    def process(source,items,pool):
        if source not in selected: return
        def work(item):
            identifier,raw=item
            digest=''
            try:
                data=raw.read_bytes() if isinstance(raw,Path) else raw
                digest=hashlib.md5(data).hexdigest()
                md5,hash_=hash_bytes(data,phash)
                return dict(source=source,reference=identifier,md5=md5,phash=hash_,ok=True)
            except (OSError,ValueError,TypeError,AttributeError,Image.DecompressionBombError):
                return dict(source=source,reference=identifier,md5=digest,phash='',ok=False)
        rows=[]
        # ThreadPoolExecutor.map eagerly collects inputs, so callers batch large raw datasets.
        for batch in items:
            rows.extend(pool.map(work,batch))
        results.extend(rows)
        counts.append(dict(source=source,rows=len(rows),successful=sum(r['ok'] for r in rows),failed=sum(not r['ok'] for r in rows)))
        print(counts[-1],flush=True)

    def batches(items,size=32):
        for i in range(0,len(items),size): yield items[i:i+size]

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        qwen=pd.read_csv(a.repo/'results/g3w3/w3a/inventory.csv',usecols=['path'])
        process('qwen',batches([(x,root/'Qwen-Image-Bench'/x) for x in qwen.path]),pool)
        private=sorted(p for p in (root/'Kendi Fotoğraflarım').iterdir() if p.is_file() and p.suffix.lower() in ('.jpg','.jpeg'))
        process('s1_local',batches([(f's1_{i}',p) for i,p in enumerate(private)]),pool)
        s2=pd.read_csv(root/'Sinav Seti/S2.csv',sep=';')
        process('s2_local',batches([(f's2_{i}',root/'Sinav Seti'/r.dosya) for i,r in enumerate(s2.itertuples())]),pool)
        with zipfile.ZipFile(root/'FODB/part01.zip') as z:
            paths=set()
            for split in ('train','dev','test'):
                paths.update(pd.read_csv(a.repo/f'results/g3w/fodb_{split}.csv',usecols=['path']).path)
            def zip_batches():
                keys=sorted(paths)
                for part in batches(keys): yield [(f'fodb_{keys.index(k)}',z.read(k)) for k in part]
            process('fodb_local',zip_batches(),pool)
        for name,folder in [('openfake_local',root/'OpenFake_core'),('reddit_local',root/'OpenFake_reddit/reddit')]:
            def parquet_batches():
                for file in sorted(folder.glob('*.parquet')):
                    offset=0
                    for batch in pq.ParquetFile(file).iter_batches(batch_size=16,columns=['image']):
                        images=batch.column(0).to_pylist()
                        yield [(f'{file.stem}:{offset+i}',im.get('bytes') if im else None) for i,im in enumerate(images)]
                        offset+=len(images)
            process(name,parquet_batches(),pool)
    table=pd.DataFrame(results)
    existing=refdir/'external_reference.local.csv.gz'
    if a.sources and existing.is_file():
        old=pd.read_csv(existing,dtype={'phash':str,'md5':str}); table=pd.concat([old[~old.source.isin(selected)],table],ignore_index=True)
        old_counts=pd.read_csv(out/'external_hash_coverage.csv'); counts=old_counts[~old_counts.source.isin(selected)].to_dict('records')+counts
    table[table.source.eq('qwen')].to_csv(out/'qwen_historical_hashes.csv',index=False)
    table.to_csv(existing,index=False,compression={'method':'gzip','mtime':0})
    pd.DataFrame(counts).to_csv(out/'external_hash_coverage.csv',index=False)


if __name__=='__main__': main()
