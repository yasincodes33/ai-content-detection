"""Build local visual sheets for all W3-B Qwen/legacy perceptual candidates."""
import argparse
import io
import sys
import zipfile
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from PIL import Image,ImageDraw


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--repo',type=Path,required=True); p.add_argument('--project',type=Path,required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--sheets',type=Path,required=True); a=p.parse_args()
    sys.path.insert(0,str(a.repo/'experiments/g3w3')); from leakage_screen import joins
    base=a.repo/'results/g3w3/w3b'; legacy=pd.read_csv(base/'qwen_vs_legacy_candidates.csv'); legacy=legacy[legacy.source.eq('genimage_protected')].copy()
    external=pd.read_csv(a.repo/'features/g3w3/w3b/external_reference.local.csv.gz',dtype={'md5':str,'phash':str}); q=external[external.source.eq('qwen')].reset_index(drop=True); r=external[~external.source.eq('qwen')&external.ok].reset_index(drop=True)
    local=[]
    for i,j,d in joins(q,r): local.append(dict(qwen_path=q.iloc[i].reference,source=r.iloc[j].source,reference=r.iloc[j].reference,hamming=d,exact_md5=q.iloc[i].md5==r.iloc[j].md5))
    rows=pd.concat([legacy,pd.DataFrame(local)],ignore_index=True).sort_values(['qwen_path','hamming','source','reference']).reset_index(drop=True); rows.insert(0,'review_id',range(1,len(rows)+1))
    public=rows.copy(); public.loc[~public.source.eq('genimage_protected'),'reference']='local_reference'; public.to_csv(a.out/'hash_candidate_review_index.csv',index=False)
    fodb=[]
    for part in ['train','dev','test']: fodb.extend(pd.read_csv(a.repo/f'results/g3w/fodb_{part}.csv',usecols=['path']).path)
    fodb=sorted(set(fodb)); a.sheets.mkdir(parents=True,exist_ok=True)
    def reference(row):
        if row.source=='genimage_protected':return Image.open(a.project/'GenImage'/row.reference)
        if row.source=='fodb_local':
            with zipfile.ZipFile(a.project/'FODB/part01.zip') as archive: raw=archive.read(fodb[int(row.reference.rsplit('_',1)[1])])
            return Image.open(io.BytesIO(raw))
        if row.source in ('openfake_local','reddit_local'):
            file,idx=row.reference.rsplit(':',1); idx=int(idx); folder='OpenFake_core' if row.source=='openfake_local' else 'OpenFake_reddit/reddit'
            pf=pq.ParquetFile(a.project/folder/(file+'.parquet')); offset=0
            for group in range(pf.num_row_groups):
                n=pf.metadata.row_group(group).num_rows
                if offset<=idx<offset+n:
                    batch=pf.read_row_group(group,columns=['image']); raw=batch.column(0)[idx-offset].as_py()['bytes']; return Image.open(io.BytesIO(raw))
                offset+=n
        raise ValueError(f'Unexpected source {row.source}')
    for start in range(0,len(rows),12):
        part=rows.iloc[start:start+12]; result=Image.new('RGB',(4*350,((len(part)+3)//4)*204),'white'); draw=ImageDraw.Draw(result)
        for i,row in enumerate(part.itertuples(index=False)):
            x,y=(i%4)*350,(i//4)*204
            with Image.open(a.project/'Qwen-Image-Bench'/row.qwen_path) as left,reference(row) as right:
                for k,image in enumerate((left,right)):
                    image.thumbnail((170,174)); result.paste(image.convert('RGB'),(x+k*175+(175-image.width)//2,y))
            draw.text((x+3,y+176),f'{row.review_id} | H {row.hamming} | {row.source}',fill='black')
            draw.text((x+3,y+190),Path(row.qwen_path).stem,fill='black')
        result.save(a.sheets/f'hash_{start//12+1:02}.jpg',quality=92)


if __name__=='__main__': main()
