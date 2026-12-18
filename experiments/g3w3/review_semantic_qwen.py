"""Reconstruct Qwen legacy-semantic candidates locally for blinded model-free review."""
import argparse
import io
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from PIL import Image,ImageDraw


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,required=True);p.add_argument('--project',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--sheets',type=Path,required=True); a=p.parse_args()
    data=pd.read_csv(a.out/'qwen_semantic_legacy_candidates.csv'); data=data.sort_values(['path','cosine'],ascending=[True,False]).reset_index(drop=True)
    mini=pd.read_csv(a.repo/'configs/splits/mini_v2.csv',usecols=['path','pool_path']).drop_duplicates('path').set_index('path').pool_path.to_dict()
    def resolved(row):
        kind,key=row.reference_source,row.reference_key
        if kind in ('jpeg_only/train_v2','clean/val_v2','clean/val_sd14','clean/test_official'):return 'genimage:'+key
        if kind in ('clean/fit','clean/dev','clean/test'):
            return 'genimage:'+mini[key] if key in mini else 'mini:'+key
        if kind=='clean/cocoai_test': return 'cocoai:'+key
        if kind in ('openfake_train','openfake_test'):
            return kind+':'+key
        return 'unavailable:'+kind+':'+key
    data['identity']=[resolved(r) for r in data.itertuples()]
    grouped=data.groupby(['path','identity'],sort=False)
    unique=data.drop_duplicates(['path','identity']).copy(); unique['source_count']=[len(grouped.get_group((r.path,r.identity))) for r in unique.itertuples()]
    unique=unique.reset_index(drop=True); unique.insert(0,'review_id',range(1,len(unique)+1))
    raw={}; lookups={}
    for name in ('openfake_train','openfake_test'):
        manifest=pd.read_csv(a.repo/f'results/g3w/{name}.csv')
        wanted=[]
        for key in unique[unique.identity.str.startswith(name+':')].identity.unique():
            idx=int(key.rsplit('_',1)[1]); row=manifest.iloc[idx]; wanted.append((key,row.file,int(row.row_index)))
        for file in sorted({x[1] for x in wanted}):
            pf=pq.ParquetFile(a.project/'OpenFake_core'/(file+'.parquet')); offset=0
            for g in range(pf.num_row_groups):
                n=pf.metadata.row_group(g).num_rows; selected=[x for x in wanted if x[1]==file and offset<=x[2]<offset+n]
                if selected:
                    images=pf.read_row_group(g,columns=['image']).column(0)
                    for key,_,ix in selected: raw[key]=images[ix-offset].as_py()['bytes']
                offset+=n
    def reference(identity):
        if identity in raw:return Image.open(io.BytesIO(raw[identity]))
        kind,path=identity.split(':',1); folder={'genimage':'GenImage','mini':'GenImage_mini_v2','cocoai':'COCOAI_test'}.get(kind)
        if folder is None:return None
        try:return Image.open(a.project/folder/path)
        except OSError:return None
    available=[]; a.sheets.mkdir(parents=True,exist_ok=True)
    for start in range(0,len(unique),16):
        part=unique.iloc[start:start+16]; result=Image.new('RGB',(4*350,((len(part)+3)//4)*204),'white');draw=ImageDraw.Draw(result)
        for i,row in enumerate(part.itertuples(index=False)):
            x,y=(i%4)*350,(i//4)*204
            with Image.open(a.project/'Qwen-Image-Bench'/row.path) as left:
                left.thumbnail((170,174)); result.paste(left.convert('RGB'),(x+(175-left.width)//2,y))
            right=reference(row.identity); available.append(right is not None)
            if right is not None:
                with right:
                    right.thumbnail((170,174)); result.paste(right.convert('RGB'),(x+175+(175-right.width)//2,y))
            else: draw.text((x+190,y+80),'Unavailable locally',fill='red')
            draw.text((x+3,y+176),f'{row.review_id} | {row.cosine:.4f} | {row.reference_source}',fill='black')
            draw.text((x+3,y+190),Path(row.path).stem,fill='black')
        result.save(a.sheets/f'semantic_{start//16+1:02}.jpg',quality=91)
    unique['available']=available
    unique.drop(columns='identity').to_csv(a.out/'semantic_review_index.csv',index=False)
    print(f'{len(data)} candidate rows; {len(unique)} unique image-reference pairs; {sum(available)} visually available',flush=True)


if __name__=='__main__': main()
