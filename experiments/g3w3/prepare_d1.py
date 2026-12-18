"""W3-D: deterministic development-PNG JPEG conversion, original files untouched."""
import argparse
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, JpegImagePlugin, __version__ as pillow_version

METHODS=('M0','M1','M2','M3')
DEVELOPMENT=('train','select','calibration')
SAMPLING={'4:4:4':0,'4:2:2':1,'4:2:0':2}
DERIVED_PREFIX='ai-content-detection/data/g3w3/w3d/jpeg/'


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def pixel_digest(image):
    return digest(f'{image.width}x{image.height}:'.encode()+image.tobytes())


def manifest_path(repo, method):
    folder='w3c_m3' if method=='M3' else 'w3c'
    return repo/'results/g3w3'/folder/f'dataset_{method}.csv'


def load_manifests(repo):
    manifests={method:pd.read_csv(manifest_path(repo,method)) for method in METHODS}
    base=manifests['M2']
    for method,data in manifests.items():
        assert len(data)==36000 and data.path.is_unique and data.sha256.is_unique
        assert data[data.y.eq(1)][['path','split','sha256']].sort_values('path').reset_index(drop=True).equals(base[base.y.eq(1)][['path','split','sha256']].sort_values('path').reset_index(drop=True))
        assert data[data.split.ne('train')].reset_index(drop=True).equals(base[base.split.ne('train')].reset_index(drop=True))
    return manifests


def profile_and_plan(manifests):
    real=pd.concat([x[x.y.eq(0)&x.split.eq('train')] for x in manifests.values()]).drop_duplicates('path')
    eligible=real[real.quality.between(1,100)&real.subsampling.isin(SAMPLING)]
    profiles=eligible.groupby(['quality','subsampling']).size().rename('count').reset_index().sort_values(['quality','subsampling']).reset_index(drop=True)
    profiles['probability']=profiles['count']/profiles['count'].sum()
    png=manifests['M2'].query("y==1 and format=='PNG' and split in @DEVELOPMENT").sort_values('path').copy()
    rng=np.random.default_rng(20261218)
    for split in DEVELOPMENT:
        rows=png.index[png.split.eq(split)]
        # Exact largest-remainder allocation per split avoids random profile drift.
        targets=profiles.probability.to_numpy()*len(rows); counts=np.floor(targets).astype(int)
        remainder=len(rows)-counts.sum(); counts[np.argsort(-(targets-counts),kind='stable')[:remainder]]+=1
        assigned=np.repeat(np.arange(len(profiles)),counts); rng.shuffle(assigned)
        png.loc[rows,'target_quality']=profiles.quality.iloc[assigned].to_numpy()
        png.loc[rows,'target_subsampling']=profiles.subsampling.iloc[assigned].to_numpy()
    png['target_quality']=png.target_quality.astype(int)
    assert png.path.is_unique and not png.split.eq('test').any()
    return profiles,png[['path','split','model','prompt_id','sha256','pixel_sha256','width','height','target_quality','target_subsampling']],len(real),len(eligible)


def convert_one(project, derived, row):
    relative=Path(row.path).relative_to('Qwen-Image-Bench/images').with_suffix('.jpg')
    target=derived/relative
    raw=(project/row.path).read_bytes()
    if digest(raw)!=row.sha256: raise ValueError(f'Source changed: {row.path}')
    with Image.open(io.BytesIO(raw)) as source:
        if source.format!='PNG' or source.size!=(row.width,row.height): raise ValueError(f'Bad PNG: {row.path}')
        rgb=source.convert('RGB')
        if pixel_digest(rgb)!=row.pixel_sha256: raise ValueError(f'Pixels changed: {row.path}')
    buffer=io.BytesIO(); rgb.save(buffer,format='JPEG',quality=int(row.target_quality),subsampling=SAMPLING[row.target_subsampling],optimize=False,progressive=False)
    encoded=buffer.getvalue()
    with Image.open(io.BytesIO(encoded)) as check:
        check.load()
        assert check.format=='JPEG' and check.size==rgb.size and JpegImagePlugin.get_sampling(check)==SAMPLING[row.target_subsampling]
        pixel=pixel_digest(check.convert('RGB'))
        # Actual final quantization table fingerprint, not inferred historical quality.
        qhash=digest(json.dumps(check.quantization,sort_keys=True).encode())
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists() and digest(target.read_bytes())!=digest(encoded): raise ValueError(f'Derived file changed: {target}')
    if not target.exists(): target.write_bytes(encoded)
    return dict(source_path=row.path,derived_path=DERIVED_PREFIX+relative.as_posix(),split=row.split,model=row.model,prompt_id=row.prompt_id,source_sha256=row.sha256,source_pixel_sha256=row.pixel_sha256,sha256=digest(encoded),pixel_sha256=pixel,width=row.width,height=row.height,quality=row.target_quality,subsampling=row.target_subsampling,bytes=len(encoded),qtables_sha256=qhash)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,required=True);p.add_argument('--project',type=Path,required=True);p.add_argument('--derived',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=5);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);a.derived.mkdir(parents=True,exist_ok=True)
    manifests=load_manifests(a.repo);profiles,plan,real_count,eligible_count=profile_and_plan(manifests)
    profiles.to_csv(a.out/'d1_joint_profile.csv',index=False);plan.to_csv(a.out/'d1_conversion_plan.csv',index=False)
    records=[]
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for start in range(0,len(plan),100):
            records.extend(pool.map(lambda row: convert_one(a.project,a.derived,row),plan.iloc[start:start+100].itertuples(index=False)))
            if start%1000==0: print('JPEG',len(records),'/',len(plan),flush=True)
    converted=pd.DataFrame(records); assert len(converted)==len(plan) and converted.derived_path.is_unique and converted.sha256.is_unique and converted.pixel_sha256.is_unique
    converted.to_csv(a.out/'d1_conversion_index.csv',index=False)
    index=converted.set_index('source_path'); reports={}
    for method,original in manifests.items():
        data=original.copy();data['source_path']=data.path;data['source_sha256']=data.sha256;data['source_pixel_sha256']=data.pixel_sha256;data['operation']='original'
        mask=data.path.isin(index.index); updates=index.loc[data.loc[mask,'path']]
        for target,col in [('path','derived_path'),('sha256','sha256'),('pixel_sha256','pixel_sha256'),('quality','quality'),('subsampling','subsampling')]: data.loc[mask,target]=updates[col].to_numpy()
        data.loc[mask,'format']='JPEG';data.loc[mask,'operation']='png_to_jpeg'
        assert data.path.is_unique and data.sha256.is_unique and data.pixel_sha256.is_unique
        assert data[data.split.eq('test')][original.columns].reset_index(drop=True).equals(original[original.split.eq('test')].reset_index(drop=True))
        assert data[data.split.isin(DEVELOPMENT)].format.eq('JPEG').all()
        assert data[['width','height','y','split','pair_id']].equals(original[['width','height','y','split','pair_id']])
        file=a.out/f'dataset_{method}_D1.csv';data.to_csv(file,index=False,float_format='%.6f',lineterminator='\n')
        reports[method]=dict(rows=len(data),converted=int(mask.sum()),input_sha256=digest(manifest_path(a.repo,method).read_bytes()),manifest_sha256=digest(file.read_bytes()))
    summary=dict(pillow=pillow_version,seed=20261218,real_train_unique_profiles=real_count,real_train_known_profiles=eligible_count,converted=len(converted),split_counts=converted.groupby('split').size().to_dict(),derived_bytes=int(converted.bytes.sum()),original_dimensions_preserved=True,test_rows_preserved=True,manifests=reports)
    (a.out/'d1_summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__': main()
