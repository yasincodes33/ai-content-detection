"""Deterministic visual-quality sample of converted images; no test pixels."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from skimage.metrics import structural_similarity
from prepare_d1 import DERIVED_PREFIX


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',type=Path,required=True);p.add_argument('--derived',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=pd.read_csv(a.out/'d1_conversion_index.csv');rng=np.random.default_rng(42)
    sampled=[]
    for _,group in rows.groupby('model'):
        sampled.extend(rng.choice(group.index,4,replace=False).tolist())
    # Include all extremely low quality conversions and four selected from each quality band.
    sampled.extend(rows.index[rows.quality.lt(30)].tolist());rows['quality_band']=pd.cut(rows.quality,[-1,29,69,89,94,100],labels=['<30','30-69','70-89','90-94','95-100'])
    for _,group in rows.groupby('quality_band',observed=True): sampled.extend(rng.choice(group.index,min(4,len(group)),replace=False).tolist())
    selected=rows.loc[sorted(set(sampled))]
    def run(row):
        with Image.open(a.project/row.source_path) as im,Image.open(a.derived/Path(row.derived_path).relative_to(DERIVED_PREFIX.rstrip('/'))) as jpg:
            original=np.asarray(im.convert('RGB'),dtype=np.float32);transformed=np.asarray(jpg.convert('RGB'),dtype=np.float32)
            mse=float(((original-transformed)**2).mean());psnr=10*np.log10(255**2/max(mse,1e-12));ssim=structural_similarity(np.asarray(im.convert('L')),np.asarray(jpg.convert('L')),data_range=255)
        return dict(source_path=row.source_path,derived_path=row.derived_path,split=row.split,model=row.model,quality=row.quality,subsampling=row.subsampling,quality_band=str(row.quality_band),psnr_rgb=psnr,ssim_luma=ssim)
    with ThreadPoolExecutor(max_workers=4) as pool: result=pd.DataFrame(list(pool.map(run,selected.itertuples(index=False))))
    result.to_csv(a.out/'d1_quality_sample.csv',index=False);metrics=result.groupby('quality_band').agg(n=('quality','size'),psnr_mean=('psnr_rgb','mean'),psnr_min=('psnr_rgb','min'),ssim_mean=('ssim_luma','mean'),ssim_min=('ssim_luma','min'));metrics.to_csv(a.out/'d1_quality_sample_summary.csv');print(metrics.to_string())

if __name__=='__main__':main()
