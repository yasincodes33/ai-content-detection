"""D2 subgroup diagnostics using matched pair scores; no source image reads."""
import argparse
from pathlib import Path
import pandas as pd
from sklearn.metrics import roc_auc_score


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=a.out
    pred=pd.read_csv(out/'d2_predictions.csv');quality=pd.read_csv(out/'d2_quality_rows.csv');plan=pd.read_csv(out/'d2_pair_plan.csv');plan['quality_band']=pd.cut(plan.d2_quality,[29,50,75,94,100],labels=['30-50','51-75','76-94','95-100'])
    original=pd.read_csv(a.repo/'results/g3w3/w3d/dataset_M2_D1.csv');ai=original[original.y.eq(1)][['pair_id','operation']];plan=plan.merge(ai,on='pair_id',validate='one_to_one');plan['original_ai_format']=plan.operation.map({'png_to_jpeg':'PNG','original':'JPEG'})
    p1=pred.merge(plan[['pair_id','quality_band','d2_subsampling','original_ai_format']],on='pair_id',validate='many_to_one');records=[]
    for dim in ['quality_band','d2_subsampling','original_ai_format']:
        for (method,stage,probe,value),group in p1[p1.probe.eq('rc256_pixels')].groupby(['method','stage','probe',dim],observed=True):
            records.append(dict(dimension=dim,value=value,method=method,stage=stage,probe=probe,n=len(group),auc=roc_auc_score(group.y,group.score)))
    pd.DataFrame(records).to_csv(out/'d2_rc256_subgroups.csv',index=False)
    quality=quality.merge(plan[['pair_id','quality_band']],on='pair_id',validate='many_to_one');quality.groupby(['method','split','y','quality_band'],observed=True).agg(n=('y','size'),psnr_mean=('rc256_psnr','mean'),ssim_mean=('rc256_ssim','mean')).to_csv(out/'d2_quality_by_band.csv')

if __name__=='__main__':main()
