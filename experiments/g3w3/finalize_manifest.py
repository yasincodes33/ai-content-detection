"""Build three reproducible 36k manifests with common fixed development/test rows."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--preferred',choices=['M0','M1','M2'],required=True);a=p.parse_args()
    out=a.out; pairs=pd.read_csv(out/'matching_variants.csv'); reserve=set(pd.read_csv(out/'semantic_real_reserve.csv').path)
    assert set(pairs.real_path).isdisjoint(reserve)
    ai=pd.read_csv(a.repo/'results/g3w3/w3a/inventory.csv',usecols=['path','sha256','pixel_sha256','width','height','format'])
    realmeta=pd.read_csv(out/'real_candidate_assignment.csv',usecols=['path','md5','width','height','format','quality','subsampling','wnid'])
    physical=pd.read_csv(out/'selected_physical_hashes.csv',usecols=['path','sha256','pixel_sha256','md5_matches']); assert physical.md5_matches.all()
    realmeta=realmeta.merge(physical.drop(columns='md5_matches'),on='path',validate='one_to_one')
    summaries={}; shared=pairs[pairs.split.ne('train')&pairs.method.eq('M2')]
    for method in ('M0','M1','M2'):
        selection=pd.concat([pairs[pairs.split.eq('train')&pairs.method.eq(method)],shared],ignore_index=True)
        assert len(selection)==18000 and selection.ai_path.is_unique and selection.real_path.is_unique
        selection['pair_id']=selection.prompt_id.astype(str).str.zfill(4)+'/'+selection.model
        common=['pair_id','split','prompt_id','model','content_domain','method']
        arows=selection[common+['ai_path']].rename(columns={'ai_path':'path'}).merge(ai,on='path',validate='one_to_one'); arows['y']=1; arows['source']='qwen'; arows['path']='Qwen-Image-Bench/'+arows.path
        rrows=selection[common+['real_path']].rename(columns={'real_path':'path'}).merge(realmeta,on='path',validate='one_to_one'); rrows['y']=0;rrows['source']='genimage_real';rrows['path']='GenImage/'+rrows.path
        data=pd.concat([arows,rrows],ignore_index=True).sort_values(['split','pair_id','y']).reset_index(drop=True)
        assert len(data)==36000 and data.path.is_unique and data.groupby('pair_id').size().eq(2).all()
        assert data.sha256.is_unique and data.pixel_sha256.is_unique
        path=out/f'dataset_{method}.csv';data.to_csv(path,index=False,float_format='%.6f',lineterminator='\n')
        summaries[method]=dict(rows=len(data),splits=data.groupby('split').size().to_dict(),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    summary=dict(preferred_content_matching=a.preferred,final_detector_training_selection='W3-F validation',fixed_select_calibration_test='M2',manifests=summaries)
    (out/'dataset_manifest_summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))


if __name__=='__main__': main()
