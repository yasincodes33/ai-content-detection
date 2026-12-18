"""Audit M3 union with existing immutable W3-C variants, then build M3 manifest."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
import pandas as pd


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,required=True);p.add_argument('--project',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--features',type=Path,required=True);p.add_argument('--chosen',choices=['soft','strict'],required=True)
    a=p.parse_args(); source=a.source; out=a.out
    old=pd.read_csv(source/'matching_variants.csv'); pilot=pd.read_csv(out/'m3_select_pairs.csv'); train=pd.read_csv(out/'m3_train_pairs.csv'); assert set(train.method)=={'M3_'+a.chosen}
    union=pd.concat([old,pilot,train],ignore_index=True); union.to_csv(out/'matching_variants.csv',index=False)
    base_reserve=set(pd.read_csv(source/'semantic_real_reserve.csv').path); assert not (base_reserve&set(union.real_path))
    for script in ['semantic_leakage.py','verify_selected.py']:
        args=['--repo',a.repo,'--out',out]
        args+=['--features',a.features] if script=='semantic_leakage.py' else ['--project',a.project]
        subprocess.run([sys.executable,'-u',str(a.repo/'experiments/g3w3'/script),*map(str,args)],check=True)
    sem=json.loads((out/'semantic_screen_summary.json').read_text()); canonical=json.loads((out/'canonical_selected_summary.json').read_text()); after=set(pd.read_csv(out/'semantic_real_reserve.csv').path)
    if after!=base_reserve or sem['semantic_cross_split_pairs'] or canonical['canonical_cross_split_pairs'] or canonical['canonical_cross_split_exact_rows']:
        raise ValueError('New leakage candidate; inspect reserve and rematch before accepting M3')
    original=pd.read_csv(source/'dataset_M2.csv'); common=original[original.split.ne('train')].copy(); original_train=original[original.split.eq('train')]; ai=original_train[original_train.y.eq(1)].copy(); ai['method']='M3'
    physical=pd.read_csv(out/'selected_physical_hashes.csv',usecols=['path','sha256','pixel_sha256','md5_matches']); assert physical.md5_matches.all()
    metadata=pd.read_csv(source/'real_candidate_assignment.csv',usecols=['path','md5','width','height','format','quality','subsampling','wnid']); metadata=metadata.merge(physical.drop(columns='md5_matches'),on='path',validate='one_to_one')
    real=train[['prompt_id','model','content_domain','real_path']].rename(columns={'real_path':'path'}).merge(metadata,on='path',validate='one_to_one'); real['pair_id']=real.prompt_id.astype(str).str.zfill(4)+'/'+real.model; real['split']='train';real['method']='M3';real['y']=0;real['source']='genimage_real';real['path']='GenImage/'+real.path
    assert set(real.pair_id)==set(ai.pair_id)
    manifest=pd.concat([common,ai,real],ignore_index=True)[original.columns].sort_values(['split','pair_id','y']).reset_index(drop=True)
    assert len(manifest)==36000 and manifest.path.is_unique and manifest.sha256.is_unique and manifest.pixel_sha256.is_unique
    assert manifest.groupby(['split','y']).size().to_dict()==original.groupby(['split','y']).size().to_dict()
    assert manifest[manifest.split.ne('train')].reset_index(drop=True).equals(common.reset_index(drop=True))
    file=out/'dataset_M3.csv';manifest.to_csv(file,index=False,float_format='%.6f',lineterminator='\n')
    hashes={f:sha(source/f) for f in ['dataset_M0.csv','dataset_M1.csv','dataset_M2.csv','matching_variants.csv','semantic_real_reserve.csv','class_proxy_top10.csv']}
    report=dict(chosen=a.chosen,rows=len(manifest),sha256=sha(file),original_input_hashes=hashes,splits=manifest.groupby('split').size().to_dict(),common_fixed_development_test=True,semantic=sem,canonical=canonical,added_reserve=len(after-base_reserve))
    (out/'m3_audit_summary.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

if __name__=='__main__': main()
