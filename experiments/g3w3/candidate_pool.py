"""W3-B: rebuild unused GenImage real candidate pool from recorded inventories."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import pandas as pd
import yaml


BAD = ['k1_label_error', 'k2_degenerate', 'k3_leak', 'k5_train_duplicate']
FP = ['generator','split','cls','file','md5','bytes','mode','format','width','height','quality','subsampling','phash']


def legacy_ids(repo):
    hashes, stems, paths = set(), set(), set()
    coverage=[]
    for path in sorted((repo/'configs/splits').glob('*.csv')):
        with path.open(encoding='utf-8-sig',newline='') as file:
            header=next(csv.reader(file))
        columns=[c for c in ('md5','pool_path','path') if c in header]
        if not columns: continue
        table=pd.read_csv(path,usecols=columns,dtype=str)
        if 'md5' in table: hashes.update(table.md5.dropna().str.lower())
        n=0
        for col in ('pool_path','path'):
            if col not in table: continue
            for value in table[col].dropna().str.replace('\\','/',regex=False):
                parts=value.split('/')
                if 'nature' not in parts and 'naute' not in parts: continue
                stem=Path(parts[-1]).stem
                if stem.startswith('n') and '_' in stem:
                    stems.add(stem); paths.add(value); n+=1
        coverage.append(dict(manifest=path.name,rows=len(table),has_md5='md5' in table,real_path_refs=n))
    return hashes,stems,paths,coverage


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,required=True); p.add_argument('--root',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--reference-dir',type=Path)
    args=p.parse_args(); repo,root,out=args.repo,args.root,args.out; out.mkdir(parents=True,exist_ok=True)
    refdir=args.reference_dir or repo/'features/g3w3/w3b'; refdir.mkdir(parents=True,exist_ok=True)
    cfg=yaml.safe_load((repo/'configs/paths.yaml').read_text(encoding='utf8'))['generators']
    fpdir=repo/'data/fingerprints_v1'; flagsfile=repo/'data/noise/flags_v2.parquet'
    used,stems,paths,coverage=legacy_ids(repo)
    pd.DataFrame(coverage).to_csv(out/'legacy_manifest_coverage.csv',index=False)
    flags=pd.read_parquet(flagsfile,filters=[('split','=','train'),('cls','=','nature')])
    report={'historical_train_real_rows':len(flags),'historical_train_real_unique_md5':int(flags.md5.nunique()),'legacy_manifest_md5':len(used),'legacy_real_stems':len(stems),'quality_flags':{k:int(flags[k].sum()) for k in BAD}}
    clean=flags.loc[~flags[BAD].any(axis=1)].copy(); report['after_quality_flags']=len(clean)
    clean=clean.drop_duplicates('md5'); report['after_md5_dedup']=len(clean)
    clean['stem']=clean.file.map(lambda s:Path(s).stem)
    clean['path']=clean.generator.map(lambda s:cfg[s]['pool'])+'/train/nature/'+clean.file
    criteria=pd.DataFrame({'legacy_md5':clean.md5.isin(used),'legacy_stem':clean.stem.isin(stems),'legacy_path':clean.path.isin(paths)})
    report['legacy_exclusion_counts']={k:int(criteria[k].sum()) for k in criteria}; report['legacy_exclusion_union']=int(criteria.any(axis=1).sum())
    clean=clean.loc[~criteria.any(axis=1)].copy(); report['after_legacy_exclusions']=len(clean)
    exists=[]
    for gen,group in clean.groupby('generator'):
        with os.scandir(root/cfg[gen]['pool']/'train'/'nature') as directory: filenames={x.name for x in directory if x.is_file()}
        exists.append(group[group.file.isin(filenames)])
    clean=pd.concat(exists,ignore_index=True); report['physically_present']=len(clean)
    parts=[]; protected=[]
    for fp in sorted(fpdir.glob('*.csv')):
        t=pd.read_csv(fp,usecols=FP,dtype={'md5':str,'phash':str})
        t['stem']=t.file.map(lambda s:Path(s).stem)
        t['path']=t.generator.map(lambda s:cfg[s]['pool'])+'/'+t.split+'/'+t.cls+'/'+t.file
        keep=t.md5.isin(used)|t.stem.isin(stems)|t.path.isin(paths)|t.split.eq('val')
        protected.append(t.loc[keep,['path','md5','phash','split','cls']])
        if fp.name.endswith('_train_nature.csv'):
            parts.append(t[t.md5.isin(set(clean.md5))])
    fingerprints=pd.concat(parts,ignore_index=True).drop_duplicates(['generator','file','md5'])
    data=clean[['generator','file','md5','path','stem']].merge(fingerprints.drop(columns=['path','stem','split','cls']),on=['generator','file','md5'],validate='one_to_one')
    report['fingerprints_joined']=len(data); report['missing_fingerprints']=len(clean)-len(data)
    data['wnid']=data.stem.str.split('_').str[0]; data['short_side']=data[['width','height']].min(axis=1)
    counts=[]
    for side in (0,256,384,480,512,768,1024):
        subset=data[data.short_side>=side]; per_class=subset.groupby('wnid').size()
        counts.append(dict(min_short_side=side,candidates=len(subset),classes=len(per_class),min_per_class=int(per_class.min()),median_per_class=float(per_class.median()),max_per_class=int(per_class.max()),classes_at_least_18=int((per_class>=18).sum())))
    pd.DataFrame(counts).to_csv(out/'size_thresholds.csv',index=False)
    pool=data[(data.short_side>=384)&data.phash.str.fullmatch('[0-9a-f]{16}',na=False)&data.wnid.str.fullmatch('n[0-9]{8}',na=False)&data.format.eq('JPEG')].copy()
    # One image identity across different GenImage generators; prefer larger original.
    pool['area']=pool.width*pool.height
    pool=pool.sort_values(['stem','area','path'],ascending=[True,False,True]); duplicate=pool.stem.duplicated()
    pool.loc[duplicate,['path','md5','stem','wnid']].to_csv(out/'same_stem_reserve.csv',index=False)
    report['eligible_384_before_stem_dedup']=len(pool); report['same_stem_reserve']=int(duplicate.sum())
    pool=pool.loc[~duplicate].drop(columns=['area']).sort_values('path').reset_index(drop=True)
    report['candidate_pool']=len(pool); report['candidate_classes']=pool.wnid.nunique()
    pool.to_csv(out/'candidate_pool.csv',index=False)
    refs=pd.concat(protected,ignore_index=True).drop_duplicates('md5').dropna(subset=['phash'])
    refs=refs[refs.phash.str.fullmatch('[0-9a-f]{16}',na=False)].sort_values('path')
    # Large reference manifest stays reproducible from historical raw fingerprint files; record counts only.
    refs.to_csv(refdir/'protected_reference.local.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    report['protected_reference_unique_md5']=len(refs)
    report['candidate_md5_overlap']=int(pool.md5.isin(refs.md5).sum())
    report['candidate_stem_overlap']=int(pool.stem.isin(stems).sum())
    report['candidate_pool_sha256']=hashlib.sha256((out/'candidate_pool.csv').read_bytes()).hexdigest()
    (out/'pool_summary.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8'); print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__': main()
