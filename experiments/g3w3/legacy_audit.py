"""Summarize existing G3-W2 manifests and cross-check comparable Qwen SHA-256 IDs."""
import argparse
import itertools
import json
from pathlib import Path

import pandas as pd


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); legacy=a.repo/'results/g3w'; out=a.out
    names=['openfake_train','openfake_dev','openfake_test','reddit_train','reddit_dev','fodb_train','fodb_dev','fodb_test','modern_train','phone_train','frontier_test']
    rows=[]; sha_sets={}
    excluded=set(json.loads((legacy/'excluded_keys_g3w2.json').read_text(encoding='utf8')))
    qwen=pd.read_csv(out/'inventory.csv',usecols=['sha256']); hashes=set(qwen.sha256.dropna())
    for name in names:
        table=pd.read_csv(legacy/f'{name}.csv',dtype={'key':str,'image_sha256':str})
        key=table['image_sha256'] if 'image_sha256' in table else table.key
        comparable=key[key.str.fullmatch('[a-fA-F0-9]{64}',na=False)].str.lower()
        sha_sets[name]=set(comparable)
        rows.append(dict(set=name,count=len(table),real=int((table.y==0).sum()),ai=int((table.y==1).sum()),
                         unique_keys=table.key.nunique(),excluded_training=int(table.key.isin(excluded).sum()),
                         comparable_sha256=len(comparable),qwen_sha256_overlap=len(hashes&set(comparable))))
    pd.DataFrame(rows).to_csv(out/'legacy_inventory.csv',index=False)
    overlaps=[(x,y,len(sha_sets[x]&sha_sets[y])) for x,y in itertools.combinations(names,2) if sha_sets[x] and sha_sets[y]]
    pd.DataFrame(overlaps,columns=['set_a','set_b','sha256_overlap']).to_csv(out/'legacy_sha256_overlaps.csv',index=False)
    fodb=[pd.read_csv(legacy/f'fodb_{part}.csv',dtype={'scene':str}) for part in ('train','dev','test')]
    report=dict(excluded_keys=len(excluded),fodb_scene_overlaps=[len(set(x.scene)&set(y.scene)) for x,y in itertools.combinations(fodb,2)],
                fodb_test_phone_overlap=len((set(fodb[0].phone)|set(fodb[1].phone))&set(fodb[2].phone)),
                fodb_test_phones=fodb[2].phone.nunique(),limitations='Only stored comparable SHA-256 IDs, not raw pixel comparison; other ID types and semantic overlaps remain W3-B.')
    (out/'legacy_summary.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')


if __name__=='__main__': main()
