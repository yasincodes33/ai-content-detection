"""Re-read a seeded per-generator sample to validate historical candidate fingerprints."""
import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,required=True); p.add_argument('--root',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--per-generator',type=int,default=48); a=p.parse_args()
    sys.path.insert(0,str(a.repo)); from src.data.fingerprint import phash
    from reference_hashes import hash_bytes
    pool=pd.read_csv(a.out/'candidate_pool.csv',dtype={'phash':str,'md5':str})
    subset=pool.groupby('generator',group_keys=False).sample(a.per_generator,random_state=42).sort_values('path')
    def work(row):
        raw=(a.root/row.path).read_bytes(); md5,p_hash=hash_bytes(raw,phash)
        return dict(path=row.path,generator=row.generator,md5_matches=md5==row.md5,phash_matches=p_hash==row.phash,bytes_matches=len(raw)==row.bytes)
    with ThreadPoolExecutor(max_workers=6) as executor: results=pd.DataFrame(executor.map(work,subset.itertuples(index=False)))
    results.to_csv(a.out/'candidate_sample_verification.csv',index=False)
    summary={'sample_size':len(results),'seed':42,'per_generator':a.per_generator,'md5_mismatches':int((~results.md5_matches).sum()),'phash_mismatches':int((~results.phash_matches).sum()),'bytes_mismatches':int((~results.bytes_matches).sum())}
    (a.out/'candidate_sample_summary.json').write_text(json.dumps(summary,indent=2)+'\n'); print(summary)
    if any(summary[k] for k in ('md5_mismatches','phash_mismatches','bytes_mismatches')): raise SystemExit('Historical candidate sample mismatch')


if __name__=='__main__': main()
