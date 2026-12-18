"""Run W3-C match/audit iterations after both resumable feature jobs finish."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--repo',type=Path,required=True); p.add_argument('--project',type=Path,required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--features',type=Path,required=True); p.add_argument('--sheets',type=Path,required=True); p.add_argument('--max-rounds',type=int,default=8); a=p.parse_args()
    scripts=Path(__file__).resolve().parent
    def run(script,*args): subprocess.run([sys.executable,'-u',str(scripts/script),*map(str,args)],check=True)
    run('verify_feature_store.py','--features',a.features,'--out',a.out)
    history_path=a.out/'matching_audit_rounds.json'; history=json.loads(history_path.read_text()) if history_path.exists() else []
    initial_round=len(history); reserve=a.out/'semantic_real_reserve.csv'
    def excluded(): return len(pd.read_csv(reserve)) if reserve.is_file() else 0
    for round_id in range(initial_round+1,initial_round+a.max_rounds+1):
        before=excluded(); print(f'Matching audit round {round_id}, prior reserve {before}',flush=True)
        extra=['--exclude-real',reserve] if reserve.is_file() else []
        run('match_candidates.py','--out',a.out,'--features',a.features,*extra)
        run('semantic_leakage.py','--repo',a.repo,'--out',a.out,'--features',a.features)
        run('verify_selected.py','--repo',a.repo,'--project',a.project,'--out',a.out)
        after=excluded()
        summary=dict(round=round_id,prior_reserve=before,after_reserve=after,new_reserve=after-before)
        history.append(summary); history_path.write_text(json.dumps(history,indent=2)+'\n')
        if after==before: break
    else: raise RuntimeError('Additional real candidate screening still required after max rounds')
    run('evaluate_matching.py','--repo',a.repo,'--project',a.project,'--out',a.out,'--sheets',a.sheets)


if __name__=='__main__': main()
