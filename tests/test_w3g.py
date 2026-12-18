from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]


def test_w3g_feature_reuse_and_rosters():
    out=ROOT/'results/g3w3/w3g';p=json.loads((out/'w3g_train_feature_protocol.json').read_text());assert p['rows']==7200 and p['requested_views']==43200 and p['new_views']+p['A0_reused_views']+p['shared_new_views']==43200
    stress=pd.read_csv(out/'w3g_stress_val_rows.csv');assert stress.groupby('split').size().to_dict()=={'calibration':1800,'select':1800};assert stress.groupby('split').prompt_id.nunique().eq(50).all()
    original=pd.read_csv(ROOT/'results/g3w3/w3f/w3f_train_M2.csv');assert set(original.prompt_id).isdisjoint(stress.prompt_id)


def test_w3g_a0_parity_and_winner():
    out=ROOT/'results/g3w3/w3g';f=ROOT/'results/g3w3/w3f';keys=['macro_ai_recall','select_fpr','auc','old_M','old_genimage_auc']
    for seed in [0,1,2]:
        prior=pd.read_csv(f/f'metrics_M2_D1_seed{seed}.csv').query("condition=='D1'").iloc[0];new=pd.read_csv(out/f'metrics_A0_seed{seed}.csv').query("condition=='D1'").iloc[0];assert np.allclose(prior[keys].astype(float),new[keys].astype(float),rtol=0,atol=1e-6)
    decision=json.loads((out/'w3g_winner.json').read_text());assert decision['winner'] in ['A0','A1','A2','A1R'] and not decision['production_changed']


def test_w3g_sparse_stress_bootstrap(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'experiments/g3w3'));from w3g_select import robust_bootstrap
    rows=[]
    for arm in ('A0','A1'):
        for seed in (0,1,2):
            for cond in ('D1','D2','jpeg50','scale384'):
                for split,prompts in [('calibration',[0,1]),('select',[2,3,4,5])]:
                    if cond in ('jpeg50','scale384') and split=='select':prompts=[2]
                    for prompt in prompts:
                        for y in (0,1):rows.append(dict(arm=arm,seed=seed,condition=cond,split=split,prompt_id=prompt,pair_id=str(prompt),y=y,score=.8 if y else .2))
    p=pd.DataFrame(rows);result=robust_bootstrap(p,['A0','A1'],lambda x,y:float(np.quantile(x[y==0],.95)),nboot=10);assert len(result)==1 and np.isfinite(result[['delta','ci_low','ci_high']]).all().all()
