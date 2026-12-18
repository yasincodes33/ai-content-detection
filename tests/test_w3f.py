from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest

ROOT=Path(__file__).resolve().parents[1]


def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'experiments/g3w3'))
    import w3f_extract,w3f_train
    return w3f_extract,w3f_train


def test_w3f_threshold_and_shared_source_weights(monkeypatch):
    _,train=modules(monkeypatch);scores=np.arange(20,dtype=float);labels=np.zeros(20,dtype=int);t=train.threshold(scores,labels,.05);assert int((scores>=t).sum())==1
    y=np.array([0,0,1,1]);weights=train.group_weights(y,np.array(['fodb','real','ai','ai']),.5);assert weights[y==0].sum()==pytest.approx(.25) and weights[y==1].sum()==pytest.approx(.25) and weights[0]==pytest.approx(2*weights[1])


def test_w3f_stratified_sample_is_deterministic(monkeypatch):
    extract,_=modules(monkeypatch);df=pd.DataFrame([(i,'photo' if i<5 else 'design','train',1) for i in range(10)],columns=['prompt_id','content_domain','split','y']);a=extract.choose_prompts(df,4);assert a==extract.choose_prompts(df,4) and len(a)==4 and len([i for i in a if i<5])==2


def test_w3f_recorded_rows_and_final_metrics():
    out=ROOT/'results/g3w3/w3f';sample=pd.read_csv(out/'w3f_train_prompt_sample.csv');assert len(sample)==200 and sample.prompt_id.is_unique
    ai=None
    for method in ['M0','M1','M2','M3']:
        data=pd.read_csv(out/f'w3f_train_{method}.csv');assert len(data)==7200 and set(data.split)=={'train'} and set(data.prompt_id)==set(sample.prompt_id)
        rows=data[data.y.eq(1)].sort_values('path').reset_index(drop=True);assert rows.groupby('model').size().eq(200).all()
        if ai is None:ai=rows[['path','sha256']]
        else:pd.testing.assert_frame_equal(ai,rows[['path','sha256']])
    for condition in ['D1','original']:
        dev=pd.read_csv(out/f'w3f_dev_{condition}.csv');assert dev.groupby('split').size().to_dict()=={'calibration':3600,'select':3600} and set(dev.prompt_id).isdisjoint(sample.prompt_id)
    winner=json.loads((out/'w3f_winner.json').read_text())['winner'];assert winner in ['M0','M1','M2','M3'];assert json.loads((out/'w3f_d2_decision.json').read_text())['winner']==winner
