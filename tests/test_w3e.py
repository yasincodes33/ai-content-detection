from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]


def module(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'experiments/g3w3'))
    import w3e_augmentation
    return w3e_augmentation


def row(pair='007/example',path='example.jpg',width=1024,height=1024,split='train'):
    return SimpleNamespace(pair_id=pair,source_path=path,width=width,height=height,split=split)


def test_augmentation_a0_preserves_legacy_operations(monkeypatch):
    from src.features import transforms as t
    aug=module(monkeypatch);im=Image.fromarray(np.random.default_rng(2).integers(0,256,(450,640,3),dtype=np.uint8));r=row(width=640,height=450)
    plan=aug.plan_for(r,'A0',450);first,second=aug.render_views(im,plan)
    legacy_first=t.rc256(t.aug_jpeg_only(im,t.rng_for('g3w_jpeg',r.source_path)))
    legacy_second=t.rc256(t.crop_same_scale(im,t.rng_for('g3w_kirpB',r.source_path))) if plan['branch']=='crop' else t.rc256(t.aug_rot90(im,t.rng_for('g3w_don',r.source_path)))
    assert np.array_equal(first,legacy_first) and np.array_equal(second,legacy_second)


def test_w3e_pair_sync_and_geometry(monkeypatch):
    aug=module(monkeypatch)
    for arm in ['A1','A2','A1R']:
        for i in range(20):
            ai=row(pair=f'{i}/example');real=row(pair=f'{i}/example',path='real.jpg',width=640,height=384)
            x=aug.plan_for(ai,arm,384);y=aug.plan_for(real,arm,384)
            for key in ['jpeg_applied','jpeg_quality','branch','crop_applied','rotation','scale_target']:assert x[key]==y[key]
            if arm!='A2':assert x['crop_side']==y['crop_side']
            assert x['output_short']>=256 and y['output_short']>=256
    with pytest.raises(ValueError,match='train'):aug.plan_for(row(split='select'),'A1',384)


def test_w3e_common_bound_all_four_methods(monkeypatch):
    aug=module(monkeypatch);manifests={}
    for i,m in enumerate(['M0','M1','M2','M3']):
        manifests[m]=pd.DataFrame([dict(pair_id='a',split='train',source_path='ai',width=1024,height=1024,y=1),dict(pair_id='a',split='train',source_path=m,width=640,height=500-i*30,y=0)])
    assert aug.shared_bounds(manifests)=={'a':410}


def test_w3e_recorded_pilot_and_d2_metrics():
    import json
    out=ROOT/'results/g3w3/w3e';summary=json.loads((out/'w3e_summary.json').read_text());assert summary['paired_sync'] and summary['common_ai_hashes'] and summary['features_shape'][1]==3072 and not summary['calibration_test_opened']
    pilot=pd.read_csv(ROOT/'results/g3w3/w3d2/d2_metrics.csv');assert pilot.query("stage=='D2' and probe=='codec_only'").auc.eq(.5).all()
