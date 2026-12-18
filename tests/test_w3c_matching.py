"""W3-C grouped split, capacity-one matching and recorded manifest integrity."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


ROOT=Path(__file__).resolve().parents[1]


def script(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/'experiments/g3w3'/f'{name}.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def test_sparse_matching_avoids_greedy_starvation():
    pytest.importorskip('torch')
    m=script('match_candidates')
    indices=np.array([[0,1],[0,1]]); scores=np.array([[.90,.89],[.88,.20]])
    assigned,values,ranks=m.optimal_assignment(indices,scores,2)
    assert assigned.tolist()==[1,0] and len(set(assigned))==2
    assert values.sum()==pytest.approx(1.77)


def test_sparse_matching_rejects_insufficient_real_capacity():
    pytest.importorskip('torch')
    m=script('match_candidates')
    with pytest.raises(ValueError,match='Insufficient'):
        m.optimal_assignment(np.array([[0],[0]]),np.array([[.9],[.8]]),1)


def test_frozen_prompt_and_candidate_assignments():
    root=ROOT/'results/g3w3/w3c'; ai=pd.read_csv(root/'ai_split.csv'); real=pd.read_csv(root/'real_candidate_assignment.csv',usecols=['path','md5','stem','component','split'])
    assert ai.path.is_unique and len(ai)==18000 and ai.prompt_id.nunique()==1000
    assert ai.groupby('proposed_group_id').split.nunique().eq(1).all()
    assert ai.groupby('prompt_id').model.nunique().eq(18).all()
    assert ai.split.value_counts().to_dict()=={'train':10800,'test':3600,'select':1800,'calibration':1800}
    assert real.path.is_unique and real.md5.is_unique and real.stem.is_unique and real.component.is_unique
    assert len(real)==172501


def test_final_pair_capacity_when_present():
    root=ROOT/'results/g3w3/w3c'; path=root/'matching_variants.csv'
    if not path.is_file(): pytest.skip('Matching extraction not complete')
    pairs=pd.read_csv(path); ai=pd.read_csv(root/'ai_split.csv',usecols=['path','split']); real=pd.read_csv(root/'real_candidate_assignment.csv',usecols=['path','split'])
    assert pairs.groupby(['split','method']).ai_path.nunique().eq(pairs.groupby(['split','method']).size()).all()
    assert pairs.groupby(['split','method']).real_path.nunique().eq(pairs.groupby(['split','method']).size()).all()
    assert pairs.merge(ai,left_on='ai_path',right_on='path').eval('split_x == split_y').all()
    assert pairs.merge(real,left_on='real_path',right_on='path').eval('split_x == split_y').all()


def test_final_manifests_share_development_and_test_and_no_duplicate_hashes():
    root=ROOT/'results/g3w3/w3c'; manifests=[]
    for method in ('M0','M1','M2'):
        path=root/f'dataset_{method}.csv'
        if not path.is_file(): pytest.skip('Final manifests not complete')
        data=pd.read_csv(path,usecols=['pair_id','split','prompt_id','model','method','path','y','sha256','pixel_sha256'])
        assert len(data)==36000 and data.path.is_unique and data.sha256.is_unique and data.pixel_sha256.is_unique
        assert data.groupby(['split','y']).size().to_dict()=={('train',0):10800,('train',1):10800,('select',0):1800,('select',1):1800,('calibration',0):1800,('calibration',1):1800,('test',0):3600,('test',1):3600}
        assert data.groupby('pair_id').y.nunique().eq(2).all()
        assert data[data.y.eq(1)].groupby(['split','model']).size().groupby(level=0).nunique().eq(1).all()
        manifests.append(data)
    for other in manifests[1:]:
        pd.testing.assert_frame_equal(manifests[0].query("split != 'train'").reset_index(drop=True),other.query("split != 'train'").reset_index(drop=True))
        assert set(manifests[0].query('y == 1').path)==set(other.query('y == 1').path)
    reserved=set(pd.read_csv(root/'semantic_real_reserve.csv').path)
    exact=set(pd.read_csv(ROOT/'results/g3w3/w3b/openfake_exact_overlap.csv').path)
    for frame in manifests:
        real=set(frame[frame.y.eq(0)].path.str.removeprefix('GenImage/'))
        assert real.isdisjoint(reserved|exact)
    assert pd.read_csv(root/'canonical_cross_split_candidates.csv').empty
    assert pd.read_csv(root/'canonical_cross_split_exact.csv').empty
    assert pd.read_csv(root/'semantic_cross_split_candidates.csv').empty
