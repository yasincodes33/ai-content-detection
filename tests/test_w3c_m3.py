from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import pytest

ROOT=Path(__file__).resolve().parents[1]


def matching(monkeypatch):
    pytest.importorskip('torch')
    monkeypatch.syspath_prepend(str(ROOT/'experiments/g3w3'))
    import m3_matching
    return m3_matching


def test_m3_global_capacity(monkeypatch):
    indices=np.array([[0,1],[0,1]])
    objective=np.array([[.9,.8],[.95,.1]])
    assert matching(monkeypatch).assign(indices,objective,np.array([1,0]),np.array([.8,.95]),2).tolist()==[1,0]


def test_m3_strict_fallback_legal_edge(monkeypatch):
    indices=np.array([[0,1],[0,1]])
    objective=np.array([[.9,-np.inf],[.95,-np.inf]])
    assert matching(monkeypatch).assign(indices,objective,np.array([1,0]),np.array([.3,.95]),2).tolist()==[1,0]


def test_m3_manifest_keeps_common_holdouts_and_original_hashes():
    source=ROOT/'results/g3w3/w3c'; m3=ROOT/'results/g3w3/w3c_m3'
    audit=json.loads((m3/'m3_audit_summary.json').read_text())
    for name,digest in audit['original_input_hashes'].items():
        assert hashlib.sha256((source/name).read_bytes()).hexdigest()==digest
    assert hashlib.sha256((m3/'dataset_M3.csv').read_bytes()).hexdigest()==audit['sha256']
    old=pd.read_csv(source/'dataset_M2.csv'); new=pd.read_csv(m3/'dataset_M3.csv')
    assert len(new)==36000 and new.path.is_unique and new.sha256.is_unique and new.pixel_sha256.is_unique
    pd.testing.assert_frame_equal(old[old.split.ne('train')].reset_index(drop=True),new[new.split.ne('train')].reset_index(drop=True))
    assert set(old[old.y.eq(1)].path)==set(new[new.y.eq(1)].path)
    assert new.groupby(['split','y']).size().to_dict()==old.groupby(['split','y']).size().to_dict()
