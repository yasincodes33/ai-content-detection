"""W3-B hash index completeness and recorded pool invariants."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


ROOT=Path(__file__).resolve().parents[1]


def module():
    spec=importlib.util.spec_from_file_location('leakage_screen',ROOT/'experiments/g3w3/leakage_screen.py')
    obj=importlib.util.module_from_spec(spec); spec.loader.exec_module(obj); return obj


def test_indexed_join_equals_brute_force_for_random_and_near_bits():
    pytest.importorskip('numba')  # Research-only acceleration; artifact invariants also run in lightweight CI.
    screen=module(); rng=np.random.default_rng(42)
    a=[int(x) for x in rng.integers(0,np.iinfo(np.uint64).max,size=40,dtype=np.uint64)]
    b=[value^sum(1<<int(bit) for bit in rng.choice(64,size=i%9,replace=False)) for i,value in enumerate(a)]
    def frame(x): return pd.DataFrame({'phash':[f'{v:016x}' for v in x]})
    actual={(i,j,d) for i,j,d in screen.joins(frame(a),frame(b))}
    expected={(i,j,(x^y).bit_count()) for i,x in enumerate(a) for j,y in enumerate(b) if (x^y).bit_count()<=6}
    assert actual==expected


def test_recorded_candidate_pool_identity_and_disjoint_assignment():
    out=ROOT/'results/g3w3/w3b'
    initial=pd.read_csv(out/'candidate_pool.csv',usecols=['path','md5','stem','wnid','short_side'])
    final=pd.read_csv(out/'disjoint_real_pools.csv',usecols=['path','md5','stem','wnid','short_side','pool','component'])
    summary=json.loads((out/'leakage_summary.json').read_text())
    assert len(initial)==summary['initial_candidates'] and initial.short_side.min()>=384
    assert initial.path.is_unique and initial.md5.is_unique and initial.stem.is_unique
    assert set(final.path)<=set(initial.path)
    assert final.path.is_unique and final.md5.is_unique and final.stem.is_unique and final.component.is_unique
    assert final.pool.value_counts().to_dict()==summary['pool_counts']
    assert final.pool.value_counts()['train']>=10800 and final.pool.value_counts()['validation']>=3600 and final.pool.value_counts()['test']>=3600
    excluded=pd.read_csv(out/'cross_reference_reserve.csv',usecols=['path'])
    assert set(final.path).isdisjoint(excluded.path)
    internal=pd.read_csv(out/'internal_component_reserve.csv',usecols=['path'])
    assert set(final.path).isdisjoint(internal.path)
