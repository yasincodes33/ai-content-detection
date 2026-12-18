from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import pandas as pd
from PIL import Image, JpegImagePlugin

ROOT=Path(__file__).resolve().parents[1]


def prepare(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'experiments/g3w3'))
    import prepare_d1
    return prepare_d1


def test_d1_conversion_is_deterministic_and_preserves_source(tmp_path,monkeypatch):
    m=prepare(monkeypatch);relative='Qwen-Image-Bench/images/example/a.png';source=tmp_path/relative;source.parent.mkdir(parents=True)
    im=Image.new('RGB',(33,29),(20,50,80));im.save(source);raw=source.read_bytes();row=SimpleNamespace(path=relative,sha256=m.digest(raw),pixel_sha256=m.pixel_digest(im),width=33,height=29,target_quality=82,target_subsampling='4:4:4',split='train',model='example',prompt_id=1)
    first=m.convert_one(tmp_path,tmp_path/'derived',row);second=m.convert_one(tmp_path,tmp_path/'derived',row)
    assert first==second and source.read_bytes()==raw
    with Image.open(tmp_path/'derived/example/a.jpg') as jpg:
        assert jpg.size==(33,29) and jpg.format=='JPEG' and JpegImagePlugin.get_sampling(jpg)==0


def test_d1_manifest_preserves_test_and_cross_method_ai():
    repo=ROOT;out=repo/'results/g3w3/w3d';summary=json.loads((out/'d1_summary.json').read_text());reference=None
    for method in ('M0','M1','M2','M3'):
        previous=repo/'results/g3w3'/('w3c_m3' if method=='M3' else 'w3c')/f'dataset_{method}.csv';current=out/f'dataset_{method}_D1.csv'
        assert hashlib.sha256(previous.read_bytes()).hexdigest()==summary['manifests'][method]['input_sha256']
        assert hashlib.sha256(current.read_bytes()).hexdigest()==summary['manifests'][method]['manifest_sha256']
        old=pd.read_csv(previous);new=pd.read_csv(current);assert len(new)==36000 and new.path.is_unique and new.sha256.is_unique and new.pixel_sha256.is_unique
        pd.testing.assert_frame_equal(old[old.split.eq('test')].reset_index(drop=True),new[new.split.eq('test')][old.columns].reset_index(drop=True))
        assert new[new.split.ne('test')].format.eq('JPEG').all()
        ai=new[new.y.eq(1)][['source_path','path','split','sha256']].sort_values('source_path').reset_index(drop=True)
        if reference is None: reference=ai
        else: pd.testing.assert_frame_equal(reference,ai)
