"""W3-A candidate-generation and output consistency regression checks."""
import importlib.util
import json
from pathlib import Path

import pandas as pd
from PIL import Image


ROOT=Path(__file__).resolve().parents[1]


def load_script(name):
    spec=importlib.util.spec_from_file_location(name, ROOT/'experiments/g3w3'/f'{name}.py')
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def test_phash_band_search_matches_brute_force():
    audit=load_script('inventory')
    hashes=[0, 1, 0b111111, 0b1111111, (1<<63)|1, (1<<64)-1]
    rows=pd.DataFrame([dict(path=str(i),prompt_id=i,phash=f'{h:016x}',dhash=f'{h:016x}',pixel_sha256=str(i)) for i,h in enumerate(hashes)])
    actual={(int(r['path_a']),int(r['path_b'])) for r in audit.candidate_pairs(rows)}
    expected={(i,j) for i,a in enumerate(hashes) for j,b in enumerate(hashes) if i<j and (a^b).bit_count()<=6}
    assert actual==expected


def test_png_chunk_scan_does_not_treat_random_text_as_provenance(tmp_path):
    summary=load_script('summarize_audit')
    from PIL.PngImagePlugin import PngInfo
    path=tmp_path/'image.png'; metadata=PngInfo(); metadata.add_text('Comment','c2pa text is not a manifest')
    Image.new('RGB',(8,8),'red').save(path,pnginfo=metadata)
    result=summary.marker_inventory(path)
    assert result['png_text'] and not result['png_cabx'] and not result['jpeg_jumbf']


def test_w3a_recorded_artifacts_are_consistent():
    out=ROOT/'results/g3w3/w3a'
    summary=json.loads((out/'summary.json').read_text(encoding='utf8'))
    images=pd.read_csv(out/'inventory.csv',usecols=['path','model','prompt_id','sha256','pixel_sha256','decode_ok','integrity_ok','format'])
    assert len(images)==summary['manifest_images']==18000
    assert images.path.is_unique and images.sha256.is_unique and images.pixel_sha256.is_unique
    assert images.decode_ok.all() and images.integrity_ok.all()
    assert images.groupby('prompt_id').model.nunique().eq(18).all()
    assert images.groupby('model').prompt_id.nunique().eq(1000).all()
    assert images.format.value_counts().to_dict()==summary['format_counts']
    groups=pd.read_csv(out/'prompt_group_proposal.csv').set_index('prompt_id').proposed_group_id
    edges=pd.read_csv(out/'prompt_group_candidates.csv')
    assert len(groups)==1000 and groups.index.is_unique
    assert all(groups.loc[r.prompt_a]==groups.loc[r.prompt_b] for r in edges.itertuples())
    pairs=pd.read_csv(out/'image_candidates.csv')
    assert len(pairs)==summary['phash_pairs'] and pairs.same_prompt.all()
