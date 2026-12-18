"""Read-only W3-A audit of the pinned Qwen-Image-Bench snapshot.

Run from any directory: python inventory.py --root DATA --out RESULTS
No images are changed, copied, assigned a split, or discarded.
"""
import argparse
import hashlib
import io
import json
import re
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, JpegImagePlugin
from scipy.fft import dctn
from sklearn.feature_extraction.text import TfidfVectorizer


REVISION = 'd2493deb153b020cf169c7e3f57d15e4dd697038'
RESAMPLE = Image.Resampling.LANCZOS


def bits(values):
    return int.from_bytes(np.packbits(np.asarray(values).ravel()).tobytes(), 'big')


def fingerprints(gray):
    small = np.asarray(gray.resize((32, 32), RESAMPLE), dtype=np.float32)
    low = dctn(small, norm='ortho')[:8, :8].ravel()
    phash = bits(low > np.median(low[1:]))
    dhash = np.asarray(gray.resize((9, 8), RESAMPLE))
    return f'{phash:016x}', f'{bits(dhash[:, 1:] > dhash[:, :-1]):016x}'


def scan(root, record):
    path, expected_size, expected_hash = record
    model = Path(path).parent.name
    row = dict(path=path, model=model, prompt_id=int(Path(path).stem.split('_')[0]),
               expected_bytes=expected_size, expected_sha256=expected_hash)
    try:
        raw = (root / path).read_bytes()
        row.update(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        row['integrity_ok'] = len(raw) == expected_size and row['sha256'] == expected_hash
        with Image.open(io.BytesIO(raw)) as im:
            im.load()
            row.update(format=im.format, mode=im.mode, width=im.width, height=im.height,
                       exif=bool(im.getexif()), icc=bool(im.info.get('icc_profile')),
                       xmp=bool(im.info.get('xmp') or im.info.get('XML:com.adobe.xmp')),
                       c2pa_marker=b'c2pa' in raw[:1048576].lower(),
                       alpha='A' in im.getbands() or 'transparency' in im.info,
                       jpeg_subsampling=JpegImagePlugin.get_sampling(im) if im.format == 'JPEG' else None,
                       jpeg_qtables=json.dumps(getattr(im, 'quantization', {}), separators=(',', ':')))
            rgb = im.convert('RGB')
            # Exact decoded RGB identity, including dimensions. Metadata excluded.
            row['pixel_sha256'] = hashlib.sha256(f'{rgb.width}x{rgb.height}:'.encode() + rgb.tobytes()).hexdigest()
            gray = rgb.convert('L')
            histogram = np.asarray(gray.histogram(), dtype=np.int64)
            p = histogram / histogram.sum()
            v = np.arange(256)
            mean = np.dot(p, v)
            phash, dhash = fingerprints(gray)
            row.update(gray_mean=round(float(mean), 5), gray_std=round(float(np.sqrt(np.dot(p, (v-mean)**2))), 5),
                       dominant_fraction=round(float(p.max()), 8), black_fraction=round(float(p[:6].sum()), 8),
                       white_fraction=round(float(p[250:].sum()), 8), gray_range=int(np.flatnonzero(histogram)[-1]-np.flatnonzero(histogram)[0]),
                       phash=phash, dhash=dhash)
            row['extension_ok'] = Path(path).suffix.lower() in ({'.jpg', '.jpeg'} if im.format == 'JPEG' else {'.png'} if im.format == 'PNG' else set())
        row['decode_ok'] = True
    except (OSError, ValueError, SyntaxError) as error:
        row.update(decode_ok=False, error=f'{type(error).__name__}: {error}')
    return row


def candidate_pairs(rows, threshold=6):
    """Seven disjoint bit bands ensure completeness for pHash distance <= 6."""
    hashes = [int(h, 16) for h in rows.phash]
    dhashes = [int(h, 16) for h in rows.dhash]
    groups = defaultdict(list)
    for i, h in enumerate(hashes):
        for band in range(threshold + 1):
            start, end = 64 * band // (threshold + 1), 64 * (band + 1) // (threshold + 1)
            groups[(band, (h >> start) & ((1 << (end-start))-1))].append(i)
    hits = set()
    for group in groups.values():
        for i, j in combinations(group, 2):
            distance = (hashes[i] ^ hashes[j]).bit_count()
            if distance <= threshold:
                hits.add((i, j, distance, (dhashes[i] ^ dhashes[j]).bit_count()))
    for i, j, pdist, ddist in sorted(hits):
        a, b = rows.iloc[i], rows.iloc[j]
        yield dict(path_a=a.path, path_b=b.path, prompt_a=a.prompt_id, prompt_b=b.prompt_id,
                   phash_distance=pdist, dhash_distance=ddist, same_prompt=a.prompt_id==b.prompt_id,
                   exact_pixels=a.pixel_sha256==b.pixel_sha256)


def normalize(text):
    return ' '.join(re.findall(r'\w+', unicodedata.normalize('NFKC', text).casefold()))


def read_prompts(root, records):
    metadata = json.loads((root/'metadata/bench_metadata.json').read_text(encoding='utf8'))
    dimensions = {r['ID']: r['dims_en'] for r in metadata}
    expected = {r[0] for r in records}
    models = sorted({Path(p).parent.name for p in expected})
    rows, assigned = [], []
    with (root/'qwen_image_bench_hf_v0518.jsonl').open(encoding='utf8') as file:
        for line in file:
            r = json.loads(line)
            identifier = r['ID']
            assert dimensions[identifier] == r['dims_en'], f'metadata mismatch {identifier}'
            for model in models:
                path = r[model]
                assert Path(path).parent.name == model and int(Path(path).stem.split('_')[0]) == identifier
                assigned.append(path)
            dims = sorted(set(x.strip() for x in r['dims_en'].split(';')))
            rows.append(dict(prompt_id=identifier, prompt_en=r['prompt_en'], prompt_cn=r['prompt_cn'],
                             dimensions='; '.join(dims), real_world_scene='Alignment / Scene / Real-world Scene' in dims,
                             virtual_scene='Alignment / Scene / Virtual Scene' in dims,
                             creative=any(d.startswith('Creative Generation /') for d in dims),
                             fidelity=any(d.startswith('Real-world Fidelity /') for d in dims),
                             text_rendering=any(d.startswith('Creative Generation / Text Rendering /') for d in dims)))
    assert len(rows)==len(dimensions)==1000 and len({r['prompt_id'] for r in rows})==1000
    assert len(assigned)==len(set(assigned))==len(records)==18000 and set(assigned)==expected
    return pd.DataFrame(rows).sort_values('prompt_id').reset_index(drop=True)


def prompt_candidates(prompts):
    columns = ['prompt_en', 'prompt_cn']
    scores = []
    normalized = []
    for col in columns:
        text = prompts[col].map(normalize).tolist()
        normalized.append(text)
        features = TfidfVectorizer(analyzer='char', ngram_range=(2, 4), sublinear_tf=True).fit_transform(text)
        scores.append((features @ features.T).toarray())
    for i, j in zip(*np.where(np.triu(np.maximum(*scores)>=.70, 1))):
        yield dict(prompt_a=int(prompts.prompt_id.iloc[i]), prompt_b=int(prompts.prompt_id.iloc[j]),
                   en_cosine=round(float(scores[0][i,j]), 6), cn_cosine=round(float(scores[1][i,j]), 6),
                   exact_en=normalized[0][i]==normalized[0][j], exact_cn=normalized[1][i]==normalized[1][j])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    root, out = args.root, args.out
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((root/f'manifest-{REVISION}.json').read_text(encoding='utf8'))
    records = [r for r in manifest if r[0].startswith('images/')]
    expected_paths = {r[0] for r in records}
    actual_paths = {p.relative_to(root).as_posix() for p in (root/'images').rglob('*') if p.is_file()}
    prompts = read_prompts(root, records)
    prompts.to_csv(out/'prompts.csv', index=False)
    pcols = ['prompt_a','prompt_b','en_cosine','cn_cosine','exact_en','exact_cn']
    pp = pd.DataFrame(prompt_candidates(prompts), columns=pcols)
    pp.to_csv(out/'prompt_candidates.csv', index=False)
    taxonomy = Counter(d for value in prompts.dimensions for d in value.split('; '))
    pd.DataFrame(sorted(taxonomy.items()), columns=['dimension','prompt_count']).to_csv(out/'taxonomy.csv',index=False)
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, row in enumerate(pool.map(lambda rec: scan(root, rec), records), 1):
            rows.append(row)
            if i%1000 == 0: print(f'{i}/{len(records)} decoded', flush=True)
    data = pd.DataFrame(rows)
    data.to_csv(out/'inventory.csv', index=False)
    good = data[data.decode_ok].copy().reset_index(drop=True)
    flags = good[(good.gray_std<5)|(good.dominant_fraction>=.90)|(good.gray_range<=20)].copy()
    flags.to_csv(out/'low_information_candidates.csv', index=False)
    for col in ('sha256','pixel_sha256'):
        good[good[col].duplicated(keep=False)].sort_values(col).to_csv(out/f'duplicate_{col}.csv',index=False)
    paircols=['path_a','path_b','prompt_a','prompt_b','phash_distance','dhash_distance','same_prompt','exact_pixels']
    pairs = pd.DataFrame(candidate_pairs(good),columns=paircols)
    pairs.to_csv(out/'image_candidates.csv', index=False)
    model_stats = good.groupby('model').agg(count=('path','size'),png=('format',lambda x:(x=='PNG').sum()),
        jpeg=('format',lambda x:(x=='JPEG').sum()),median_bytes=('bytes','median'),exif=('exif','sum'),icc=('icc','sum'),
        xmp=('xmp','sum'),c2pa_marker=('c2pa_marker','sum'),alpha=('alpha','sum'),median_gray_std=('gray_std','median'))
    model_stats.to_csv(out/'model_stats.csv')
    good[good.format=='JPEG'].groupby(['model','jpeg_subsampling','jpeg_qtables'],dropna=False).size().rename('count').reset_index().to_csv(out/'jpeg_profiles.csv',index=False)
    # Non-image manifest entries may be Git blob SHA-1 (40 hex) or LFS SHA-256.
    supporting=[]
    for name,size,expected in manifest:
        if name.startswith('images/'): continue
        raw=(root/name).read_bytes()
        actual=hashlib.sha256(raw).hexdigest() if len(expected)==64 else hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()
        supporting.append(dict(path=name,bytes=len(raw),expected_bytes=size,hash=actual,expected_hash=expected,ok=len(raw)==size and actual==expected))
    summary=dict(revision=REVISION,manifest_images=len(records),actual_images=len(actual_paths),missing=sorted(expected_paths-actual_paths),
        unexpected=sorted(actual_paths-expected_paths),supporting_files=supporting,decoded=int(data.decode_ok.sum()),
        integrity_failures=int((data.integrity_ok!=True).sum()),decode_failures=int((~data.decode_ok).sum()),
        extension_mismatch=int((~good.extension_ok).sum()),format_counts=good.format.value_counts().to_dict(),
        size_counts={f'{w}x{h}':int(n) for (w,h),n in good.groupby(['width','height']).size().items()},
        mode_counts=good['mode'].value_counts().to_dict(),duplicate_file_rows=int(good.sha256.duplicated(keep=False).sum()),
        duplicate_pixel_rows=int(good.pixel_sha256.duplicated(keep=False).sum()), low_information_candidates=len(flags),
        phash_pairs=len(pairs),cross_prompt_phash_pairs=int((~pairs.same_prompt.astype(bool)).sum()),
        prompt_lexical_pairs=len(pp),prompt_exact_en_pairs=int(pp.exact_en.sum()),prompt_exact_cn_pairs=int(pp.exact_cn.sum()),
        taxonomy_flags={c:int(prompts[c].sum()) for c in ['real_world_scene','virtual_scene','creative','fidelity','text_rendering']})
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == '__main__':
    main()
