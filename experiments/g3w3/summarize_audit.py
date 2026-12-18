"""Aggregate W3-A measurements, inspect structured metadata and propose prompt groups."""
import argparse
import itertools
import json
import struct
import sys
from collections import Counter
from pathlib import Path

import pandas as pd


def marker_inventory(path):
    """Read actual PNG chunk/JPEG marker structure, skipping compressed image payloads."""
    chunks, app11, jumbf = [], 0, 0
    with path.open('rb') as file:
        signature=file.read(8)
        if signature==b'\x89PNG\r\n\x1a\n':
            while header:=file.read(8):
                if len(header)!=8: break
                length,kind=struct.unpack('>I4s',header)
                chunks.append(kind.decode('ascii',errors='replace'))
                file.seek(length+4,1)
                if kind==b'IEND': break
        elif signature[:2]==b'\xff\xd8':
            file.seek(2)
            while file.read(1)==b'\xff':
                marker=file.read(1)
                while marker==b'\xff': marker=file.read(1)
                if marker in (b'\xda',b'\xd9',b''): break
                raw_length=file.read(2)
                if len(raw_length)!=2: break
                length=int.from_bytes(raw_length,'big')-2
                chunks.append(f'FF{marker.hex().upper()}')
                if marker==b'\xeb':
                    app11+=1
                    prefix=file.read(min(length,2))
                    jumbf+=int(prefix==b'JP')
                    file.seek(length-len(prefix),1)
                else: file.seek(length,1)
    return dict(container_tags=';'.join(sorted(set(chunks))),png_cabx='caBX' in chunks,
                png_text=any(x in chunks for x in ('tEXt','iTXt','zTXt')),jpeg_app11=app11,jpeg_jumbf=jumbf)


def group_edges(out, prompts):
    candidates=pd.read_csv(out/'clip_neighbors_095.csv'); cross=candidates[candidates.prompt_a!=candidates.prompt_b].copy()
    cross['a']=cross[['prompt_a','prompt_b']].min(axis=1); cross['b']=cross[['prompt_a','prompt_b']].max(axis=1)
    lex=pd.read_csv(out/'prompt_candidates.csv')
    lexical={tuple(sorted((r.prompt_a,r.prompt_b))) for r in lex.itertuples()}
    rows=[]
    for (a,b),pairs in cross.groupby(['a','b']):
        best=pairs.loc[pairs.cosine.idxmax()]
        rows.append(dict(prompt_a=a,prompt_b=b,clip_pairs=len(pairs),max_cosine=best.cosine,
                         representative_a=best.path_a,representative_b=best.path_b,lexical_candidate=(a,b) in lexical))
    observed={(r['prompt_a'],r['prompt_b']) for r in rows}
    for a,b in sorted(lexical-observed):
        rows.append(dict(prompt_a=a,prompt_b=b,clip_pairs=0,max_cosine=None,representative_a='',representative_b='',lexical_candidate=True))
    edges=pd.DataFrame(rows).sort_values(['prompt_a','prompt_b'])
    edges.to_csv(out/'prompt_group_candidates.csv',index=False)
    parent={int(i):int(i) for i in prompts.prompt_id}
    def find(a):
        while parent[a]!=a:
            parent[a]=parent[parent[a]]; a=parent[a]
        return a
    for row in edges.itertuples():
        a,b=find(row.prompt_a),find(row.prompt_b); parent[max(a,b)]=min(a,b)
    groups=pd.DataFrame({'prompt_id':list(parent),'proposed_group_id':[find(i) for i in parent]})
    groups.to_csv(out/'prompt_group_proposal.csv',index=False)
    return groups,edges


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--repo',type=Path,required=True)
    a=p.parse_args(); out=a.out
    sys.path.insert(0,str(a.repo))
    from src.data.jpeg_info import IJG_TABLES
    data=pd.read_csv(out/'inventory.csv'); prompts=pd.read_csv(out/'prompts.csv'); content=pd.read_csv(out/'clip_content_scores.csv')
    records=[]
    for path in data.path:
        records.append(dict(path=path,**marker_inventory(a.root/path)))
    markers=pd.DataFrame(records); markers.to_csv(out/'container_markers.csv',index=False)
    jpeg=data[data.format=='JPEG'].copy()
    def quality(tables):
        luma=sorted(json.loads(tables)['0']); return next((q for q,ref in IJG_TABLES.items() if ref==luma),None)
    jpeg['ijg_quality']=jpeg.jpeg_qtables.map(quality)
    jpeg.groupby(['model','ijg_quality','jpeg_subsampling'],dropna=False).size().rename('count').reset_index().to_csv(out/'jpeg_quality.csv',index=False)
    flags=['real_world_scene','virtual_scene','creative','fidelity','text_rendering']
    matrix=prompts[flags].astype(int); (matrix.T@matrix).to_csv(out/'taxonomy_cooccurrence.csv')
    merged=content.merge(data[['path','model','prompt_id','format']],on='path',validate='one_to_one').merge(prompts[['prompt_id',*flags]],on='prompt_id',validate='many_to_one')
    pd.crosstab(merged.model,merged.top_category).to_csv(out/'clip_content_by_model.csv')
    pd.crosstab(merged.format,merged.top_category).to_csv(out/'clip_content_by_format.csv')
    parts=[]
    for flag in flags:
        counts=pd.crosstab(merged[flag],merged.top_category).reset_index().rename(columns={flag:'flag_value'}); counts.insert(0,'flag',flag); parts.append(counts)
    pd.concat(parts).to_csv(out/'clip_content_by_taxonomy.csv',index=False)
    per_prompt=data.assign(png=data.format.eq('PNG')).groupby('prompt_id').png.sum()
    per_prompt.rename('png_count').to_csv(out/'png_per_prompt.csv')
    groups,edges=group_edges(out,prompts)
    stats=dict(container_png_text=int(markers.png_text.sum()),container_png_cabx=int(markers.png_cabx.sum()),
               container_jpeg_app11=int((markers.jpeg_app11>0).sum()),container_jpeg_jumbf=int((markers.jpeg_jumbf>0).sum()),
               jpeg_unique_profiles=int(jpeg.jpeg_qtables.nunique()),jpeg_quality_counts={str(k):int(v) for k,v in jpeg.ijg_quality.value_counts(dropna=False).items()},
               png_per_prompt_distribution={str(k):int(v) for k,v in per_prompt.value_counts().sort_index().items()},
               clip_top_category=content.top_category.value_counts().to_dict(),
               clip_photo_margin_median=float(content.photo_margin.median()),
               candidate_prompt_edges=len(edges), proposed_groups=groups.proposed_group_id.nunique(),
               prompts_in_multi_groups=int(groups.proposed_group_id.duplicated(keep=False).sum()),
               group_sizes={str(k):int(v) for k,v in groups.groupby('proposed_group_id').size().value_counts().sort_index().items()})
    (out/'derived_summary.json').write_text(json.dumps(stats,indent=2)+'\n',encoding='utf8')
    print(json.dumps(stats,indent=2))


if __name__=='__main__': main()
