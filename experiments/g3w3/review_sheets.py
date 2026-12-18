"""Seeded visual review sheets; image pixels stay in a local review directory."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from inventory import REVISION


def sheet(root, rows, target):
    cols, cell, height = 6, 245, 268
    result=Image.new('RGB',(cols*cell,((len(rows)+cols-1)//cols)*height),'white')
    draw=ImageDraw.Draw(result)
    for i, row in enumerate(rows.itertuples(index=False)):
        x,y=(i%cols)*cell,(i//cols)*height
        with Image.open(root/row.path) as im:
            im.thumbnail((cell-8,height-35))
            result.paste(im.convert('RGB'),(x+(cell-im.width)//2,y))
        draw.text((x+4,y+235),f'{row.review_id} | {row.model}',fill='black')
        draw.text((x+4,y+250),f'prompt {row.prompt_id}',fill='black')
    result.save(target,quality=92)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--sheets',type=Path,required=True)
    args=p.parse_args(); args.sheets.mkdir(parents=True,exist_ok=True)
    prompts=pd.read_csv(args.out/'prompts.csv'); rng=np.random.default_rng(42)
    manifest=json.loads((args.root/f'manifest-{REVISION}.json').read_text(encoding='utf8'))
    paths=pd.DataFrame([(r[0],Path(r[0]).parent.name,int(Path(r[0]).stem.split('_')[0])) for r in manifest if r[0].startswith('images/')],columns=['path','model','prompt_id'])
    conditions={'real_scene':prompts.real_world_scene,'virtual_scene':prompts.virtual_scene,
                'text':prompts.text_rendering,'creative_without_text':prompts.creative&~prompts.text_rendering,
                'fidelity_without_creative':prompts.fidelity&~prompts.creative,
                'other':~(prompts.creative|prompts.fidelity)}
    selected=[]; used=set()
    for name,condition in conditions.items():
        available=sorted(set(prompts.loc[condition,'prompt_id'])-used)
        prompt=int(rng.choice(available)); used.add(prompt)
        chunk=paths[paths.prompt_id==prompt].copy(); chunk['stratum']=name; selected.append(chunk)
    rows=pd.concat(selected,ignore_index=True); rows.insert(0,'review_id',np.arange(1,len(rows)+1))
    rows.to_csv(args.out/'visual_sample.csv',index=False)
    for name,group in rows.groupby('stratum',sort=False): sheet(args.root,group,args.sheets/f'{name}.jpg')
    candidates=args.out/'low_information_candidates.csv'
    if candidates.is_file():
        low=pd.read_csv(candidates).reset_index(drop=True)
        low.insert(0,'review_id',np.arange(1,len(low)+1))
        if len(low): sheet(args.root,low,args.sheets/'low_information.jpg')
    for filename,columns in [('image_candidates.csv',('path_a','path_b')),('prompt_group_candidates.csv',('representative_a','representative_b'))]:
        pairs_path=args.out/filename
        if not pairs_path.is_file(): continue
        pairs=pd.read_csv(pairs_path).dropna(subset=list(columns)); pair_rows=[]
        for i,row in enumerate(pairs.itertuples(index=False),1):
            for name in (getattr(row,columns[0]),getattr(row,columns[1])):
                pair_rows.append(dict(review_id=i,path=name,model=Path(name).parent.name,prompt_id=int(Path(name).stem.split('_')[0])))
        for start in range(0,len(pair_rows),18):
            sheet(args.root,pd.DataFrame(pair_rows[start:start+18]),args.sheets/f'{pairs_path.stem}_{start//18+1}.jpg')


if __name__=='__main__': main()
