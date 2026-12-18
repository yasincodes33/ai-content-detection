"""Validation-only independent B/32 proxy and blinded visual sheets for M0/M1/M2."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image,ImageDraw
from transformers import CLIPModel,CLIPProcessor


def projected(x): return x if isinstance(x,torch.Tensor) else x.pooler_output


def blind_sheets(pairs,root,out,sheets):
    ai=pairs[pairs.method.eq('M2')][['ai_path','model','content_domain','prompt_id']].reset_index(drop=True); rng=np.random.default_rng(42)
    selected=[]; styles=['photo','render','illustration','design']
    for index,(_,group) in enumerate(ai.groupby('model')):
        for offset in range(2):
            style=styles[(index*2+offset)%4]; pool=group[group.content_domain.eq(style)&~group.ai_path.isin(selected)]
            if pool.empty: pool=group[~group.ai_path.isin(selected)]
            selected.append(str(rng.choice(pool.ai_path)))
    records=[]
    for i,path in enumerate(selected,1):
        part=pairs[pairs.ai_path.eq(path)].set_index('method'); order=rng.permutation(['M0','M1','M2'])
        for slot,method in zip('ABC',order):
            row=part.loc[method]; records.append(dict(review_id=i,slot=slot,method=method,ai_path=path,real_path=row.real_path,model=row.model,content_domain=row.content_domain,prompt_id=row.prompt_id))
    review=pd.DataFrame(records); review.to_csv(out/'blind_review_key.csv',index=False)
    sheets.mkdir(parents=True,exist_ok=True)
    for start in range(0,len(selected),6):
        result=Image.new('RGB',(4*244,min(6,len(selected)-start)*264),'white'); draw=ImageDraw.Draw(result)
        for row_index,path in enumerate(selected[start:start+6]):
            part=review[review.ai_path.eq(path)]; identifier=part.review_id.iloc[0]
            items=[('AI',root/'Qwen-Image-Bench'/path)]+[(r.slot,root/'GenImage'/r.real_path) for r in part.itertuples()]
            for column,(label,file) in enumerate(items):
                with Image.open(file) as im:
                    im.thumbnail((230,235)); result.paste(im.convert('RGB'),(column*244+(244-im.width)//2,row_index*264))
                draw.text((column*244+4,row_index*264+238),f'{identifier} | {label}',fill='black')
            draw.text((4,row_index*264+250),f'{part.model.iloc[0]} | {part.content_domain.iloc[0]}',fill='black')
        result.save(sheets/f'blind_{start//6+1}.jpg',quality=92)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--repo',type=Path,required=True); p.add_argument('--project',type=Path,required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--sheets',type=Path,required=True); a=p.parse_args()
    pairs=pd.read_csv(a.out/'matching_variants.csv'); pairs=pairs[pairs.split.eq('select')].copy(); assert set(pairs.method)=={'M0','M1','M2'}
    qwen_source=a.repo/'results/g3w3/w3a'; qrows=pd.read_csv(qwen_source/'inventory.csv',usecols=['path']); qfeatures=np.load(qwen_source/'clip_b32_features.npy').astype(np.float32); qfeatures/=np.linalg.norm(qfeatures,axis=1,keepdims=True)
    qlookup={path:i for i,path in enumerate(qrows.path)}
    paths=sorted(set(pairs.real_path)); snapshot=a.project/'modeller/hf_hub/models--openai--clip-vit-base-patch32/snapshots/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268'
    model=CLIPModel.from_pretrained(str(snapshot),local_files_only=True,torch_dtype=torch.float16).eval().to('cuda'); processor=CLIPProcessor.from_pretrained(str(snapshot),local_files_only=True)
    vectors=[]
    with torch.inference_mode():
        for start in range(0,len(paths),48):
            images=[]
            for path in paths[start:start+48]:
                with Image.open(a.project/'GenImage'/path) as im: images.append(im.convert('RGB'))
            pixels=processor(images=images,return_tensors='pt')['pixel_values'].to('cuda',torch.float16)
            vectors.append(torch.nn.functional.normalize(projected(model.get_image_features(pixel_values=pixels)).float(),dim=-1).cpu().numpy())
    real=np.concatenate(vectors); rlookup={path:i for i,path in enumerate(paths)}
    pairs['independent_b32_cosine']=(qfeatures[[qlookup[x] for x in pairs.ai_path]]*real[[rlookup[x] for x in pairs.real_path]]).sum(1)
    proxy=pd.read_csv(a.out/'class_proxy_top10.csv',usecols=['path','wnid_1']).rename(columns={'path':'ai_path','wnid_1':'proxy_wnid'})
    pairs=pairs.merge(proxy,on='ai_path',validate='many_to_one'); pairs['proxy_class_agreement']=pairs.real_wnid.eq(pairs.proxy_wnid)
    pairs.to_csv(a.out/'selection_pair_comparison.csv',index=False,float_format='%.6f')
    pairs.groupby(['method','content_domain']).agg(n=('ai_path','size'),b32_mean=('independent_b32_cosine','mean'),b32_median=('independent_b32_cosine','median'),proxy_class_agreement=('proxy_class_agreement','mean')).to_csv(a.out/'selection_content_metrics.csv')
    pairs.groupby('method').agg(n=('ai_path','size'),b32_mean=('independent_b32_cosine','mean'),b32_median=('independent_b32_cosine','median'),proxy_class_agreement=('proxy_class_agreement','mean')).to_csv(a.out/'selection_metrics.csv')
    wide=pairs.pivot(index=['prompt_id','ai_path'],columns='method',values='independent_b32_cosine'); group=wide.groupby('prompt_id').mean(); rng=np.random.default_rng(42); comparisons=[]
    for x,y in [('M1','M0'),('M2','M0'),('M2','M1')]:
        diff=(group[x]-group[y]).to_numpy(); boots=diff[rng.integers(0,len(diff),size=(5000,len(diff)))].mean(1)
        comparisons.append(dict(method_a=x,method_b=y,prompt_mean_difference=float(diff.mean()),ci_low=float(np.quantile(boots,.025)),ci_high=float(np.quantile(boots,.975))))
    pd.DataFrame(comparisons).to_csv(a.out/'selection_paired_bootstrap.csv',index=False)
    (a.out/'selection_evaluation_protocol.json').write_text(json.dumps(dict(split='select only',independent_proxy='CLIP B/32 image projection; architecturally related to M1 and text proxy of M0, not manual truth',bootstrap='5000 prompt-cluster draws seed 42',blind_visual_n=36),indent=2)+'\n')
    blind_sheets(pairs,a.project,a.out,a.sheets)


if __name__=='__main__': main()
