"""Selection-only evaluation for M3 strict and soft; keep old pair metrics intact."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from transformers import CLIPModel, CLIPProcessor


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,required=True); p.add_argument('--project',type=Path,required=True); p.add_argument('--out',type=Path,required=True);p.add_argument('--sheets',type=Path,required=True)
    a=p.parse_args(); out=a.out; pairs=pd.read_csv(out/'m3_select_pairs.csv')
    previous=pd.read_csv(out/'selection_pair_comparison.csv')
    qsource=a.repo/'results/g3w3/w3a'; qrows=pd.read_csv(qsource/'inventory.csv',usecols=['path']); qfeatures=np.load(qsource/'clip_b32_features.npy').astype(np.float32); qfeatures/=np.linalg.norm(qfeatures,axis=1,keepdims=True); qlookup=dict(zip(qrows.path,range(len(qrows))))
    paths=sorted(set(pairs.real_path)); snapshot=a.project/'modeller/hf_hub/models--openai--clip-vit-base-patch32/snapshots/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268'
    model=CLIPModel.from_pretrained(str(snapshot),local_files_only=True,torch_dtype=torch.float16).eval().to('cuda'); processor=CLIPProcessor.from_pretrained(str(snapshot),local_files_only=True); vectors=[]
    with torch.inference_mode():
        for start in range(0,len(paths),48):
            images=[]
            for path in paths[start:start+48]:
                with Image.open(a.project/'GenImage'/path) as im: images.append(im.convert('RGB'))
            pixels=processor(images=images,return_tensors='pt')['pixel_values'].to('cuda',torch.float16); result=model.get_image_features(pixel_values=pixels); features=result if isinstance(result,torch.Tensor) else result.pooler_output
            vectors.append(torch.nn.functional.normalize(features.float(),dim=-1).cpu().numpy())
            if start%480==0: print('B32',start,len(paths),flush=True)
    real=np.concatenate(vectors); rlookup=dict(zip(paths,range(len(paths)))); pairs['independent_b32_cosine']=(qfeatures[[qlookup[x] for x in pairs.ai_path]]*real[[rlookup[x] for x in pairs.real_path]]).sum(1)
    pairs['proxy_class_agreement']=pairs['rank'].eq(1); pairs['proxy_top10']=pairs['rank'].gt(0)
    proxy=pd.read_csv(out/'class_proxy_top10.csv'); previous=previous.merge(proxy,left_on='ai_path',right_on='path',validate='many_to_one'); previous['proxy_top10']=previous[[f'wnid_{i}' for i in range(1,11)]].eq(previous.real_wnid,axis=0).any(axis=1)
    keep=list(pairs.columns); combined=pd.concat([previous[keep],pairs],ignore_index=True);combined.to_csv(out/'m3_selection_comparison.csv',index=False,float_format='%.6f')
    for keys,name in [(['method'],'overall'),(['method','content_domain'],'domain')]:
        metrics=combined.groupby(keys).agg(n=('ai_path','size'),b32_mean=('independent_b32_cosine','mean'),own_cosine=('own_cosine','mean'),top1=('proxy_class_agreement','mean'),top10=('proxy_top10','mean'));metrics.to_csv(out/f'm3_metrics_{name}.csv');print(metrics.to_string(),flush=True)
    prior=pd.read_csv(out/'blind_review_key.csv'); chosen=prior.drop_duplicates('ai_path').sort_values('review_id'); rng=np.random.default_rng(127); records=[]; a.sheets.mkdir(parents=True,exist_ok=True)
    for start in range(0,len(chosen),6):
        part=chosen.iloc[start:start+6]; sheet=Image.new('RGB',(3*240,len(part)*246),'white'); draw=ImageDraw.Draw(sheet)
        for i,row in enumerate(part.itertuples()):
            options=pairs[pairs.ai_path.eq(row.ai_path)].set_index('method'); order=rng.permutation(['M3_strict','M3_soft']); items=[('AI',a.project/'Qwen-Image-Bench'/row.ai_path)]
            for slot,method in zip('AB',order):
                opt=options.loc[method];items.append((slot,a.project/'GenImage'/opt.real_path));records.append(dict(review_id=row.review_id,slot=slot,method=method,ai_path=row.ai_path,real_path=opt.real_path,content_domain=row.content_domain,prompt_id=row.prompt_id))
            for j,(label,path) in enumerate(items):
                with Image.open(path) as im:
                    im.thumbnail((230,218));sheet.paste(im.convert('RGB'),(j*240+(240-im.width)//2,i*246))
                draw.text((j*240+4,i*246+220),f'{row.review_id} | {label}',fill='black')
        sheet.save(a.sheets/f'm3_{start//6+1}.jpg',quality=93)
    pd.DataFrame(records).to_csv(out/'m3_blind_key.csv',index=False)

if __name__=='__main__': main()
