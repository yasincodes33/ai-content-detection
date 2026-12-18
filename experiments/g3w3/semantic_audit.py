"""Exploratory CLIP B/32 content scores and nearest image neighbors (not labels)."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from inventory import REVISION


DESCRIPTIONS = {
    'photo': ['a natural photograph taken with a camera', 'a realistic documentary photograph'],
    'illustration': ['a hand drawn illustration or painting', 'a cartoon or anime drawing'],
    'render': ['a computer generated 3D render', 'a digitally rendered fantasy scene'],
    'design': ['a graphic design poster with typography', 'a logo or infographic design'],
}


def projected(output):
    return output if isinstance(output, torch.Tensor) else output.pooler_output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--batch',type=int,default=48)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    rows=json.loads((args.root/f'manifest-{REVISION}.json').read_text(encoding='utf8'))
    paths=[r[0] for r in rows if r[0].startswith('images/')]
    repo=args.cache/'models--openai--clip-vit-base-patch32'
    snapshot=next((repo/'snapshots').iterdir())
    device='cuda' if torch.cuda.is_available() else 'cpu'
    dtype=torch.float16 if device=='cuda' else torch.float32
    model=CLIPModel.from_pretrained(str(snapshot),local_files_only=True,torch_dtype=dtype).eval().to(device)
    processor=CLIPProcessor.from_pretrained(str(snapshot),local_files_only=True)
    texts=[text for pair in DESCRIPTIONS.values() for text in pair]
    with torch.inference_mode():
        tokens=processor(text=texts,return_tensors='pt',padding=True)
        tv=projected(model.get_text_features(**{k:v.to(device) for k,v in tokens.items()}))
        tv=torch.nn.functional.normalize(tv.float(),dim=-1).reshape(len(DESCRIPTIONS),2,-1).mean(1)
        tv=torch.nn.functional.normalize(tv,dim=-1)
        vectors=[]
        for start in range(0,len(paths),args.batch):
            images=[]
            for path in paths[start:start+args.batch]:
                with Image.open(args.root/path) as im: images.append(im.convert('RGB'))
            pixels=processor(images=images,return_tensors='pt')['pixel_values'].to(device,dtype)
            vectors.append(torch.nn.functional.normalize(projected(model.get_image_features(pixel_values=pixels)).float(),dim=-1).cpu())
            if start//args.batch%20==0: print(f'{start+len(images)}/{len(paths)} embeddings',flush=True)
        features=torch.cat(vectors)
        np.save(args.out/'clip_b32_features.npy',features.numpy().astype(np.float16))
        scores=(features.to(device)@tv.T).cpu().numpy()
        data=pd.DataFrame(scores,columns=list(DESCRIPTIONS)); data.insert(0,'path',paths)
        data['top_category']=np.array(list(DESCRIPTIONS))[scores.argmax(1)]
        data['photo_margin']=scores[:,0]-scores[:,1:].max(1)
        data.to_csv(args.out/'clip_content_scores.csv',index=False,float_format='%.6f')
        ids=np.array([int(Path(path).stem.split('_')[0]) for path in paths]); matrix=features.to(device)
        hits=[]; nearest=[]
        for start in range(0,len(paths),256):
            end=min(start+256,len(paths)); similarity=matrix[start:end]@matrix.T
            row_ids=torch.arange(start,end,device=device); local=torch.arange(end-start,device=device)
            similarity[local,row_ids]=-1
            cross=torch.as_tensor(ids[start:end,None]!=ids[None,:],device=device)
            val,idx=similarity.masked_fill(~cross,-1).topk(3,dim=1)
            for i,(values,indices) in enumerate(zip(val.cpu().tolist(),idx.cpu().tolist())):
                for rank,(v,j) in enumerate(zip(values,indices),1):
                    nearest.append((paths[start+i],paths[j],rank,v))
            left,right=torch.where((similarity>=.95)&(row_ids[:,None]<torch.arange(len(paths),device=device)))
            values=similarity[left,right].cpu().tolist()
            for i,j,v in zip(left.cpu().tolist(),right.cpu().tolist(),values):
                a=start+i; hits.append((paths[a],paths[j],int(ids[a]),int(ids[j]),v))
        pd.DataFrame(hits,columns=['path_a','path_b','prompt_a','prompt_b','cosine']).to_csv(args.out/'clip_neighbors_095.csv',index=False,float_format='%.6f')
        pd.DataFrame(nearest,columns=['path_a','path_b','rank','cosine']).to_csv(args.out/'clip_cross_prompt_top3.csv',index=False,float_format='%.6f')
    (args.out/'clip_protocol.json').write_text(json.dumps(dict(model='openai/clip-vit-base-patch32',snapshot=snapshot.name,descriptions=DESCRIPTIONS,device=device,threshold=.95,nearest_cross_prompt=3),indent=2)+'\n')


if __name__=='__main__': main()
