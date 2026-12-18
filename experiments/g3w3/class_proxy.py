"""Independent CLIP B/32 ImageNet class proxy for the class-controlled baseline only."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from transformers import CLIPModel, CLIPProcessor


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--repo',type=Path,required=True); p.add_argument('--cache',type=Path,required=True); p.add_argument('--out',type=Path,required=True); a=p.parse_args()
    torch.set_num_threads(2)
    mapping=pd.read_csv(a.out/'imagenet_classes.csv'); source=a.repo/'results/g3w3/w3a'
    rows=pd.read_csv(source/'inventory.csv',usecols=['path']); image=np.load(source/'clip_b32_features.npy').astype(np.float32)
    assert len(image)==len(rows)
    snapshot=a.cache/'models--openai--clip-vit-base-patch32'/'snapshots'/'3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268'
    model=CLIPModel.from_pretrained(str(snapshot),local_files_only=True).eval(); processor=CLIPProcessor.from_pretrained(str(snapshot),local_files_only=True)
    texts=['a photo of a '+label.replace('_',' ') for label in mapping.label]
    vectors=[]
    with torch.inference_mode():
        for start in range(0,len(texts),64):
            t=processor(text=texts[start:start+64],return_tensors='pt',padding=True)
            result=model.get_text_features(**t); v=result if isinstance(result,torch.Tensor) else result.pooler_output
            vectors.append(torch.nn.functional.normalize(v.float(),dim=-1).numpy())
    text=np.concatenate(vectors); image/=np.linalg.norm(image,axis=1,keepdims=True)
    scores=image@text.T; indices=np.argpartition(-scores,10,axis=1)[:,:10]
    indices=np.take_along_axis(indices,np.argsort(-np.take_along_axis(scores,indices,axis=1),axis=1),axis=1)
    for k in range(10): rows[f'wnid_{k+1}']=mapping.wnid.to_numpy()[indices[:,k]]; rows[f'cosine_{k+1}']=scores[np.arange(len(scores)),indices[:,k]]
    rows.to_csv(a.out/'class_proxy_top10.csv',index=False,float_format='%.6f')


if __name__=='__main__': main()
