"""Local contact sheets for Qwen/GenImage candidate matches; no raw images in Git."""
import argparse
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--project',type=Path,required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--sheets',type=Path,required=True); a=p.parse_args()
    a.sheets.mkdir(parents=True,exist_ok=True)
    rows=pd.read_csv(a.out/'qwen_vs_legacy_candidates.csv')
    rows=rows[rows.source.eq('genimage_protected')&((rows.reference.str.contains('/val/',regex=False))|(rows.hamming<=2))].reset_index(drop=True)
    rows.insert(0,'review_id',range(1,len(rows)+1)); rows.to_csv(a.out/'qwen_legacy_visual_review_sample.csv',index=False)
    for start in range(0,len(rows),6):
        part=rows.iloc[start:start+6]; result=Image.new('RGB',(3*440,((len(part)+2)//3)*244),'white'); draw=ImageDraw.Draw(result)
        for i,row in enumerate(part.itertuples(index=False)):
            x,y=(i%3)*440,(i//3)*244
            for k,relative,folder in [(0,row.qwen_path,'Qwen-Image-Bench'),(1,row.reference,'GenImage')]:
                try:
                    with Image.open(a.project/folder/relative) as im:
                        im.thumbnail((210,205)); result.paste(im.convert('RGB'),(x+k*220+(220-im.width)//2,y))
                except OSError: draw.text((x+k*220+5,y+80),'Unavailable',fill='red')
            draw.text((x+4,y+205),f'{row.review_id} | Hamming {row.hamming}',fill='black')
            draw.text((x+4,y+220),f'{Path(row.qwen_path).stem} | {Path(row.reference).stem[:24]}',fill='black')
        result.save(a.sheets/f'qwen_legacy_{start//6+1}.jpg',quality=92)


if __name__=='__main__': main()
