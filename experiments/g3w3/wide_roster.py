"""Common broad local W3-H follow-up roster. No remote sources or test images."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np,pandas as pd

def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--project',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--cache',type=Path,required=True);a=p.parse_args();sys.path.insert(0,str(a.repo));from experiments.g3w.extract_features import iter_images
 a.out.mkdir(parents=True,exist_ok=True);a.cache.mkdir(parents=True,exist_ok=True);r=a.repo/'results/g3w';w=a.repo/'results/g3w3';parts=[];excluded=set(json.loads((r/'excluded_keys.json').read_text()))|set(json.loads((r/'excluded_keys_g3w2.json').read_text()))
 def add(frame,split,group,origin,raw_path):
  f=frame.copy();f['split']=split;f['group']=group;f['origin']=origin;f['raw_path']=raw_path;f['source']=f.source if 'source' in f else origin;f['model']=f.model if 'model' in f else origin;f['content_domain']=f.content_domain if 'content_domain' in f else 'legacy';f['prompt_id']=f.prompt_id if 'prompt_id' in f else -1;f['pair_id']=f.pair_id if 'pair_id' in f else origin+'|'+f.key.astype(str);f['key']=f.key.astype(str);f['source_path']=f.source_path if 'source_path' in f else f.raw_path;f['width']=f.width if 'width' in f else 0;f['height']=f.height if 'height' in f else 0;f['target_quality']=f.target_quality if 'target_quality' in f else 0;f['target_subsampling']=f.target_subsampling if 'target_subsampling' in f else 0
  parts.append(f[['split','group','origin','raw_path','source','model','content_domain','prompt_id','pair_id','key','source_path','width','height','target_quality','target_subsampling','y']])
 g=pd.read_csv(r/'genimage_64k.csv');g=pd.concat([x.sample(4000,random_state=42) for _,x in g.groupby('y')]);add(g,'train','genimage','genimage_train','GenImage/'+g.path)
 v=pd.read_csv(a.repo/'configs/splits/v2_val_sel.csv');v=pd.concat([x.sample(4000,random_state=42) for _,x in v.groupby('label')]);v['y']=v.label;v['key']=v.path;add(v,'oldval','genimage','genimage_val','GenImage/'+v.path)
 q=pd.read_csv(w/'w3f/w3f_train_M2.csv');q['key']=q.source_path;add(q,'train','qwen','qwen_train',q.path)
 d=pd.read_csv(w/'w3d/dataset_M2_D1.csv');d=d[d.split.isin(['select','calibration'])];d['key']=d.source_path
 for split,x in d.groupby('split'):add(x,split,'qwen','qwen_dev',x.path)
 def cache(name,frame,split):
  frame=frame.reset_index(drop=True);names=[name+'_'+hashlib.sha256(str(k).encode()).hexdigest()+'.img' for k in frame.key];paths=[a.cache/n for n in names];done=np.array([p.exists() and p.stat().st_size>0 for p in paths]);count=0
  for idx,raw,key in iter_images(name,frame,done):
   assert str(key)==str(frame.key.iloc[idx]);assert isinstance(raw,bytes) and raw;paths[idx].write_bytes(raw);count+=1
  assert all(p.exists() and p.stat().st_size>0 for p in paths),(name,count,len(paths));add(frame,split,'extra',name,['cache:'+p.name for p in paths]);print(name,'cached',len(paths),count,flush=True)
 of=pd.read_csv(r/'openfake_train.csv');of=of[~of.key.isin(excluded)];fo=pd.read_csv(r/'fodb_train.csv');fo=fo[~fo.key.isin(excluded)];assert fo.y.eq(0).all();of=pd.concat([of[of.y.eq(1)].sample(2000,random_state=42),of[of.y.eq(0)].sample(2000-len(fo),random_state=42)]);cache('openfake_train',of,'train');cache('fodb_train',fo,'train')
 od=pd.read_csv(r/'openfake_dev.csv');od=od[od.model.ne('tiny-random-sana')];cache('openfake_dev',od,'old_photo');fd=pd.read_csv(r/'fodb_dev.csv');fd=fd[fd.source.eq('fodb_orig')];cache('fodb_dev',fd,'old_photo');rd=pd.read_csv(r/'reddit_dev.csv');cache('reddit_dev',rd,'old_reddit')
 rows=pd.concat(parts,ignore_index=True).sort_values(['split','origin','key']).reset_index(drop=True);assert not rows.split.eq('test').any();assert rows.raw_path.is_unique;assert rows[rows.split.eq('train')].groupby(['group','y']).size().groupby(level=0).nunique().eq(1).all();rows.to_csv(a.out/'roster.csv',index=False);print(rows.groupby(['split','group','y']).size().to_string(),flush=True)
if __name__=='__main__':main()
