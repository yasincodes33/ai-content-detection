"""Replay existing W3-F/G source views for matched DINO cache and CLIP extraction."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np,pandas as pd
from PIL import Image,ImageOps

class Replay:
 def __init__(self,repo,project,cache,rows):
  from experiments.g3w import common as E
  self.repo,self.project,self.cache,self.rows=repo,project,cache,rows;self.E=E;r=repo/'results/g3w';w=repo/'results/g3w3';self.bounds=pd.read_csv(w/'w3e/w3e_shared_bounds.csv').set_index('pair_id').shared_short_bound.to_dict()
  self.g=pd.read_csv(r/'genimage_64k.csv');self.gmap=pd.Series(np.arange(len(self.g)),index=self.g.key);self.gbranch=np.random.default_rng(11).random(len(self.g))<.5;self.g1=E.MainFeatures('jpeg_only/train_v2');self.g2,self.gv,_=E.load_set('genimage_64k')
  self.ext={};offset=0
  for n in ['openfake_train','fodb_train']:
   x,views,meta=E.load_set(n);self.ext[n]=(x,views,pd.Series(np.arange(len(meta)),index=meta.key),offset);offset+=len(meta)
  self.ebranch=np.random.default_rng(12).random(offset)<.5
  self.ov,self.oy=E._load_val_sel();base=pd.read_csv(repo/'configs/splits/v2_val_sel.csv');self.ovmap=pd.Series(np.arange(len(base)),index=base.path)
  for n in ['openfake_dev','fodb_dev','reddit_dev']:
   x,views,meta=E.load_set(n);self.ext[n]=(x,views,pd.Series(np.arange(len(meta)),index=meta.key),0)
  f=repo/'features/g3w3';q=pd.read_csv(f/'w3g/train_rows.csv');self.qt=np.load(f/'w3g/train_A1_A2_A1R.npy',mmap_mode='r');self.qtmap=pd.Series(np.arange(len(q)),index=q.path);q=pd.read_csv(f/'w3f/D1/rows.csv');self.qv=np.load(f/'w3f/D1/features.npy',mmap_mode='r');self.qvmap=pd.Series(np.arange(len(q)),index=q.feature_key)
 def cached(self,row):
  if row.origin=='qwen_train':return self.qt[self.qtmap.loc[row.raw_path],1]
  if row.origin=='qwen_dev':return self.qv[self.qvmap.loc['clean|'+row.raw_path],:1]
  if row.origin=='genimage_train':
   i=self.gmap.loc[row.key];return np.stack([self.g1[np.array([int(self.g.iloc[i].ix)])][0],self.g2[i,self.gv.index('rotate90' if self.gbranch[i] else 'crop_same_scale')]])
  if row.origin=='genimage_val':return self.ov[self.ovmap.loc[row.key]][None]
  x,views,index,offset=self.ext[row.origin];i=index.loc[row.key]
  if row.split=='train':return np.stack([x[i,views.index('jpeg')],x[i,views.index('rotate90' if self.ebranch[offset+i] else 'crop_same_scale')]])
  return x[i,views.index('upright' if row.origin=='fodb_dev' else 'raw')][None]
 def native(self,row):
  from src.features import transforms as T
  from src.features.degradations import apply_view
  from experiments.g3w.extract_features import make_view
  from w3e_augmentation import plan_for
  path=self.cache/row.raw_path[6:] if row.raw_path.startswith('cache:') else self.project/row.raw_path
  with Image.open(path) as im:
   raw=im.convert('RGB');upright=ImageOps.exif_transpose(im).convert('RGB') if im.getexif().get(274,1) not in (0,1) else raw
  if row.split!='train':return [upright if row.origin=='fodb_dev' else raw]
  if row.group=='qwen':
   row=SimpleNamespace(**row._asdict()) if hasattr(row,'_asdict') else SimpleNamespace(**vars(row));row.width,row.height=upright.size;plan=plan_for(row,'A2',int(self.bounds[row.pair_id]));first=T.jpeg(upright,plan['jpeg_quality'],'4:2:0') if plan['jpeg_applied'] else upright;second=upright
   if plan['crop_applied']:left,top,side=plan['crop_left'],plan['crop_top'],plan['crop_side'];second=second.crop((left,top,left+side,top+side))
   elif plan['rotation']:second=second.transpose(T.ROTATIONS[plan['rotation']//90-1])
   return [first,second]
  equalized=T.jpeg(upright,int(row.target_quality),int(row.target_subsampling)) if row.target_quality else upright
  if row.origin=='genimage_train':
   i=self.gmap.loc[row.key];first=apply_view(raw,'jpeg_only',row.key,42);second=make_view(raw,upright,equalized,'rotate90' if self.gbranch[i] else 'crop_same_scale',row.key);return [first,second]
  _,_,index,offset=self.ext[row.origin];i=index.loc[row.key];return [make_view(raw,upright,equalized,'jpeg',row.key),make_view(raw,upright,equalized,'rotate90' if self.ebranch[offset+i] else 'crop_same_scale',row.key)]
