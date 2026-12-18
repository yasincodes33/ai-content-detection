"""W3-E view plans: legacy A0, paired A1, optional A2/A1R, train only."""
import hashlib
import math
import numpy as np
import pandas as pd

ARMS=('A0','A1','A2','A1R')


def rng_for(tag,key,seed=42):
    value=hashlib.md5(f'{seed}:{tag}:{key}'.encode()).hexdigest()
    return np.random.default_rng(int(value[:16],16))


def shared_bounds(manifests):
    cols=['pair_id','split','source_path','width','height','y']
    allrows=pd.concat([v[cols] for v in manifests.values()],ignore_index=True)
    data=allrows[allrows.split.eq('train')].copy();data['short']=data[['width','height']].min(axis=1)
    assert data.groupby('pair_id').size().eq(8).all() and data[data.y.eq(1)].groupby('pair_id').source_path.nunique().eq(1).all()
    return data.groupby('pair_id').short.min().astype(int).to_dict()


def log_side(rng,low,high):
    if low==high:return low
    return int(round(math.exp(rng.uniform(math.log(low),math.log(high)))))


def plan_for(row,arm,common_min,seed=42):
    if row.split!='train':raise ValueError('Training augmentation is restricted to train')
    if arm not in ARMS:raise ValueError(arm)
    w,h=int(row.width),int(row.height); pair=str(row.pair_id);key=str(row.source_path);short=min(w,h)
    if arm=='A0':
        jpeg_rng=rng_for('g3w_jpeg',key,seed);jpeg=jpeg_rng.random()<.5;quality=int(jpeg_rng.integers(30,101)) if jpeg else 0
        branch='crop' if rng_for('g3w3_A0_branch',key,seed).random()<.5 else 'rotate'
        rotation=0;side=0;left=top=0;scale_target=0
        if branch=='crop':
            rng=rng_for('g3w_kirpB',key,seed);candidate=log_side(rng,256,1024)
            if candidate<short:
                side=candidate;left=int(rng.integers(0,w-side+1));top=int(rng.integers(0,h-side+1))
        else:rotation=int(rng_for('g3w_don',key,seed).integers(3)+1)*90
        sw,sh=w,h
    else:
        rng=rng_for('g3w3_pair_jpeg',pair,seed);jpeg=rng.random()<.5;quality=int(rng.integers(30,101)) if jpeg else 0
        branch='crop' if rng_for('g3w3_pair_branch',pair,seed).random()<.5 else 'rotate'
        rotation=0;side=0;left=top=0;scale_target=0;sw,sh=w,h;limit=common_min
        if arm=='A1R' and rng_for('g3w3_pair_scale_gate',pair,seed).random()<.5:
            target_rng=rng_for('g3w3_pair_scale',pair,seed);scale_target=log_side(target_rng, min(384,common_min),common_min)
            sw,sh=(scale_target,max(scale_target,round(h*scale_target/w))) if w<=h else (max(scale_target,round(w*scale_target/h)),scale_target)
            limit=scale_target
        if branch=='crop':
            upper=min(1024,limit-1)
            if upper>=256:
                if arm=='A2':
                    fraction=rng_for('g3w3_pair_crop_fraction',pair,seed).uniform(max(.5,256/common_min),1)
                    side=min(min(sw,sh)-1,max(256,int(round(min(sw,sh)*fraction))))
                else:side=log_side(rng_for('g3w3_pair_crop_side',pair,seed),256,upper)
                location=rng_for('g3w3_pair_crop_position',pair+'|'+key,seed);left=int(location.integers(0,sw-side+1));top=int(location.integers(0,sh-side+1))
        else:rotation=int(rng_for('g3w3_pair_rotate',pair,seed).integers(3)+1)*90
    area=side*side/(sw*sh) if side else 1.0
    return dict(arm=arm,jpeg_applied=bool(jpeg),jpeg_quality=quality,branch=branch,crop_applied=bool(side),crop_side=side,crop_left=left,crop_top=top,rotation=rotation,scale_target=scale_target,scaled_width=sw,scaled_height=sh,area_retained=area,scale_ratio=min(sw,sh)/short,output_short=side if side else min(sw,sh))


def render_views(image,plan):
    from src.features import transforms as t
    first=t.jpeg(image,plan['jpeg_quality'],'4:2:0') if plan['jpeg_applied'] else image
    second=image
    if plan['scale_target']:second=t.resize_short(second,plan['scale_target'])
    assert second.size==(plan['scaled_width'],plan['scaled_height'])
    if plan['crop_applied']:
        x,y,side=plan['crop_left'],plan['crop_top'],plan['crop_side'];second=second.crop((x,y,x+side,y+side))
    elif plan['rotation']:second=second.transpose(t.ROTATIONS[plan['rotation']//90-1])
    return t.rc256(first),t.rc256(second)


def read_training_image(project,row):
    """Load one D1 training image with the legacy W2 EXIF orientation handling."""
    from PIL import Image,ImageOps
    if row.split!='train':raise ValueError('Training augmentation is restricted to train')
    with Image.open(project/row.path) as im:
        image=ImageOps.exif_transpose(im).convert('RGB') if im.getexif().get(274,1) not in (0,1) else im.convert('RGB')
    if min(image.size)!=min(row.width,row.height):raise ValueError('Image dimensions changed after D1')
    return image


def training_views(project,row,arm,common_min,seed=42):
    """Public training entry: D1 row -> two 256px views and reproducible plan."""
    image=read_training_image(project,row)
    if image.size!=(row.width,row.height):
        from types import SimpleNamespace
        fields=dict(row._asdict()) if hasattr(row,'_asdict') else vars(row).copy()
        fields.update(width=image.width,height=image.height);row=SimpleNamespace(**fields)
    plan=plan_for(row,arm,common_min,seed)
    return (*render_views(image,plan),plan)
