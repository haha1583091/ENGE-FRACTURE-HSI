"""Read-only helpers for V2-Fast diagnostics (no torch or training)."""
from pathlib import Path
import argparse, json, re, hashlib
import numpy as np
import pandas as pd
from PIL import Image

HERE=Path(__file__).resolve().parent

def args_config(description):
    p=argparse.ArgumentParser(description=description)
    p.add_argument('--config',type=Path,default=HERE/'config.json')
    return p

def setup(args,folder):
    c=json.loads(args.config.read_text(encoding='utf-8-sig'))
    root=Path(c['output_dir']); out=root/folder;out.mkdir(parents=True,exist_ok=True)
    return c,root,out

def split(root,c):
    p=root/'01_data'/'split.csv'; d=pd.read_csv(p,dtype={'name':str,'group':str})
    if d[['name','group','split']].isna().any().any() or d.name.duplicated().any() or d.groupby('base').split.nunique().max()!=1 or (c.get('strict_source_groups') and d.groupby('group').split.nunique().max()!=1):raise ValueError('Invalid or leaking split')
    if d.split.value_counts().to_dict()!=c['expected_split_counts']:raise ValueError('Split count mismatch')
    d=d[d['name']==d['base']].copy()
    if d.split.value_counts().to_dict()!=c['expected_original_counts']:raise ValueError('Original count mismatch')
    return d

def aligned(r,c):
    from common import aligned as read_aligned
    return read_aligned(dict(name=r.name,hdr=r.hdr,mask=r.mask),c)

def save(d,p):
    pd.DataFrame(d).to_csv(p,index=False,encoding='utf-8-sig')

def counts(p,t):
    return np.array([(p&t).sum(),(p&~t).sum(),(~p&t).sum(),(~p&~t).sum()],dtype=np.int64)

def f1(a):
    a=np.asarray(a,dtype=float); den=2*a[...,0]+a[...,1]+a[...,2]
    return np.divide(2*a[...,0],den,out=np.full_like(den,np.nan),where=den>0)

def read_per_image(path, suite='05_module_ablation'):
    d=pd.read_csv(path);d=d[d.suite==suite].copy(); keys=['case','seed','mode','name']
    if d.empty or d[keys+['group']].isna().any().any() or d.duplicated(keys).any():raise ValueError('Missing/duplicate per-image records')
    cols=['TP','FP','FN','TN'];a=d[cols].to_numpy(float)
    if not np.isfinite(a).all() or (a<0).any() or (a!=np.floor(a)).any():raise ValueError('Invalid confusion counts')
    d['gt']=d.TP+d.FN;d['pixels']=d[cols].sum(axis=1)
    if (d.groupby('name')[['gt','pixels','group']].nunique()>1).any().any():raise ValueError('Inconsistent target counts or group IDs')
    return d

def verify_names(d,s):
    t=s[s.split=='test'].set_index('name').group.to_dict()
    for k,g in d.groupby(['case','seed','mode']):
        if g.set_index('name').group.to_dict()!=t:raise ValueError(f'Test identities mismatch: {k}')

def prediction_ref(root,case,seed,mode):
    p=root/'05_module_ablation'/case/seed/'model_reference.json'
    ref=json.loads(p.read_text(encoding='utf-8-sig'));cache=Path(ref['cache_dir'])
    if not cache.is_dir():raise FileNotFoundError(cache)
    t=pd.read_csv(cache/'test_summary.csv');flag=t.TTA.astype(str).str.lower().eq('true'); t=t[flag==(mode=='TTA')]
    if len(t)!=1:raise ValueError(f'Expected one threshold: {case}/{seed}/{mode}')
    threshold=float(t.iloc[0].threshold)
    if not 0<=threshold<=1:raise ValueError('Invalid threshold')
    return cache/mode/'predictions',threshold

def read_prediction(folder,name,threshold):
    with np.load(folder/(name+'_probability.npz'),allow_pickle=False) as z:
        p=z['probability'];t=z['target'].astype(bool)
    if p.shape!=t.shape or p.ndim!=2 or not np.isfinite(p).all() or p.min()<0 or p.max()>1:raise ValueError(f'Invalid probability: {name}')
    return p,t,p>threshold

def style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'axes.spines.top':True,'axes.spines.right':True,'xtick.direction':'in','ytick.direction':'in','font.size':10,'pdf.fonttype':42})
    return plt
