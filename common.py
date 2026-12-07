from pathlib import Path
import csv, json, random, re, hashlib
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parent

class DataIntegrityError(ValueError):
    pass

def spectrum_valid(a):
    return np.isfinite(a).all(axis=2) & np.any(a != 0, axis=2)

def file_signature(path):
    p=Path(path); st=p.stat()
    return [str(p.resolve()),st.st_size,st.st_mtime_ns]

def input_signatures(row):
    import spectral
    hp=Path(row["hdr"]); sp=spectral.open_image(str(hp))
    return [file_signature(hp),file_signature(row["mask"]),file_signature(sp.filename)]


def config():
    c=json.loads((ROOT/'config.json').read_text(encoding='utf-8-sig'))
    if Path(c['output_dir']).name in ('ENGEO_revision_results','ENGEO_revision_results_V2','ENGEO_revision_results_V2_Fast','ENGEO_revision_results_Adaptive_NoREU_Fast','ENGEO_revision_results_Strip_NoREU_Fast','ENGEO_revision_results_Strip_NoREU_Fast_V2'):raise ValueError('Use the new Strip_NoREU_Fast_V2 output directory')
    return c

def dump(path,obj):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')

def readcsv(path):
    with open(path,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def writecsv(path,rows):
    if not rows:return
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def path_in(p):
    p=Path(p);return p if p.is_absolute() else ROOT/p

def read_mask(p):
    with Image.open(p) as im: a=np.asarray(im.convert('RGB'))
    return a.max(2)>127

def load_cube(p):
    import spectral
    a=np.asarray(spectral.open_image(str(p)).open_memmap(interleave='bip'),dtype=np.float32)
    if a.ndim!=3 or a.shape[-1]!=272:raise ValueError(f'Invalid cube: {p} {a.shape}')
    return a

def aligned(r,c):
    a=load_cube(r['hdr']);m=read_mask(r['mask'])
    if a.shape[:2]!=m.shape and a.shape[:2]==m.T.shape:a=a.transpose(1,0,2)
    if a.shape[:2]!=m.shape:raise ValueError(f'Mask/cube mismatch: {r["name"]}')
    if m.shape==(c['width'],c['height']):a=a.transpose(1,0,2);m=m.T
    if m.shape!=(c['height'],c['width']):raise ValueError(f'Unexpected shape: {r["name"]} {m.shape}; configure actual dimensions')
    return a,m

def stats(pred,target):
    p=np.asarray(pred,dtype=bool);t=np.asarray(target,dtype=bool)
    return np.array([(p&t).sum(),(p&~t).sum(),(~p&t).sum(),(~p&~t).sum()],dtype=np.int64)

def metrics(s):
    tp,fp,fn,tn=map(int,s); div=lambda a,b:a/b if b else 0.
    p=div(tp,tp+fp);r=div(tp,tp+fn);i=div(tp,tp+fp+fn);b=div(tn,tn+fp+fn)
    return dict(TP=tp,FP=fp,FN=fn,TN=tn,Precision=p,Recall=r,F1=div(2*p*r,p+r),IoU_fracture=i,IoU_background=b,mIoU=(i+b)/2,Accuracy=div(tp+tn,tp+fp+fn+tn))

def base_name(n):return re.sub(r'_aug\d+$','',n,flags=re.I)

def fresh_strip_mapping(names,seed):
    names=sorted(names)
    if len(names)<3:raise ValueError('Need at least 3 originals')
    random.Random(int(seed)).shuffle(names)
    nv=max(1,round(.15*len(names)));nt=max(1,round(.15*len(names)))
    return {n:('val' if i<nv else 'test' if i<nv+nt else 'train') for i,n in enumerate(names)}

def validate_split(rows):
    bases={}; names=set(); originals=set()
    for r in rows:
        n=r['name']; b=base_name(n); s=r['split']
        if n in names or s not in ('train','val','test') or (b in bases and bases[b]!=s):raise ValueError(f'Strip leakage or duplicate: {n}')
        if s!='train' and n!=b:raise ValueError(f'Augmentation outside training: {n}')
        names.add(n);bases[b]=s
        if n==b: originals.add(b)
    if originals!=set(bases):raise ValueError('Missing originals')
    if any('virtual_aug' in r for r in rows):
        lookup={r['name']:r for r in rows if r['name']==base_name(r['name'])}
        for r in rows:
            b=base_name(r['name']);parent=lookup[b];j=int(r['virtual_aug'])
            if r.get('base')!=b or j<0 or r['name']!=(b if j==0 else f'{b}_aug{j}') or any(r[k]!=parent[k] for k in ('hdr','mask','split','group','foreground','pixels','components')):
                raise DataIntegrityError(f'虚拟增强清单不一致: {r["name"]}')

def get_split(c):
    p=Path(c['output_dir'])/'01_data'/'split.csv'
    if not p.exists():raise FileNotFoundError('Run 01_prepare_data.py first')
    rows=readcsv(p);validate_split(rows)
    if c.get("strict_source_groups"):
        groups={}
        for r in rows:
            g=r["group"];s=r["split"]
            if not g or (g in groups and groups[g]!=s):raise DataIntegrityError(f"Source leakage: {g}")
            groups[g]=s
    return rows


def verify_preparation(c):
    root=Path(c['output_dir'])/'01_data'; ap=root/'audit.json'; sp=root/'split.csv'
    if not ap.is_file() or not sp.is_file():
        raise DataIntegrityError('请先运行01_prepare_data.py，完成全部原图审核。')
    a=json.loads(ap.read_text(encoding='utf-8'))
    errors_path=root/'audit_errors.json'
    if errors_path.exists() and json.loads(errors_path.read_text(encoding='utf-8')):raise DataIntegrityError('最近一次原图审核存在错误，请查看 audit_errors.json。')
    if a.get('split_policy')!='fresh_strip_70_15_15' or a.get('split_seed')!=c['split_seed']:raise DataIntegrityError('划分协议或种子变化，请使用新目录。')
    if a.get('augmentation_mode')!=c.get('augmentation_mode') or a.get('split_sha256')!=hashlib.sha256(sp.read_bytes()).hexdigest():
        raise DataIntegrityError('审核记录与当前清单不一致，请重新运行01。')
    if a.get('audit_errors')!=0:raise DataIntegrityError('原图审核未通过。')
    rows=get_split(c)
    originals=[r for r in rows if base_name(r['name'])==r['name']]
    current=[p.stem for p in Path(c['hdr_dir']).glob('*.hdr')]
    if {r['name']:r['split'] for r in originals}!=fresh_strip_mapping(current,c['split_seed']):raise DataIntegrityError('原始文件列表或划分已变化，请检查并使用新目录。')
    if len(originals)!=len(a['input_signatures']):raise DataIntegrityError('原图审核数量不一致。')
    counts={k:sum(r['split']==k for r in rows) for k in ('train','val','test')}
    if counts!=c['expected_split_counts']:raise DataIntegrityError(f'清单数量不一致: {counts}')
    if any(Path(r['hdr']).parent.resolve()!=Path(c['hdr_dir']).resolve() or Path(r['mask']).parent.resolve()!=Path(c['mask_dir']).resolve() for r in originals):raise DataIntegrityError('原图路径与config不一致。')
    for r in originals:
        for expected in a['input_signatures'][r['name']]:
            if file_signature(expected[0])!=expected:raise DataIntegrityError(f'数据文件发生变化: {expected[0]}；请重新运行01，并使用新结果目录。')
    print('[DATA PREFLIGHT PASS]',len(originals),'originals;',len(rows),'virtual/evaluation entries',flush=True)
