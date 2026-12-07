from common import *
from sklearn.decomposition import PCA
from sklearn.metrics import mutual_info_score
from sklearn.preprocessing import KBinsDiscretizer
import joblib
BOUNDS=[0,23,45,68,90,113,135,158,180,192,203,215,226,238,249,261,272]
WEIGHTS=np.array([.35,.25,.25,.15])

def prepare(c):
    out=Path(c['output_dir'])/'02_band_selection';out.mkdir(parents=True,exist_ok=True)
    rows=[r for r in get_split(c) if r['split']=='train' and base_name(r['name'])==r['name']];rng=np.random.default_rng(c['split_seed']);mom=np.zeros((2,3,272));samples=[];ys=[]
    for r in rows:
        a,m=aligned(r,c)
        valid=spectrum_valid(a)
        if (m&~valid).any():raise DataIntegrityError(f'Invalid labelled pixels: {r["name"]}')
        if (m&valid).sum()<10 or (~m&valid).sum()<10:continue # original DBBS eligibility
        for k,mask in enumerate([~m&valid,m&valid]):
            x=a[mask].astype(np.float64);mom[k,0]+=len(x);mom[k,1]+=x.sum(0);mom[k,2]+=(x*x).sum(0)
            ids=rng.choice(len(x),min(c['selection_pixels_per_class_per_image'],len(x)),replace=False);samples.append(x[ids].astype(np.float32));ys.extend([k]*len(ids))
    if not samples:raise ValueError('No eligible training images')
    n=mom[:,0];mu=mom[:,1]/n;v=np.maximum(mom[:,2]/n-mu**2,0);gap=abs(mu[1]-mu[0]);total=n.sum(0);mean=mom[:,1].sum(0)/total;sd=np.sqrt(np.maximum(mom[:,2].sum(0)/total-mean**2,0));pool=np.sqrt(((n-1)*v).sum(0)/np.maximum(total-2,1)+1e-8)
    raw=np.stack([gap**2/(v.sum(0)+1e-8),gap/(sd+1e-8)*np.sqrt(n.prod(0)/total**2),gap/(pool+1e-8),gap]);norm=(raw-raw.min(1,keepdims=True))/(np.ptp(raw,axis=1,keepdims=True)+1e-8)
    X=np.concatenate(samples);y=np.asarray(ys);corr=np.nan_to_num(np.corrcoef(X,rowvar=False));np.savez_compressed(out/'training_statistics.npz',raw=raw,norm=norm,corr=corr,X=X,y=y);writecsv(out/'scores.csv',[dict(band=i,Fisher=raw[0,i],PB=raw[1,i],CohenD=raw[2,i],MeanGap=raw[3,i],DBBS=(WEIGHTS@norm)[i]) for i in range(272)])
    return raw,norm,corr,X,y

def select(score,corr,k=64,partition=True,redundancy=True):
    groups=[(a,b,k//16) for a,b in zip(BOUNDS[:-1],BOUNDS[1:])] if partition else [(0,272,k)];selected=[];fallback=0
    for a,b,q in groups:
        ranked=sorted(range(a,b),key=lambda i:(-score[i],i));s=[]
        for i in ranked:
            if not redundancy or all(abs(corr[i,j])<=.85 for j in s):s.append(i)
            if len(s)==q:break
        if len(s)<q:
            extra=[i for i in ranked if i not in s][:q-len(s)];fallback+=len(extra);s.extend(extra)
        selected+=s
    return sorted(selected),fallback

def spa(X,k):
    # Successive projections: centered raw spectral columns, max residual norm.
    R=X.astype(np.float64)-X.mean(0);G=R.T@R;chosen=[]
    for _ in range(k):
        d=np.diag(G).copy();d[chosen]=-np.inf;j=int(np.argmax(d));chosen.append(j);v=G[:,j].copy();G-=np.outer(v,v)/max(G[j,j],1e-12);G=(G+G.T)/2
    return sorted(chosen)

def mrmr(X,y,k):
    # Explicit discrete mutual-information difference criterion, 8 quantile bins.
    ids=np.random.default_rng(40).choice(len(y),min(20000,len(y)),replace=False);z=KBinsDiscretizer(n_bins=8,encode='ordinal',strategy='quantile',subsample=None).fit_transform(X[ids]).astype(int);yy=y[ids]
    rel=np.array([mutual_info_score(yy,z[:,i]) for i in range(272)]);sumred=np.zeros(272);s=[]
    for t in range(k):
        score=rel-sumred/max(t,1);score[s]=-np.inf;j=int(np.argmax(score));s.append(j);sumred+=np.array([mutual_info_score(z[:,j],z[:,i]) for i in range(272)])
    return sorted(s)

def attention(X,y,k,seed):
    # Supervised global spectral gate baseline, trained on training pixels only.
    import torch
    from torch import nn
    torch.manual_seed(seed);rng=np.random.default_rng(seed);ids=rng.choice(len(y),min(100000,len(y)),replace=False);x=X[ids];x=(x-x.mean(0))/(x.std(0)+1e-6);x=torch.tensor(x,dtype=torch.float32);t=torch.tensor(y[ids],dtype=torch.float32)
    gate=nn.Parameter(torch.zeros(272));net=nn.Sequential(nn.Linear(272,64),nn.ReLU(),nn.Linear(64,1));opt=torch.optim.Adam([gate,*net.parameters()],lr=.002)
    for _ in range(10):
        for ii in torch.randperm(len(t)).split(512):
            g=gate.sigmoid();p=net(x[ii]*g).flatten();loss=nn.functional.binary_cross_entropy_with_logits(p,t[ii])+.01*g.mean();opt.zero_grad();loss.backward();opt.step()
    return sorted(torch.topk(gate.detach(),k).indices.tolist())

def _make_bands(c,external=False):
    out=Path(c['output_dir'])/'02_band_selection';p=out/'training_statistics.npz';fingerprint=hashlib.sha256((Path(c['output_dir'])/'01_data'/'split.csv').read_bytes()+(Path(c['output_dir'])/'01_data'/'audit.json').read_bytes()+Path(__file__).read_bytes()+str(c['selection_pixels_per_class_per_image']).encode()+str(c['split_seed']).encode()).hexdigest();fp=out/'stats_fingerprint.json'
    if p.exists() and fp.exists() and json.loads(fp.read_text())['fingerprint']==fingerprint:
        with np.load(p) as z:raw,norm,corr,X,y=[z[k] for k in ('raw','norm','corr','X','y')]
    else:raw,norm,corr,X,y=prepare(c);dump(fp,dict(fingerprint=fingerprint))
    selections={};fallback={};score=WEIGHTS@norm
    def add(name,s,k=64,part=True,red=True):selections[name],fallback[name]=select(s,corr,k,part,red)
    add('DBBS64',score);add('DBBS32',score,32);add('Global64',score,part=False,red=False);add('Partition64',score,red=False);add('GlobalCorrelation64',score,part=False,red=True)
    for i,n in enumerate(['Fisher','PB','CohenD','MeanGap']):
        add(n+'64',norm[i]);w=WEIGHTS.copy();w[i]=0;add('No_'+n,w@norm/w.sum())
    selections['Full272']=list(range(272));selections['Random64']=sorted(np.random.default_rng(c['split_seed']).choice(272,64,replace=False).tolist())
    if external:
        selections['SPA64']=spa(X,64);selections['mRMR64']=mrmr(X,y,64);selections['Gate64']=attention(X,y,64,c['split_seed']);pca=PCA(n_components=64,random_state=c['split_seed']).fit(X);joblib.dump(pca,out/'PCA64.joblib');selections['PCA64']=list(range(64))
    dump(out/'fallback_counts.json',fallback);return selections


def historical_band_path(c):
    p=Path(c['old_bands_txt'])
    if p.is_file():return p
    p=path_in(c['historical_band_fallback'])
    print('[Historical64] original TXT missing; using bundled recorded indices:',p,flush=True)
    return p

def historical_bands(c):
    p=historical_band_path(c);lines=p.read_text(encoding='utf-8-sig').splitlines()
    for i,line in enumerate(lines):
        if line.strip().lower().startswith('0-based indices'):
            ids=[int(t.strip()) for t in next(x for x in lines[i+1:] if x.strip()).split(',') if t.strip()]
            if len(ids)!=64 or len(set(ids))!=64 or not all(0<=j<272 for j in ids):raise ValueError('Historical64 invalid')
            return ids
    raise ValueError('Historical64: missing 0-based indices')

def make_bands(c,external=False):
    out=Path(c['output_dir'])/'02_band_selection';out.mkdir(parents=True,exist_ok=True)
    lock=out/'bands_lock.json'; pca=out/'PCA64.joblib'
    fp=hashlib.sha256((Path(c['output_dir'])/'01_data'/'split.csv').read_bytes()+(Path(c['output_dir'])/'01_data'/'audit.json').read_bytes()+Path(__file__).read_bytes()+str(c['selection_pixels_per_class_per_image']).encode()+str(c['split_seed']).encode()).hexdigest()
    old=json.loads(lock.read_text()) if lock.exists() else None
    if old and old['fingerprint']!=fp:raise RuntimeError('Band lock fingerprint changed; use new output directory')
    selected=old['bands'] if old else {}
    if not selected or (external and not all(k in selected for k in ('SPA64','mRMR64','Gate64','PCA64'))):
        new=_make_bands(c,external)
        if any(new.get(k)!=v for k,v in selected.items()):raise RuntimeError('Recomputed bands differ from lock')
        selected.update(new)
        if c.get('require_expected_dbbs') and selected['DBBS64']!=c['expected_dbbs64']:
            dump(out/'dbbs_mismatch.json',dict(expected=c['expected_dbbs64'],actual=selected['DBBS64']))
            raise RuntimeError('Recomputed DBBS64 differs from V1 audit. Inspect dbbs_mismatch.json; do not silently change bands.')
        dump(lock,dict(fingerprint=fp,bands=selected,pca_sha256=hashlib.sha256(pca.read_bytes()).hexdigest() if pca.exists() else None))
    if c.get('require_expected_dbbs') and selected['DBBS64']!=c['expected_dbbs64']:raise RuntimeError('DBBS64 differs from expected indices')
    if 'PCA64' in selected and (not pca.exists() or hashlib.sha256(pca.read_bytes()).hexdigest()!=json.loads(lock.read_text())['pca_sha256']):raise RuntimeError('PCA lock mismatch')
    dump(out/'bands.json',selected);return selected
