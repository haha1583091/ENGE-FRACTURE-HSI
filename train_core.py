import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
from common import *
from original_3sfnet import *
import time, joblib, warnings, traceback, zipfile
from contextlib import nullcontext
from importlib.util import find_spec
from torch.utils.data import Dataset,DataLoader
from skimage.morphology import binary_dilation,disk

from collections import OrderedDict
from torch.utils.data import Sampler, BatchSampler
import shutil

# Validity is determined before band selection/PCA and preserved through augmentation.
def normalize(a, valid):
    a=np.nan_to_num(a,nan=0.,posinf=0.,neginf=0.)
    lo,hi=np.percentile(a[valid],[1,99]) if valid.any() else (0.,1.)
    a=np.clip((a-lo)/max(float(hi-lo),1e-8),0.,1.).astype(np.float32)
    a[~valid]=0
    return a

def augment_arrays(a,m,valid,v,rng):
    # Identical geometric transforms for image, label and validity. No mutation of cache.
    a=a.copy();m=m.copy();valid=valid.copy();v=v.copy()
    if rng.random()<.5:a=a[:,::-1];m=m[:,::-1];valid=valid[:,::-1];v=v[:,::-1]
    if rng.random()<.3:a=a[::-1];m=m[::-1];valid=valid[::-1];v=v[::-1]
    if rng.random()<.25:a=np.clip(a*rng.uniform(.95,1.05),0,1)
    if rng.random()<.2:a=np.clip(a+rng.normal(0,.005,a.shape).astype(np.float32),0,1)
    a[~valid]=0
    return a,m,valid,v

class CoreData(Dataset):
    def __init__(self,rows,c,bands,pca=None,train=False,seed=42):
        self.rows=rows;self.c=c;self.bands=list(bands);self.pca=pca;self.train=train;self.seed=seed;self.epoch=0
        self.repeat=c['epoch_repeat'] if train else 1
        self.cache=OrderedDict();self.used=0;self.limit=int(c['cache_mb']*1024**2)
        self.disk=Path(c['output_dir'])/'sample_cache_fp16';self.pca_hash=hashlib.sha256((Path(c['output_dir'])/'02_band_selection'/'PCA64.joblib').read_bytes()).hexdigest() if pca is not None else None
    def __len__(self):return len(self.rows)*self.repeat
    def get_base(self,i):
        r=self.rows[i];parent=r.get('base',r['name']);fp=None
        if parent in self.cache:self.cache.move_to_end(parent);return self.cache[parent][0]
        if self.c.get('disk_cache',False):
            try:sources=input_signatures(r)
            except Exception as e:raise DataIntegrityError(f'原图文件不可读: {parent}: {e}') from e
            key=hashlib.sha256(json.dumps([sources,self.bands,self.pca_hash,self.c['height'],self.c['width'],'virtual-original-fp16-v2'],sort_keys=True).encode()).hexdigest();fp=self.disk/(key+'.npz')
            if fp.exists():
                try:
                    with np.load(fp,allow_pickle=False) as z:item=tuple(z[k] for k in ('a','m','valid','v'))
                    a,m,valid,v=item;hw=(self.c['height'],self.c['width'])
                    if a.shape!=(*hw,len(self.bands)) or m.shape!=hw or valid.shape!=hw or v.shape!=(*hw,3) or not np.isfinite(a).all() or not np.isfinite(m).all() or not np.isin(m,[0,1]).all() or ((m>0)&~valid.astype(bool)).any():raise ValueError('invalid cache content')
                    return self.remember(parent,(a,m,valid.astype(bool),v))
                except (OSError,ValueError,KeyError,EOFError,zipfile.BadZipFile) as e:
                    print('[CACHE REBUILD]',fp,repr(e),flush=True)
        try:a,m=aligned(r,self.c)
        except Exception as e:raise DataIntegrityError(f'读取原图失败: {r["name"]}: {e}') from e
        raw_valid=spectrum_valid(a)
        if not raw_valid.any() or (m&~raw_valid).any():raise DataIntegrityError(f'原图存在无效光谱/正标签: {parent}; 请运行01检查原始数据')
        v=normalize(a[:,:,[217,136,54]],raw_valid)
        if self.pca is not None:
            a=self.pca.transform(np.nan_to_num(a,nan=0.,posinf=0.,neginf=0.).reshape(-1,272)).reshape(*m.shape,len(self.bands))
            norm_valid=raw_valid
        else:
            a=a[:,:,self.bands];norm_valid=raw_valid&spectrum_valid(a)
        # A selected spectrum can be zero after clipping without being an invalid raw pixel.
        # Preserve the raw validity and all original labels, never erase positives.
        a=normalize(a,norm_valid);a[~raw_valid]=0
        m=m.astype(np.float32);v=(v*255).astype(np.uint8)
        item=(a.astype(np.float16),m,raw_valid,v) if fp is not None else (a,m,raw_valid,v)
        if fp is not None:
            fp.parent.mkdir(parents=True,exist_ok=True);tmp=fp.with_suffix('.tmp.npz');np.savez(tmp,a=item[0],m=m,valid=raw_valid,v=v);os.replace(tmp,fp)
        return self.remember(parent,item)
    def remember(self,i,item):
        size=sum(x.nbytes for x in item)
        if size<=self.limit:
            while self.cache and self.used+size>self.limit:
                _,(_,n)=self.cache.popitem(last=False);self.used-=n
            self.cache[i]=(item,size);self.used+=size
        return item
    def __getitem__(self,key):
        j,occ=key if isinstance(key,tuple) else (key,0);i=j%len(self.rows);r=self.rows[i]
        a,m,valid,v=self.get_base(i);a=a.astype(np.float32,copy=False)
        variant=int(r.get('virtual_aug',0))
        if variant:
            if not self.train or r['split']!='train':raise DataIntegrityError('增强副本出现在非训练集')
            parent=r.get('base',r['name']);key=int.from_bytes(hashlib.sha256(parent.encode()).digest()[:4],'little')
            rng=np.random.default_rng(np.random.SeedSequence([self.c.get('augmentation_seed',42),key,variant]))
            a,m,valid,v=augment_arrays(a,m,valid,v,rng)
        if self.train:
            rng=np.random.default_rng(np.random.SeedSequence([self.seed,self.epoch,j,occ]))
            a,m,valid,v=augment_arrays(a,m,valid,v,rng)
        return torch.from_numpy(a.transpose(2,0,1)[None].copy()),torch.from_numpy(m.copy()),r['name'],v.copy()

class EpochSampler(Sampler):
    def __init__(self,dataset,seed,fraction):self.ds=dataset;self.seed=seed;self.fraction=fraction;self.epoch=0
    def __len__(self):return len(self.ds)
    def set_epoch(self,e):self.epoch=e;self.ds.epoch=e
    def __iter__(self):
        n=len(self.ds);g=torch.Generator().manual_seed(self.seed+1009*self.epoch);k=round(n*self.fraction)
        weights=torch.ones(n,dtype=torch.double)
        ids=torch.cat((torch.multinomial(weights,k,replacement=False,generator=g),torch.multinomial(weights,n-k,replacement=True,generator=g)))
        ids=ids[torch.randperm(n,generator=g)].tolist()
        return iter((j,occ) for occ,j in enumerate(ids))

class SafeBatchSampler(BatchSampler):
    def __iter__(self):
        pending=None
        for batch in super().__iter__():
            if pending is None:pending=batch;continue
            if len(batch)==1:
                if len(pending)==2:yield pending+batch
                else:yield pending[:-1];yield pending[-1:]+batch
                pending=None
            else:yield pending;pending=batch
        if pending is not None:yield pending
    def __len__(self):
        n=len(self.sampler);b=self.batch_size
        return (n+b-1)//b - int(b==2 and n>2 and n%b==1)

def make_3sf(bands,mssa=True,srm=True,edge=True):
    return V3NoREU(bands,mssa,srm,edge)


class UNet2D(nn.Module):
    def __init__(self,bands):
        super().__init__();self.enc=nn.ModuleList();self.dec=nn.ModuleList();ch=bands
        for o in [16,32,64,128]:self.enc.append(self.block(ch,o));ch=o
        for o in [64,32,16]:self.dec.append(self.block(ch+o,o));ch=o
        self.head=nn.Conv2d(16,1,1)
    @staticmethod
    def block(i,o):return nn.Sequential(nn.Conv2d(i,o,3,padding=1,bias=False),nn.BatchNorm2d(o),nn.ReLU(),nn.Conv2d(o,o,3,padding=1,bias=False),nn.BatchNorm2d(o),nn.ReLU())
    def forward(self,x):
        x=x[:,0];sk=[]
        for i,e in enumerate(self.enc):
            x=e(x);sk.append(x)
            if i<3:x=F.max_pool2d(x,2)
        for d,s in zip(self.dec,reversed(sk[:-1])):x=d(torch.cat([F.interpolate(x,size=s.shape[-2:],mode='bilinear',align_corners=False),s],1))
        return self.head(x),None

class UNet3D(nn.Module):
    def __init__(self,bands):
        super().__init__();self.enc=nn.ModuleList();self.dec=nn.ModuleList();ch=1
        for o in [4,8,16]:self.enc.append(self.block(ch,o));ch=o
        for o in [8,4]:self.dec.append(self.block(ch+o,o));ch=o
        self.head=nn.Conv2d(4*bands,1,1)
    @staticmethod
    def block(i,o):return nn.Sequential(nn.Conv3d(i,o,3,padding=1,bias=False),nn.BatchNorm3d(o),nn.ReLU(),nn.Conv3d(o,o,3,padding=1,bias=False),nn.BatchNorm3d(o),nn.ReLU())
    def forward(self,x):
        sk=[]
        for i,e in enumerate(self.enc):
            x=e(x);sk.append(x)
            if i<2:x=F.max_pool3d(x,(1,2,2))
        for d,s in zip(self.dec,reversed(sk[:-1])):x=d(torch.cat([F.interpolate(x,size=s.shape[-3:],mode='trilinear',align_corners=False),s],1))
        b,c,z,h,w=x.shape;return self.head(x.reshape(b,c*z,h,w)),None

class DeepLab(nn.Module):
    def __init__(self,bands):
        super().__init__();from torchvision.models import resnet50
        from torchvision.models.segmentation.deeplabv3 import ASPP
        self.backbone=resnet50(weights=None,replace_stride_with_dilation=[False,True,True]);self.backbone.conv1=nn.Conv2d(bands,64,7,stride=2,padding=3,bias=False);self.backbone.fc=nn.Identity();self.aspp=ASPP(2048,[6,12,18],out_channels=128);self.low=nn.Sequential(nn.Conv2d(256,48,1,bias=False),nn.BatchNorm2d(48),nn.ReLU());self.head=nn.Sequential(nn.Conv2d(176,64,3,padding=1,bias=False),nn.BatchNorm2d(64),nn.ReLU(),nn.Conv2d(64,1,1))
    def forward(self,x):
        x=x[:,0];size=x.shape[-2:];b=self.backbone;z=b.maxpool(b.relu(b.bn1(b.conv1(x))));l=b.layer1(z);z=b.layer4(b.layer3(b.layer2(l)));z=self.aspp(z);z=F.interpolate(z,size=l.shape[-2:],mode='bilinear',align_corners=False);return F.interpolate(self.head(torch.cat([z,self.low(l)],1)),size=size,mode='bilinear',align_corners=False),None

class SegFormer(nn.Module):
    def __init__(self,bands):
        super().__init__();from transformers import SegformerConfig,SegformerForSemanticSegmentation
        self.net=SegformerForSemanticSegmentation(SegformerConfig(num_channels=bands,num_labels=1,hidden_sizes=[32,64,160,256],depths=[2,2,2,2],num_attention_heads=[1,2,5,8],decoder_hidden_size=256))
    def forward(self,x):return F.interpolate(self.net(pixel_values=x[:,0]).logits,size=x.shape[-2:],mode='bilinear',align_corners=False),None

def build(case,n):
    name=case.get('arch','3SFNet')
    if name=='3SFNet':
        cls={'paper_equal_noREU':Paper3SFNet,'uploaded_adaptive_noREU':UploadedAdaptive3SFNet,'3sfnet_v3_noREU':V3NoREU,'uploaded_feedback_noREU':UploadedFeedback3SFNet}[case.get('variant','paper_equal_noREU')]
        return cls(n,case.get('mssa',True),case.get('srm',True),case.get('edge',True))
    return {'UNet2D':UNet2D,'UNet3D':UNet3D,'DeepLabV3Plus':DeepLab,'SegFormerB0':SegFormer}[name](n)

class Criterion(nn.Module):
    def __init__(self,case):
        super().__init__();self.seg=SegLossFromLogits(*case.get('weights',[.4,.3,.3]));self.edge=EdgeLossFromLogits();self.lam=case.get('edge_weight',.25) if case.get('edge',True) and case.get('arch','3SFNet')=='3SFNet' else 0.;self.kernel=case.get('kernel',3)
    def forward(self,p,m):
        # Same sample-wise objective for every network and ablation.
        z=torch.stack([self.seg(p[0][i:i+1],m[i:i+1]) for i in range(len(m))]).mean()
        if self.lam:
            gt=generate_edge_target(m,self.kernel)
            z=z+self.lam*torch.stack([self.edge(p[1][i:i+1],gt[i:i+1]) for i in range(len(m))]).mean()
        return z


def pred(model,x,tta=False):
    o=model(x)
    if not tta:return o
    a=model(x.flip(-1));b=model(x.flip(-2));return (o[0]+a[0].flip(-1)+b[0].flip(-2))/3, None if o[1] is None else (o[1]+a[1].flip(-1)+b[1].flip(-2))/3

def boundary_f1(p,t):
    from skimage.morphology import binary_erosion
    pe=p^binary_erosion(p);te=t^binary_erosion(t)
    if not pe.any() and not te.any():return 1.
    pp=(pe&binary_dilation(te,disk(1))).sum()/max(pe.sum(),1);rr=(te&binary_dilation(pe,disk(1))).sum()/max(te.sum(),1);return 2*pp*rr/max(pp+rr,1e-10)

def histogram_metrics(pos,neg):
    tp=np.cumsum(pos[::-1]);fp=np.cumsum(neg[::-1]);rec=tp/max(int(pos.sum()),1);pre=tp/np.maximum(tp+fp,1)
    ap=float(np.sum(np.diff(np.r_[0.,rec])*pre))
    return ap,pre,rec

def evaluate(model,loader,criterion,device,threshold=None,tta=False,save=None,bins=4096,details=False,prob=False):
    model.eval();ths=np.arange(5,96,2,dtype=np.int64)/100.0 if threshold is None else np.array([threshold]);tot=np.zeros((len(ths),4),dtype=np.int64);loss=0.;n=0;rows=[]
    pos=np.zeros(bins,np.int64);neg=pos.copy();fixed=np.zeros(4,np.int64)
    if save:save.mkdir(parents=True,exist_ok=True)
    with torch.no_grad():
        for x,m,names,vis in loader:
            x=x.to(device,non_blocking=True);m=m.to(device,non_blocking=True);o=pred(model,x,tta);loss+=criterion(o,m).item()*len(x);n+=len(x);a=o[0].sigmoid().cpu().numpy()[:,0];b=m.cpu().numpy()>0.5
            if not np.isfinite(a).all():raise RuntimeError('Nonfinite prediction')
            q=np.minimum((a*bins).astype(np.int64),bins-1);pos+=np.bincount(q[b],minlength=bins);neg+=np.bincount(q[~b],minlength=bins)
            # Exact threshold counts from sorted foreground/background values.
            ap1=np.sort(a[b]);an1=np.sort(a[~b]);tp=len(ap1)-np.searchsorted(ap1,ths,side='right');fp=len(an1)-np.searchsorted(an1,ths,side='right');tot+=np.stack([tp,fp,len(ap1)-tp,len(an1)-fp],axis=1)
            fixed+=stats(a>.5,b)
            if threshold is not None and details:
                for p,t,name,v in zip(a,b,names,vis.numpy()):
                    q=p>threshold;rows.append(dict(name=name,BoundaryF1=boundary_f1(q,t),**metrics(stats(q,t))))
                    if save:
                        overlay=v.copy();overlay[q&t]=[0,255,0];overlay[q&~t]=[255,0,0];overlay[~q&t]=[255,255,0]
                        for suffix,im in [('VIS',v),('GT',t.astype('uint8')*255),('PRED',q.astype('uint8')*255),('PROB',(p*255).astype('uint8')),('OVERLAY',overlay)]:Image.fromarray(im).save(save/(name+'_'+suffix+'.png'))
                        if prob:np.savez_compressed(save/(name+'_probability.npz'),probability=p.astype(np.float32),target=t)
    if not n or not pos.sum():raise ValueError('Empty evaluation set or no foreground')
    j=max(range(len(ths)),key=lambda j:(metrics(tot[j])['F1'],-abs(ths[j]-.5)))
    d=metrics(tot[j]);ap,pre,rec=histogram_metrics(pos,neg);d.update(loss=loss/n,threshold=float(ths[j]),AP=ap,F1_at_05=metrics(fixed)['F1'],Precision_at_05=metrics(fixed)['Precision'],Recall_at_05=metrics(fixed)['Recall'])
    if rows:d['BoundaryF1_mean']=float(np.mean([r['BoundaryF1'] for r in rows]))
    curve=[dict(threshold=(bins-i-1)/bins,Precision=float(p),Recall=float(r)) for i,(p,r) in enumerate(zip(pre,rec))] if details else []
    return d,rows,curve

def profile(model,x,device,c,tta):
    model.eval();x=x[:1].to(device);sync=lambda:torch.cuda.synchronize() if device.type=='cuda' else None
    with torch.no_grad():
        for _ in range(3):pred(model,x,tta)
        sync()
        if device.type=='cuda':torch.cuda.reset_peak_memory_stats()
        times=[]
        for _ in range(c['profile_repeats']):
            sync();start=time.perf_counter();pred(model,x,tta);sync();times.append((time.perf_counter()-start)*1000)
        peak=torch.cuda.max_memory_allocated()/1024**2 if device.type=='cuda' else None
    # fvcore counts MAC as one FLOP; unsupported operators are recorded rather than hidden.
    class Main(nn.Module):
        def __init__(self,m):super().__init__();self.m=m
        def forward(self,x):
            o=self.m(x);return o[0] if o[1] is None else (o[0],o[1])
    try:
        from fvcore.nn import FlopCountAnalysis
        f=FlopCountAnalysis(Main(model),x);f.unsupported_ops_warnings(False);f.uncalled_modules_warnings(False);flops=float(f.total())/1e9;unsupported=str(dict(f.unsupported_ops()))
    except Exception as e:flops=None;unsupported=str(e)
    return dict(inference_precision='FP32_TF32_allowed' if device.type=='cuda' and torch.backends.cudnn.allow_tf32 else 'FP32',Params_M=sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6,GFLOPs_MAC1_single=flops,GFLOPs_MAC1_TTA_est=None if flops is None else flops*(3 if tta else 1),unsupported_ops=unsupported,Inference_ms=float(np.mean(times)),FPS=1000/float(np.mean(times)),Peak_GPU_MiB=peak,TTA=tta)

# V2: canonical cache; identical effective configurations share one model per seed.
RUNTIME_KEYS={'suite_only_cases','only_cases','evaluate_test','save_predictions','save_probability_npz','profile_repeats','cache_mb','train_seeds','progress_every'}

def atomic_json(path,obj):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp');dump(tmp,obj);os.replace(tmp,path)
def atomic_csv(path,rows):
    if not rows:return
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp');writecsv(tmp,rows);os.replace(tmp,path)
def atomic_checkpoint(path,obj):
    tmp=path.with_suffix('.tmp');torch.save(obj,tmp);os.replace(tmp,path)
def load_checkpoint(path,device='cpu'):
    try:return torch.load(path,map_location=device,weights_only=True)
    except TypeError:return torch.load(path,map_location=device)

def effective(case):
    arch=case.get('arch','3SFNet');edge=bool(case.get('edge',True)) if arch=='3SFNet' else False
    d=dict(variant=case.get('variant','paper_equal_noREU'),arch=arch,mssa=bool(case.get('mssa',True)),srm=bool(case.get('srm',True)),edge=edge,edge_weight=float(case.get('edge_weight',.25)) if edge else 0.,weights=[float(v) for v in case.get('weights',[.4,.3,.3])],kernel=int(case.get('kernel',3)))
    # A3 retains inactive head as in original paper; no claim of independent EAM benefit.
    if d['edge_weight']==0:d['kernel']=3
    return d

def seed_all(seed,c):
    random.seed(seed);np.random.seed(seed%(2**32));torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    strict=bool(c['strict_determinism'])
    torch.backends.cudnn.deterministic=strict
    torch.backends.cudnn.benchmark=bool(c.get('cudnn_benchmark',True)) and not strict
    torch.use_deterministic_algorithms(strict)
    tf32=bool(c.get('allow_tf32',True)) and not strict
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32=tf32
        torch.backends.cudnn.allow_tf32=tf32

def amp_type(c,device):
    if device.type!='cuda' or not c.get('amp',True):return None
    choice=c.get('amp_dtype','auto')
    if choice=='auto':return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if choice=='bf16':
        if not torch.cuda.is_bf16_supported():raise RuntimeError('BF16 unsupported; use auto or fp16')
        return torch.bfloat16
    if choice=='fp16':return torch.float16
    raise ValueError('amp_dtype must be auto, bf16 or fp16')

def autocast_for(dtype):
    return torch.autocast(device_type='cuda',dtype=dtype) if dtype is not None else nullcontext()

def make_scaler(dtype):
    enabled=dtype==torch.float16
    if hasattr(torch,'amp') and hasattr(torch.amp,'GradScaler'):
        try:return torch.amp.GradScaler('cuda',enabled=enabled)
        except TypeError:pass
    return torch.cuda.amp.GradScaler(enabled=enabled)

def float_outputs(o):
    return tuple(x.float() if x is not None else None for x in o)

def fingerprint(c,case,bands,seed):
    protocol={k:v for k,v in c.items() if k not in RUNTIME_KEYS}
    h=hashlib.sha256(json.dumps([effective(case),bands,case.get('band')=='PCA64',seed,protocol,str(torch.__version__),str(torch.version.cuda),str(amp_type(c,torch.device('cuda' if torch.cuda.is_available() else 'cpu'))),torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'],sort_keys=True).encode())
    h.update((Path(c['output_dir'])/'01_data'/'split.csv').read_bytes())
    audit=Path(c['output_dir'])/'01_data'/'audit.json'
    if audit.exists():h.update(audit.read_bytes())
    for name in ('train_core.py','original_3sfnet.py','common.py','bands.py'):
        h.update((ROOT/name).read_bytes())
    if case.get('band')=='PCA64':h.update((Path(c['output_dir'])/'02_band_selection'/'PCA64.joblib').read_bytes())
    return h.hexdigest()

def loaders_for(c,case,bands,seed,with_test):
    rows=get_split(c);pca=joblib.load(Path(c['output_dir'])/'02_band_selection'/'PCA64.joblib') if case.get('band')=='PCA64' else None
    splits=['train','val']+(['test'] if with_test else [])
    ds={s:CoreData([r for r in rows if r['split']==s],c,bands,pca,s=='train',seed) for s in splits}
    sampler=EpochSampler(ds['train'],seed,c['unique_fraction']);dev=torch.cuda.is_available()
    # workers=0 required: dataset epoch and cache stay in one process.
    if c['workers']!=0:raise ValueError('V2 reproducible sampler requires workers=0')
    if c['batch_size']<2 or len(ds['train'])<2:raise ValueError('Training requires batch_size>=2 and at least two instances')
    loaders={s:DataLoader(d,num_workers=0,pin_memory=dev,generator=torch.Generator().manual_seed(seed),**({'batch_sampler':SafeBatchSampler(sampler,c['batch_size'],False)} if s=='train' else {'batch_size':1})) for s,d in ds.items()}
    if not len(loaders['train']):raise ValueError('Empty training loader')
    return loaders,sampler

def preflight(model,criterion,device,c,n):
    model.train();x=torch.rand(2,1,n,c['height'],c['width'],device=device);m=torch.zeros(2,c['height'],c['width'],device=device);m[:,c['height']//2,:]=1
    dtype=amp_type(c,device)
    with autocast_for(dtype):o=model(x)
    o=float_outputs(o);assert o[0].shape==(2,1,c['height'],c['width']);loss=criterion(o,m)
    if not torch.isfinite(loss):raise RuntimeError('Preflight loss is nonfinite')
    loss.backward();model.eval()
    with torch.no_grad():
        y=pred(model,x[:1],True)[0]
        assert y.shape==(1,1,c['height'],c['width']) and torch.isfinite(y).all().item()
    print('[PREFLIGHT OK]',flush=True)

def run_case(c,case,bands,category,seed,pilot=False):
    if c['model_variant'] not in ('paper_equal_noREU','uploaded_adaptive_noREU','3sfnet_v3_noREU','uploaded_feedback_noREU'):raise ValueError('Unknown variant')
    if c['checkpoint_metric'] not in ('AP','F1'):raise ValueError('checkpoint_metric must be AP or F1')
    seed_all(seed,c);dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu');sig=fingerprint(c,case,bands,seed)
    out=Path(c['output_dir'])/'model_cache'/sig;out.mkdir(parents=True,exist_ok=True)
    alias=Path(c['output_dir'])/category/case['name']/f'seed_{seed}';alias.mkdir(parents=True,exist_ok=True)
    reference=alias/'model_reference.json'
    if reference.exists() and json.loads(reference.read_text())['signature']!=sig:raise RuntimeError(f'Case configuration changed: {alias}; use a new V2 output directory')
    atomic_json(reference,dict(signature=sig,cache_dir=str(out.resolve()),best_checkpoint=str((out/'best.pth').resolve()),predictions_dir=str(out.resolve())))
    atomic_json(alias/'settings.json',dict(case=case,effective=effective(case),bands=bands,seed=seed,config=c,signature=sig,torch_version=str(torch.__version__),cuda_version=str(torch.version.cuda),device=torch.cuda.get_device_name(0) if dev.type=='cuda' else 'CPU'))
    evaluate_test=bool(c['evaluate_test']) and not pilot
    best_path=out/'best.pth';last_path=out/'last.pth';trained=out/'training_complete.json';done=out/'complete.json';bins=c['ap_bins']
    if done.exists() and evaluate_test and (out/'test_summary.csv').is_file():
        rr=readcsv(out/'test_summary.csv')
        if len(rr)==2 and (all(r.get('GFLOPs_MAC1_single') for r in rr) or find_spec('fvcore') is None) and (not c['save_predictions'] or all((out/k/'predictions').is_dir() for k in ('TTA','noTTA'))) and (not (c['save_predictions'] and c['save_probability_npz']) or all(any((out/k/'predictions').glob('*_probability.npz')) for k in ('TTA','noTTA'))):
            print('[REUSE completed]',case['name'],seed,flush=True);return publish(alias,out,case,seed,rr)
    if trained.exists() and not evaluate_test and (out/'validation_summary.csv').exists():
        print('[REUSE trained]',case['name'],seed,flush=True);return publish(alias,out,case,seed,[])
    loaders,sampler=loaders_for(c,case,bands,seed,evaluate_test)
    if not trained.exists() and not last_path.exists():
        # SegFormer must pass actual input shape/backprop before costly training. Rebuild to reset BN/RNG.
        if case.get('arch')=='SegFormerB0':
            try:preflight(build(case,len(bands)).to(dev),Criterion(case),dev,c,len(bands))
            except Exception as e:raise RuntimeError('SegFormer preflight failed; check transformers/torchvision compatibility and full traceback') from e
            seed_all(seed,c)
    model=build(case,len(bands)).to(dev);criterion=Criterion(case);dtype=amp_type(c,dev);scaler=make_scaler(dtype)
    print('[FAST]',case['name'],'device',dev,'AMP',dtype,'TF32',torch.backends.cudnn.allow_tf32 if dev.type=='cuda' else False,'batches/epoch',len(loaders['train']),'cache MiB per split',c['cache_mb'],flush=True)
    if not trained.exists():
        opt=torch.optim.AdamW(model.parameters(),lr=c['lr'],weight_decay=c['weight_decay']);sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=.5,patience=c['scheduler_patience']);best=-1.;stale=0;logs=[];start=1
        if last_path.exists():
            ck=load_checkpoint(last_path,dev)
            if ck['signature']!=sig:raise RuntimeError('Resume signature mismatch')
            model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);sched.load_state_dict(ck['scheduler']);scaler.load_state_dict(ck['scaler']);best=ck['best'];stale=ck['stale'];logs=ck['logs'];start=ck['epoch']+1
            # best checkpoint is committed with last checkpoint; recover after interrupted best write.
            if ck['best_epoch']==ck['epoch']:atomic_checkpoint(best_path,dict(model=ck['model'],epoch=ck['epoch'],signature=sig))
            atomic_csv(out/'training_log.csv',logs)
            print('[RESUME]',case['name'],seed,start,flush=True)
        elif best_path.exists():raise RuntimeError('Unverified best checkpoint without last checkpoint; preserved')
        for epoch in range(start,c['epochs']+1):
            if epoch>c['min_epochs'] and stale>=c['patience']:break
            tick=time.perf_counter();seed_all(seed+100003*epoch,c);sampler.set_epoch(epoch);model.train();counts=torch.zeros(4,dtype=torch.int64,device=dev);loss=torch.zeros((),device=dev);n=0;lr=opt.param_groups[0]['lr'];skipped=0
            total=len(loaders['train']);every=max(1,int(c.get('progress_every',20)))
            for step,(x,m,_,_) in enumerate(loaders['train'],1):
                x=x.to(dev,non_blocking=True);m=m.to(dev,non_blocking=True);opt.zero_grad(set_to_none=True)
                with autocast_for(dtype):o=model(x)
                # BCE/Dice/Tversky reductions in FP32, including edge loss.
                o=float_outputs(o);l=criterion(o,m)
                if not torch.isfinite(l):raise RuntimeError('Nonfinite loss')
                scaler.scale(l).backward();scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=not scaler.is_enabled())
                old_scale=scaler.get_scale();scaler.step(opt);scaler.update()
                if scaler.is_enabled() and scaler.get_scale()<old_scale:skipped+=1
                with torch.no_grad():
                    loss+=l.detach()*len(x);n+=len(x);p=o[0].detach()[:,0]>0;t=m>.5
                    counts+=torch.stack(((p&t).sum(),(p&~t).sum(),(~p&t).sum(),(~p&~t).sum()))
                if step==1 or step%every==0 or step==total:
                    elapsed=time.perf_counter()-tick;print(f'[{case["name"]}] epoch {epoch}/{c["epochs"]} batch {step}/{total} loss={l.item():.5f} elapsed={elapsed:.1f}s',flush=True)
            train_seconds=time.perf_counter()-tick;vt=time.perf_counter()
            val,_,_=evaluate(model,loaders['val'],criterion,dev,bins=bins);val_seconds=time.perf_counter()-vt;score=val[c['checkpoint_metric']];sched.step(score);tr=metrics(counts.cpu().numpy());tr['loss']=loss.item()/n;tr['threshold']=.5
            logs.append(dict(epoch=epoch,lr=lr,next_lr=opt.param_groups[0]['lr'],train_instances=n,optimizer_steps=total-skipped,amp_skipped_steps=skipped,train_seconds=train_seconds,val_seconds=val_seconds,epoch_seconds=time.perf_counter()-tick,selection_score=score,**{'train_'+k:v for k,v in tr.items()},**{'val_'+k:v for k,v in val.items()}))
            improved=score>best
            if improved:best=score;stale=0;best_epoch=epoch
            else:stale+=1;best_epoch=max(logs,key=lambda r:r['selection_score'])['epoch']
            atomic_checkpoint(last_path,dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),scaler=scaler.state_dict(),epoch=epoch,best=best,stale=stale,best_epoch=best_epoch,logs=logs,signature=sig))
            if improved:atomic_checkpoint(best_path,dict(model=model.state_dict(),epoch=epoch,signature=sig))
            atomic_csv(out/'training_log.csv',logs)
            print(case['name'],seed,epoch,'trainF1',round(tr['F1'],4),'valF1',round(val['F1'],4),'valAP',round(val['AP'],4),'lr',lr,flush=True)
        if not best_path.exists():raise RuntimeError('No best checkpoint')
        atomic_json(trained,dict(signature=sig,checkpoint_metric=c['checkpoint_metric'],best_epoch=best_epoch if 'best_epoch' in locals() else ck['best_epoch']))
    ck=load_checkpoint(best_path,dev)
    if ck['signature']!=sig:raise RuntimeError('Best checkpoint signature mismatch')
    model.load_state_dict(ck['model']);results=[];valid_rows=[]
    for tta in [False,True]:
        name='TTA' if tta else 'noTTA';val,_,curve=evaluate(model,loaders['val'],criterion,dev,tta=tta,bins=bins,details=True);atomic_csv(out/name/'validation_pr.csv',curve)
        # Calibrate threshold only after best checkpoint fixed; full PR is also reported.
        valid_rows.append(dict(best_epoch=ck['epoch'],TTA=tta,**val))
        if evaluate_test:
            sample=next(iter(loaders['test']))[0]
            test,per,curve=evaluate(model,loaders['test'],criterion,dev,val['threshold'],tta,out/name/'predictions' if c['save_predictions'] else None,bins=bins,details=True,prob=c['save_probability_npz'])
            atomic_csv(out/name/'per_image.csv',per);atomic_csv(out/name/'test_pr.csv',curve)
            row=dict(best_epoch=ck['epoch'],**test,TTA=tta,band_scheme=case.get('band',c['default_band']),evaluation_protocol='source_group_holdout' if c.get('strict_source_groups') else 'within_source_strip_holdout')
            atomic_csv(out/name/'segmentation_summary.csv',[row])
            try:row.update(profile(model,sample,dev,c,tta))
            except Exception as e:
                print('[PROFILE WARNING]',repr(e),flush=True);row.update(Params_M=sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6,GFLOPs_MAC1_single=None,GFLOPs_MAC1_TTA_est=None,unsupported_ops=repr(e),Inference_ms=None,FPS=None,Peak_GPU_MiB=None)
            results.append(row);atomic_csv(out/'test_summary.csv',results)
    atomic_csv(out/'validation_summary.csv',valid_rows)
    if evaluate_test:atomic_json(done,dict(signature=sig,profiling_complete=all(r.get('GFLOPs_MAC1_single') is not None for r in results)))
    return publish(alias,out,case,seed,results)

def publish(alias,out,case,seed,results):
    for name in ('training_log.csv','training_complete.json','validation_summary.csv','complete.json'):
        if (out/name).exists():shutil.copy2(out/name,alias/name)
    rows=[dict(r,case=case['name'],seed=seed,band_scheme=case.get('band',r.get('band_scheme'))) for r in results]
    if rows:atomic_csv(alias/'test_summary.csv',rows)
    return rows

def run_suite(category,cases,external=False,pilot=False):
    from bands import make_bands
    c=config();root=Path(c['output_dir'])/category;root.mkdir(parents=True,exist_ok=True)
    if pilot and c['evaluate_test']:print('[PILOT] test disabled regardless of config',flush=True)
    verify_preparation(c)
    chosen=c['only_cases'] if category in ('00_pilot','05_module_ablation') else c.get('suite_only_cases',{}).get(category,[])
    cases=[case for case in cases if not chosen or case['name'] in chosen]
    if not cases:raise ValueError('No selected cases; check only_cases')
    requested={case.get('band',c['default_band']) for case in cases}
    selection={}
    if requested-{'Historical64'}:selection.update(make_bands(c,external and bool(requested&{'PCA64','SPA64','mRMR64','Gate64'})))
    if 'Historical64' in requested:
        from bands import historical_bands,historical_band_path
        selection['Historical64']=historical_bands(c)
        dump(Path(c['output_dir'])/'historical_bands.json',dict(bands=selection['Historical64'],source=str(historical_band_path(c)),provenance='historical; training-only provenance unverified'))
    summary=root/'summary.csv';vs=root/'validation_summary.csv';allrows=readcsv(summary) if summary.exists() else [];vals=readcsv(vs) if vs.exists() else [];failures=[]
    for case in cases:
        case=dict(case,band=case.get('band',c['default_band']),variant=case.get('variant',c['model_variant']))
        for seed in c['train_seeds']:
            try:
                result=run_case(c,case,selection[case.get('band',c['default_band'])],category,seed,pilot)
                alias=root/case['name']/f'seed_{seed}'
                if (alias/'validation_summary.csv').exists():
                    vals=[r for r in vals if not(r['case']==case['name'] and int(r['seed'])==seed)]+[dict(r,case=case['name'],seed=seed) for r in readcsv(alias/'validation_summary.csv')];atomic_csv(vs,vals)
                if result:
                    allrows=[r for r in allrows if not(r['case']==case['name'] and int(r['seed'])==seed)]+result;atomic_csv(summary,allrows)
            except Exception as e:
                failures.append(dict(case=case['name'],seed=seed,error=repr(e),traceback=traceback.format_exc()));atomic_json(root/'failures.json',failures);print('[CASE FAILED]',case['name'],seed,repr(e),flush=True)
                if isinstance(e,DataIntegrityError):raise
            finally:
                if torch.cuda.is_available():torch.cuda.empty_cache()
    atomic_json(root/'failures.json',failures)
    if allrows:
        import pandas as pd
        df=pd.DataFrame(allrows);cols=['Precision','Recall','F1','IoU_fracture','mIoU','AP','Inference_ms','FPS','Params_M','GFLOPs_MAC1_single','Peak_GPU_MiB','BoundaryF1_mean'];df[cols]=df[cols].apply(pd.to_numeric,errors='coerce');df['TTA']=df['TTA'].map(lambda x:str(x).lower()=='true');df.groupby(['case','TTA'])[cols].agg(['mean','std']).to_csv(root/'mean_std.csv',encoding='utf-8-sig')
    if failures:raise RuntimeError(f'{len(failures)} failures; see {root / "failures.json"}')
