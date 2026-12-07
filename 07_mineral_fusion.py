from common import *
from skimage import morphology,measure

def read_mask(p):
    with Image.open(p) as im: a=np.asarray(im.convert('L'))
    return a>(0 if a.max()<=1 else 127)

def read_map(p):
    import spectral
    a=np.asarray(spectral.open_image(str(path_in(p))).load(),dtype=np.float32)
    if a.ndim!=3 or a.shape[-1]!=1:raise ValueError(f'Expected single-band map: {p}')
    return a[...,0]

def clean(a,th,valid):
    b=morphology.remove_small_objects((a>th)&valid,min_size=10);b=morphology.binary_closing(b,morphology.disk(1))&valid;l=measure.label(b,connectivity=2);out=np.zeros_like(b)
    for p in measure.regionprops(l):
        ar=p.major_axis_length/p.minor_axis_length if p.minor_axis_length>1e-6 else p.major_axis_length
        if p.major_axis_length>=10 and ar>=2 and p.area>=10:out[l==p.label]=True
    return morphology.remove_small_objects(out,min_size=10)

def main():
    c=config();out=Path(c['output_dir'])/'07_mineral_fusion';out.mkdir(parents=True,exist_ok=True);manifest=path_in(c['mineral_manifest'])
    if not manifest.exists():raise FileNotFoundError('Fill mineral_manifest.csv using independent filled-fracture labels and three aligned maps')
    rows=readcsv(manifest);data=[];groups={}
    for r in rows:
        s=r['split'];g=r['group']
        if s not in ['val','test'] or not g:raise ValueError('Require val/test and nonempty group')
        if g in groups and groups[g]!=s:raise ValueError('Mineral source leakage')
        groups[g]=s;a=np.stack([read_map(r[k]) for k in ['calcite','chlorite','sericite']]);t=read_mask(path_in(r['mask']));v=read_mask(path_in(r['valid_mask'])) if r.get('valid_mask') else np.ones_like(t)
        if a.shape[1:]!=t.shape or v.shape!=t.shape or not np.isfinite(a[:,v]).all():raise ValueError(f'Alignment or finite-value error: {r["name"]}')
        if not v.any() or (t&~v).any():raise ValueError('Invalid ROI/label')
        a[:,~v]=0;data.append((r,a,t,v))
    val=[x for x in data if x[0]['split']=='val'];test=[x for x in data if x[0]['split']=='test']
    if not val or not test or not any(t.any() for _,a,t,v in val) or not any(t.any() for _,a,t,v in test):raise ValueError('Need positive labelled validation and independent test groups')
    # Fit robust map scales solely on validation ROI; freeze for test.
    scales=[]
    for k in range(3):
        vals=np.concatenate([a[k,v] for _,a,t,v in val]);lo,hi=np.percentile(vals,[1,99]);scales.append([float(lo),float(hi)])
    scales=np.array(scales);norm=lambda a:np.clip((a-scales[:,0,None,None])/np.maximum(scales[:,1,None,None]-scales[:,0,None,None],1e-8),0,1)
    def response(a,mode,w):
        if mode=='raw':return a.mean(0)
        z=norm(a);return z.max(0) if mode=='max' else np.einsum('i,ihw->hw',w,z)
    def choose(mode,weights,thresholds):
        best=None
        for w in weights:
            vals=[(response(a,mode,w),t,v) for _,a,t,v in val]
            for th in thresholds:
                s=sum((stats(clean(a,th,v)[v],t[v]) for a,t,v in vals),np.zeros(4,dtype=np.int64));f=metrics(s)['F1']
                if best is None or f>best[0]:best=(f,w,float(th))
        return best
    eq=[1/3]*3;grid=[[i/10,j/10,(10-i-j)/10] for i in range(11) for j in range(11-i)];rawvals=np.concatenate([a.mean(0)[v] for _,a,t,v in val]);rawth=np.unique(np.percentile(rawvals,np.linspace(0,99.9,30)));ths=np.linspace(.05,.95,19)
    methods=[('Original_equal_mean_calibrated','raw',*choose('raw',[None],rawth)[1:]),('Normalized_equal','weighted',*choose('weighted',[eq],ths)[1:]),('Normalized_max','max',*choose('max',[None],ths)[1:]),('Optimized_weights','weighted',*choose('weighted',grid,ths)[1:])]
    dump(out/'parameters.json',dict(scales=scales.tolist(),methods=methods));summary=[]
    for name,mode,w,th in methods:
        folder=out/name;folder.mkdir(exist_ok=True);per=[];s=np.zeros(4,dtype=np.int64)
        for r,a,t,v in test:
            q=clean(response(a,mode,w),th,v);ss=stats(q[v],t[v]);s+=ss;sk=morphology.skeletonize(q);tsk=morphology.skeletonize(t);per.append(dict(name=r['name'],area_error_px=int(q.sum())-int(t.sum()),skeleton_count_error_px=int(sk.sum())-int(tsk.sum()),**metrics(ss)));Image.fromarray(q.astype('uint8')*255).save(folder/(r['name']+'_pred.png'))
        writecsv(folder/'per_image.csv',per);summary.append(dict(method=name,weights=str(w),threshold=th,**metrics(s)))
    writecsv(out/'summary.csv',summary);print(summary)
if __name__=='__main__':main()
