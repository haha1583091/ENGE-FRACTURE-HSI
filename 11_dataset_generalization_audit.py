"""Read original 272-band data one strip at a time; descriptive split audit."""
from audit_common import *
from scipy.ndimage import distance_transform_edt, label
from scipy.stats import wasserstein_distance
from skimage.morphology import skeletonize


def features(a,m,name,seed=40):
    valid=np.isfinite(a).all(2)&np.any(a!=0,axis=2)
    if not valid.any():raise ValueError(f'No valid pixels: {name}')
    rng=np.random.default_rng(seed)
    fg=a[valid&m];bg=a[valid&~m];x=a[valid]
    sk=skeletonize(m); w=2*distance_transform_edt(m)[sk]
    lab,n=label(m,structure=np.ones((3,3)));sizes=np.bincount(lab.ravel())[1:]
    # Orientation: component PCA, length-weighted axial direction (0 horizontal).
    angles=[];weights=[]
    for i in range(1,n+1):
        yx=np.argwhere(lab==i)
        if len(yx)<5:continue
        ev,vec=np.linalg.eigh(np.cov(yx.T));v=vec[:,-1]
        if ev[-1]<=0 or ev[-1]/max(ev[0],1e-8)<2:continue
        angles.append(np.arctan2(v[0],v[1]));weights.append(len(yx))
    z=np.average(np.exp(2j*np.array(angles)),weights=weights) if weights else complex(np.nan,np.nan)
    brightness=np.zeros(m.shape,np.float32);brightness[valid]=x.mean(1)
    bgmask=valid&~m
    dx=np.abs(np.diff(brightness,axis=1))[bgmask[:,1:]&bgmask[:,:-1]];dy=np.abs(np.diff(brightness,axis=0))[bgmask[1:]&bgmask[:-1]]
    d=dict(valid_fraction=valid.mean(),invalid_gt=int((m&~valid).sum()),foreground_fraction=m.mean(),components=n,skeleton_pixels=int(sk.sum()),width_mean=float(w.mean()) if len(w) else np.nan,width_median=float(np.median(w)) if len(w) else np.nan,width_le2=float((w<=2).mean()) if len(w) else np.nan,width_gt10=float((w>10).mean()) if len(w) else np.nan,component_area_median=float(np.median(sizes)) if n else np.nan,orientation_cos2=z.real,orientation_sin2=z.imag,orientation_coherence=abs(z),background_gradient_x=float(dx.mean()) if len(dx) else np.nan,background_gradient_y=float(dy.mean()) if len(dy) else np.nan,brightness_mean=float(brightness[valid].mean()),brightness_std=float(brightness[valid].std()))
    # Equal cap per class per strip; descriptive diagonal Gaussian distances, not full multivariate JM.
    sample=lambda q:q[rng.choice(len(q),min(500,len(q)),replace=False)] if len(q) else q
    f,b=sample(fg),sample(bg)
    fm=f.mean(0) if len(f) else np.full(272,np.nan);bm=b.mean(0) if len(b) else np.full(272,np.nan)
    if len(f)>1 and len(b)>1:
        vf=f.var(0)+1e-10;vb=b.var(0)+1e-10
        fisher=(fm-bm)**2/(vf+vb); bh=(fm-bm)**2/(4*(vf+vb))+.5*np.log((vf+vb)/(2*np.sqrt(vf*vb)));jm=2*(-np.expm1(-np.maximum(bh,0)))
        d.update(fisher_mean=float(fisher.mean()),fisher_median=float(np.median(fisher)),jm_univariate_mean=float(jm.mean()),foreground_background_mean_gap=float(np.mean(bm-fm)))
    else:d.update(fisher_mean=np.nan,fisher_median=np.nan,jm_univariate_mean=np.nan,foreground_background_mean_gap=np.nan)
    spectra=dict(mean=x.mean(0),std=x.std(0),fg_mean=fm,bg_mean=bm)
    return d,spectra


def main():
    p=args_config(__doc__);args=p.parse_args();c,root,out=setup(args,'11_dataset_generalization_audit');s=split(root,c);rows=[];bands=[]
    for i,r in enumerate(s.itertuples(index=False),1):
        a,m=aligned(r,c);d,sp=features(a,m,r.name,40+i);keys=dict(name=r.name,group=r.group,split=r.split)
        rows.append(dict(**keys,**d));bands.extend(dict(**keys,band=j,**{k:float(v[j]) for k,v in sp.items()}) for j in range(272))
        if i%20==0 or i==len(s):print(f'[11] {i}/{len(s)}',flush=True)
    d=pd.DataFrame(rows);b=pd.DataFrame(bands);save(d,out/'per_image_features.csv');save(b,out/'per_image_spectral.csv')
    # Equal weighting of source groups, not individual pixels or crop counts.
    cols=d.select_dtypes(include='number').columns.tolist();g=d.groupby(['split','group'])[cols].mean().reset_index();save(g,out/'group_features.csv')
    summary=[];dist=[]
    for f in cols:
        for sp,t in g.groupby('split'):
            x=t[f].dropna();summary.append(dict(feature=f,split=sp,n_groups=len(x),mean=x.mean(),sd=x.std(),median=x.median(),q25=x.quantile(.25),q75=x.quantile(.75)))
        for u,v in [('train','val'),('train','test'),('val','test')]:
            x=g.loc[g.split==u,f].dropna();y=g.loc[g.split==v,f].dropna();scale=np.sqrt((x.var()+y.var())/2)
            dist.append(dict(feature=f,reference=u,comparison=v,n_reference=len(x),n_comparison=len(y),mean_difference=y.mean()-x.mean(),standardized_mean_difference=(y.mean()-x.mean())/scale if scale>0 else np.nan,wasserstein=wasserstein_distance(x,y) if len(x) and len(y) else np.nan))
    save(summary,out/'split_feature_summary.csv');save(dist,out/'split_feature_distances.csv')
    gs=b.groupby(['split','group','band'])[['mean','std','fg_mean','bg_mean']].mean().reset_index();sb=gs.groupby(['split','band'])[['mean','std','fg_mean','bg_mean']].mean().reset_index();save(sb,out/'split_spectral_summary.csv')
    # Spectral distance to training group centroid (descriptive, not a trained classifier).
    wide=gs.pivot(index=['split','group'],columns='band',values='mean');center=wide.loc['train'].mean(axis=0).to_numpy();arr=wide.to_numpy();den=np.linalg.norm(arr,axis=1)*np.linalg.norm(center);cos=np.divide(arr@center,den,out=np.full(len(arr),np.nan),where=den>0)
    sd=wide.index.to_frame(index=False);sd['spectral_angle_deg']=np.degrees(np.arccos(np.clip(cos,-1,1)));sd['spectral_rmse_to_train']=np.sqrt(np.mean((arr-center)**2,axis=1));save(sd,out/'group_spectral_distance.csv')
    # Join test group descriptors to already exported error counts; no test-driven training.
    pp=root/'09_fracture_comprehensive_analysis'/'per_image.csv'
    if pp.exists():
        pred=read_per_image(pp);verify_names(pred,s);agg=pred.groupby(['case','seed','mode','group'],as_index=False)[['TP','FP','FN','TN']].sum();agg['F1']=f1(agg[['TP','FP','FN','TN']].to_numpy());agg['FPR']=agg.FP/(agg.FP+agg.TN).replace(0,np.nan)
        merged=agg.merge(g[g.split=='test'],on='group',validate='many_to_one').merge(sd[sd.split=='test'].drop(columns='split'),on='group',validate='many_to_one');save(merged,out/'test_group_features_and_errors.csv')
    plt=style();fig,ax=plt.subplots(figsize=(8,4));
    for k,t in sb.groupby('split'):ax.plot(t.band,t['mean'],label=k)
    ax.set(xlabel='Original band index (0-based)',ylabel='Mean input reflectance / data value');ax.legend();fig.tight_layout();fig.savefig(out/'split_spectra.png',dpi=600);plt.close(fig)
    fs=['brightness_mean','background_gradient_x','foreground_fraction','width_median','fisher_mean','jm_univariate_mean'];fig,axs=plt.subplots(2,3,figsize=(10,6))
    for ax,f in zip(axs.flat,fs):
        xx=[g.loc[g.split==k,f].dropna().to_numpy() for k in ['train','val','test']];ax.boxplot(xx);ax.set_xticks([1,2,3],['Train','Val','Test']);ax.set_title(f.replace('_',' '))
    fig.tight_layout();fig.savefig(out/'split_features.png',dpi=600);plt.close(fig);print('[11 DONE]',out)
if __name__=='__main__':main()
