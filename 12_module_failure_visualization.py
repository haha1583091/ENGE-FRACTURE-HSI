"""Plot all strips in preselected positive/negative groups using saved probabilities."""
from audit_common import *

DEFAULT_GROUPS=['REFLECTANCE_ZK002_50.55-58.15_0008','425.80-432.40','148.90-155.70','54.50-61.20']
CASES=['A4','A1','No_MSSA','No_SRM']

def main():
    p=args_config(__doc__);p.add_argument('--groups',nargs='+',default=[]);p.add_argument('--all',action='store_true');p.add_argument('--modes',nargs='+',choices=['noTTA','TTA'],default=['noTTA','TTA']);p.add_argument('--seed',default='seed_42');args=p.parse_args();c,root,out=setup(args,'12_module_failure_visualization');s=split(root,c);s=s[s.split=='test'];d=read_per_image(root/'09_fracture_comprehensive_analysis'/'per_image.csv');verify_names(d,split(root,c));d=d[d.seed==args.seed];groups=sorted(s.group.unique());selected=[]
    for query in args.groups if args.groups and not args.all else groups:
        matches=[g for g in groups if query==g] or [g for g in groups if query in g]
        if len(matches)!=1:raise ValueError(f'Group selector {query!r} matches {matches}; supply exact ID')
        if matches[0] not in selected:selected.append(matches[0])
    s=s[s.group.isin(selected)];plt=style();rows=[]
    for mode in args.modes:
        refs={k:prediction_ref(root,k,args.seed,mode) for k in CASES}
        for r in s.itertuples(index=False):
            folder,th=refs['A4'];vis=np.asarray(Image.open(folder/(r.name+'_VIS.png')).convert('RGB'));gt=None;panels=[]
            for k,(folder,th) in refs.items():
                prob,t,pred=read_prediction(folder,r.name,th)
                if gt is None:gt=t
                elif not np.array_equal(gt,t):raise ValueError(f'GT disagreement: {r.name}')
                if vis.shape[:2]!=t.shape:raise ValueError('VIS/GT shape mismatch')
                cc=counts(pred,t);expected=d[(d.case==k)&(d['mode']==mode)&(d.name==r.name)]
                if len(expected)!=1 or not np.array_equal(cc,expected[['TP','FP','FN','TN']].iloc[0].to_numpy()):raise ValueError(f'Prediction/09 count mismatch: {k}/{r.name}')
                overlay=vis.copy();overlay[pred&t]=[0,255,0];overlay[pred&~t]=[255,0,0];overlay[~pred&t]=[255,255,0];panels.append((k,overlay,prob,pred,th,cc));rows.append(dict(name=r.name,group=r.group,case=k,mode=mode,seed=args.seed,threshold=th,F1=float(f1(cc)),**dict(zip(['TP','FP','FN','TN'],map(int,cc)))))
            # One row per model, native aspect ratio for wide strips.
            fig,axs=plt.subplots(6,1,figsize=(13,6.1),layout='constrained');axs[0].imshow(vis);axs[0].set_title('VIS',loc='left');axs[1].imshow(gt,cmap='gray',vmin=0,vmax=1);axs[1].set_title('GT',loc='left')
            for ax,(k,im,prob,pred,th,cc) in zip(axs[2:],panels):ax.imshow(im);ax.set_title(f'{k}: F1={100*f1(cc):.2f}% | FP={cc[1]} | FN={cc[2]} | threshold={th:.2f}',loc='left')
            for ax in axs:ax.axis('off')
            fig.suptitle(f'{r.name} | {mode} | Green: TP   Red: FP   Yellow: FN',fontsize=11);dest=out/mode/r.group;dest.mkdir(parents=True,exist_ok=True);fig.savefig(dest/(r.name+'_overlay.png'),dpi=600);plt.close(fig)
            fig,axs=plt.subplots(4,1,figsize=(13,4.5),layout='constrained')
            for ax,(k,im,prob,pred,th,cc) in zip(axs,panels):h=ax.imshow(prob,cmap='viridis',vmin=0,vmax=1);ax.set_title(k,loc='left');ax.axis('off')
            fig.colorbar(h,ax=axs.tolist(),label='Fracture probability',shrink=.75);fig.savefig(dest/(r.name+'_probability.png'),dpi=600);plt.close(fig);print('[12]',mode,r.name,flush=True)
    save(rows,out/'visualized_samples.csv');print('[12 DONE]',out)
if __name__=='__main__':main()
