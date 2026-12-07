"""Paired source-group bootstrap, existing test predictions only, no tuning."""
from common import *

def main():
    c=config();verify_preparation(c)
    if not c.get('strict_source_groups'):print('[NOTE] conditional within-source test-group bootstrap, not unseen-source generalization',flush=True)
    root=Path(c['output_dir']);rows=get_split(c); groups={r['name']:r['group'] for r in rows if r['split']=='test'};gn=sorted(set(groups.values()));idx={g:i for i,g in enumerate(gn)}
    if len(gn)<2:raise ValueError('Need >=2 independent source groups')
    cache={};gt={};rng=np.random.default_rng(40);draw=rng.integers(len(gn),size=(20000,len(gn)));results=[]
    for ref in sorted((root/'05_module_ablation').glob('*/seed_*/model_reference.json')):
        alias=ref.parent;loc=Path(json.loads(ref.read_text())['cache_dir'])
        for mode in ('noTTA','TTA'):
            path=loc/mode/'per_image.csv'
            if not path.exists():continue
            rr=readcsv(path)
            if len(rr)!=len(groups) or {r['name'] for r in rr}!=set(groups):raise ValueError(f'Incomplete test rows: {path}')
            z=np.zeros((len(gn),4),np.int64);counts={}
            for r in rr:
                a=np.array([int(r[k]) for k in ('TP','FP','FN','TN')]);z[idx[groups[r['name']]]]+=a;counts[r['name']]=(int(a[0]+a[2]),int(a.sum()))
            if gt and counts!=gt:raise ValueError('Test label counts differ')
            gt=counts;cache[(alias.parent.name,alias.name,mode)]=z
    def f(a):return 2*a[...,0]/np.maximum(2*a[...,0]+a[...,1]+a[...,2],1)
    for (case,seed,mode),z in cache.items():
        if case=='A4' or ('A4',seed,mode) not in cache:continue
        a=cache['A4',seed,mode];d=f(a[draw].sum(1))-f(z[draw].sum(1));lo,hi=np.percentile(d,[2.5,97.5]);results.append(dict(seed=seed,mode=mode,comparison='A4-'+case,protocol='source_group_holdout' if c.get('strict_source_groups') else 'within_source_conditional',groups=len(gn),repeats=len(draw),delta_F1=float(f(a.sum(0))-f(z.sum(0))),CI95_low=float(lo),CI95_high=float(hi)))
    if not results:raise RuntimeError('No paired completed A4/ablation test results')
    writecsv(root/'13_group_bootstrap'/'paired_bootstrap.csv',results)
if __name__=='__main__':main()
