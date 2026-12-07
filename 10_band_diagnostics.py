"""Train-only spectral screening diagnostics; no network training or test data access."""
from common import *
from bands import make_bands, BOUNDS, historical_bands

def main():
    c=config();verify_preparation(c);root=Path(c['output_dir']);selected=make_bands(c,external=True);selected['Historical64']=historical_bands(c)
    with np.load(root/'02_band_selection'/'training_statistics.npz') as z:corr=z['corr']
    out=root/'10_band_diagnostics';rows=[];detail=[]
    for name in ('Historical64','Full272','Random64','SPA64','mRMR64','Gate64','DBBS64','DBBS32'):
        ids=np.asarray(selected[name]);counts=np.histogram(ids,bins=BOUNDS)[0];p=counts/counts.sum();p=p[p>0];r=np.abs(corr[np.ix_(ids,ids)]);v=r[np.triu_indices(len(ids),1)];rows.append(dict(method=name,bands=len(ids),partition_coverage=float((counts>0).mean()),partition_entropy=float(-(p*np.log(p)).sum()/np.log(len(counts))),max_gap_band_index=int(np.diff(np.sort(ids)).max()),mean_abs_train_correlation=float(v.mean())))
        detail.extend(dict(method=name,partition=i+1,start_index=a,end_exclusive=b,selected_count=int(n)) for i,(a,b,n) in enumerate(zip(BOUNDS[:-1],BOUNDS[1:],counts)))
    writecsv(out/'summary.csv',rows);writecsv(out/'partition_counts.csv',detail);print('[DONE]',out)
if __name__=='__main__':main()
