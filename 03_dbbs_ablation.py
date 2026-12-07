from train_core import run_suite
if __name__=='__main__':
    run_suite('03_dbbs_ablation',[dict(name=n,band=n) for n in ['Fisher64','PB64','CohenD64','MeanGap64','No_Fisher','No_PB','No_CohenD','No_MeanGap','Global64','Partition64','GlobalCorrelation64','DBBS64']])
