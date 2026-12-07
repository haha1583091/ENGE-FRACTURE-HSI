from train_core import run_suite
CASES=[dict(name='A0',mssa=False,srm=False,edge=False),dict(name='A1',srm=False,edge=False),dict(name='A2',edge=False),dict(name='A3',edge_weight=0),dict(name='A4'),dict(name='No_MSSA',mssa=False),dict(name='No_SRM',srm=False),dict(name='No_EAM_ES',edge=False)]
if __name__=='__main__':run_suite('05_module_ablation',sorted(CASES,key=lambda x: 0 if x['name']=='A4' else 1))
