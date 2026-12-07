from train_core import run_suite
if __name__=='__main__':
    run_suite('00_pilot',[dict(name='A4'),dict(name='A1',srm=False,edge=False),dict(name='No_MSSA',mssa=False),dict(name='No_SRM',srm=False)],pilot=True)
