from train_core import run_suite
if __name__=='__main__':
    cases=[dict(name='Full'),dict(name='BCE_only',weights=[1.,0.,0.],edge_weight=0),dict(name='BCE_Dice',weights=[4/7,3/7,0.],edge_weight=0),dict(name='No_ES',edge_weight=0),dict(name='No_BCE',weights=[0.,.5,.5]),dict(name='No_Dice',weights=[4/7,0.,3/7]),dict(name='No_Tversky',weights=[4/7,3/7,0.]),dict(name='Edge5',kernel=5),dict(name='Edge7',kernel=7)]
    cases += [dict(name=f'Lambda_{x}',edge_weight=x) for x in [.1,.5,1.]]
    cases += [dict(name='Weight_BCE50',weights=[.5,.25,.25]),dict(name='Weight_BCE30',weights=[.3,.35,.35])]
    run_suite('06_loss_edge_tta',cases)
