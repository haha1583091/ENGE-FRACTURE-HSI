from train_core import run_suite
if __name__=='__main__':
    run_suite('15_architecture_reference',[dict(name='Uploaded_feedback',variant='uploaded_feedback_noREU'),dict(name='Paper_equal',variant='paper_equal_noREU'),dict(name='Uploaded_adaptive',variant='uploaded_adaptive_noREU'),dict(name='V3_reference',variant='3sfnet_v3_noREU')],pilot=True)
