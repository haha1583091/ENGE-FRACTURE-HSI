"""Realistic decimal names, legacy invalid aug5, virtual augmentation, raw label audit and cache regression."""
import tempfile,sys,types,runpy
from pathlib import Path
import numpy as np
from PIL import Image
import common, train_core as t
from bands import historical_bands,make_bands
import torch
from collections import Counter
torch.set_num_threads(1)
root=Path(tempfile.mkdtemp(prefix='strip_v2_test_'));h=root/'hdr';m=root/'mask';ah=root/'AUG';h.mkdir();m.mkdir();ah.mkdir();old=[];arrays={};opened=[]
for i,s in enumerate(('train',)*8+('val',)*2+('test',)*2):
    base=f'REFLECTANCE_ZK001_216.50-223.30_{33+i:04d}_crop1';old.append(dict(name=base+('.hdr' if i==1 else ''),split=s,group=f'g{i}'))
    if s=='train':old.extend(dict(name=base+f'_aug{j}',split=s,group=f'g{i}') for j in range(1,6))
    p=h/(base+'.hdr');p.write_text('mock');p.with_suffix('.raw').write_bytes(b'mock');a=np.random.default_rng(i).random((8,12,272),dtype=np.float32)
    a[0,0]=0 # true invalid background
    a[2,3,:64]=0 # true positive with selected bands zero, but remaining bands valid
    arrays[str(p)]=a
    y=np.zeros((8,12),np.uint8);y[2:5,3:7]=255;Image.fromarray(y).save(m/(base+'_falsecolor.png'))
    bad=ah/(base+'_aug5.hdr');bad.write_text('legacy sparse zero-padded file; must never read');bad.with_suffix('.raw').write_bytes(b'mock');arrays[str(bad)]=np.zeros_like(a)
(root/'bands.txt').write_text('0-based indices\n'+','.join(map(str,range(64))))
class Mock:
    def __init__(self,p):self.p=p;self.filename=str(Path(p).with_suffix('.raw'));opened.append(p)
    def open_memmap(self,interleave):return arrays[self.p]
sys.modules['spectral']=types.SimpleNamespace(open_image=lambda p:Mock(p))
c=dict(common.config(),output_dir=str(root/'results'),hdr_dir=str(h),mask_dir=str(m),aug_hdr_dir=str(ah),old_bands_txt=str(root/'bands.txt'),height=8,width=12,expected_pairs_per_base=6,expected_original_counts=dict(train=8,val=2,test=2),expected_split_counts=dict(train=48,val=2,test=2),disk_cache=True,cache_mb=8,epochs=1,min_epochs=1,patience=1,batch_size=4,profile_repeats=1,ap_bins=64,only_cases=[],selection_pixels_per_class_per_image=100,default_band='Historical64',evaluate_test=True)
common.config=lambda:c;t.config=lambda:c
runpy.run_path(str(common.ROOT/'01_prepare_data.py'),run_name='__main__');runpy.run_path(str(common.ROOT/'01_prepare_data.py'),run_name='__main__')
common.verify_preparation(c)
rows=common.get_split(c);assert len(rows)==52 and len({r['group'] for r in rows})==12
assert historical_bands(c)==list(range(64));tr=[r for r in rows if r['split']=='train'];assert len({r['hdr'] for r in tr})==8
D=t.CoreData(tr,c,list(range(64)),train=True);D.epoch=1
for i in range(6):
    x,y,_,_=D[i];assert torch.isfinite(x).all() and y.sum()==12;assert torch.equal(x,D[i][0]);assert (x==0).all(1).any()
assert len(D.cache)==1 and len(list((root/'results'/'sample_cache_fp16').glob('*.npz')))==1
# Regression: corrupted cache is rebuilt; all 272 real channels remain available.
fp=next((root/'results'/'sample_cache_fp16').glob('*.npz'));fp.write_bytes(b'corrupt');D2=t.CoreData(tr,c,list(range(64)),train=True);assert torch.isfinite(D2[5][0]).all()
for ids in [list(range(272)),list(range(150,214)),list(range(32))]:
    d=t.CoreData(tr,c,ids,train=True);x,y,_,_=d[5];assert x.shape==(1,len(ids),8,12) and x[:, -1].abs().sum()>0 and y.sum()==12
assert all(str(ah) not in p for p in opened),opened
# Preserve full 6 samples, no singleton training batch.
for n in range(2,15):
    for b in range(2,6):
        bs=t.SafeBatchSampler(list(range(n)),b,False);out=list(bs);assert len(out)==len(bs) and all(len(v)>=2 for v in out) and sum(out,[])==list(range(n))
bad=[dict(r) for r in rows];next(r for r in bad if r['virtual_aug']=='1')['split']='test'
try:common.validate_split(bad)
except ValueError:pass
else:raise AssertionError('aug leakage accepted')
# End-to-end: all eight module cases, training, validation, test, saved probability and reuse.
from train_core import run_suite
cases=[dict(name='A0',mssa=False,srm=False,edge=False),dict(name='A1',srm=False,edge=False),dict(name='A2',edge=False),dict(name='A3',edge_weight=0),dict(name='A4'),dict(name='No_MSSA',mssa=False),dict(name='No_SRM',srm=False),dict(name='No_EAM_ES',edge=False)]
runpy.run_path(str(common.ROOT/'05_module_ablation.py'),run_name='__main__')
assert len(common.readcsv(root/'results/05_module_ablation/summary.csv'))==16
runpy.run_path(str(common.ROOT/'09_fracture_comprehensive_analysis.py'),run_name='__main__');assert len(common.readcsv(root/'results/09_fracture_comprehensive_analysis/summary.csv'))==16
runpy.run_path(str(common.ROOT/'15_architecture_reference.py'),run_name='__main__')
assert len(common.readcsv(root/'results/15_architecture_reference/validation_summary.csv'))==8
print('REVISION EIGHT MODULE CASES, 09 AND FOUR ARCHITECTURE REFERENCES PASS',root)

runpy.run_path(str(common.ROOT/'13_group_bootstrap.py'),run_name='__main__')
assert len(common.readcsv(root/'results/13_group_bootstrap/paired_bootstrap.csv'))==14
# Full architecture equivalence against retained original classes.
from original_3sfnet import Paper3SFNet,AStripCrackSeg64EdgeLogits,UploadedAdaptive3SFNet,Original3SFNet
for original,new in [(AStripCrackSeg64EdgeLogits,Paper3SFNet),(Original3SFNet,UploadedAdaptive3SFNet)]:
    ref=original(64).eval();model=new(64).eval();model.load_state_dict(ref.state_dict(),strict=True);x=torch.rand(1,1,64,8,12)
    with torch.no_grad():
        for a,b in zip(ref(x),model(x)):torch.testing.assert_close(a,b,rtol=0,atol=0)
print('PAIRED GROUP BOOTSTRAP AND EXACT FULL FORWARD EQUIVALENCE PASS')
