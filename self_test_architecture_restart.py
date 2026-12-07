import ast,torch
from pathlib import Path
from original_3sfnet import *
from train_core import Criterion
from common import fresh_strip_mapping,config
from bands import historical_bands
from collections import Counter
torch.set_num_threads(1)
s=Path(__file__).resolve().parent.joinpath('source_reference/train_3sfnet_reu_sampling_ALL.txt').read_text(encoding='utf-8-sig');tree=ast.parse(s);names={'MSSA','Conv3','StripRefineHead','Original3SFNet'}
ns={'torch':torch,'nn':nn,'F':F};exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in names],type_ignores=[]),'uploaded','exec'),ns)
torch.manual_seed(42);a=ns['Original3SFNet'](64).eval();b=UploadedAdaptive3SFNet(64).eval();b.load_state_dict(a.state_dict(),strict=True);x=torch.randn(1,1,64,8,12)
with torch.no_grad():
 for u,v in zip(a(x),b(x)):torch.testing.assert_close(u,v,rtol=0,atol=0)
print('Actual uploaded adaptive full forward exact match')
for band in (32,64,272):
 for edge,weight in [(True,0),(True,.25),(False,0)]:
  m=UploadedFeedback3SFNet(band,edge=edge);x=torch.rand(2,1,band,8,12);y=(torch.rand(2,8,12)>.8).float();p=m(x);loss=Criterion(dict(edge=edge,edge_weight=weight))(p,y);loss.backward()
  assert torch.isfinite(loss)
  if edge:assert m.edge_project.weight.grad.abs().sum()>0 and m.edge_head[-1].weight.grad.abs().sum()>0
 print('Forward/backward and edge gradient PASS:',band)
m=UploadedFeedback3SFNet(64).eval()
with torch.no_grad():o=m(torch.rand(1,1,64,33,690))
print('Real shape:',[tuple(t.shape) for t in o], 'params:',sum(p.numel() for p in m.parameters()),'original params:',sum(p.numel() for p in a.parameters()))
assert Counter(fresh_strip_mapping([f'crop{i}' for i in range(563)],42).values())=={'train':395,'val':84,'test':84}
print('563 split counts PASS; historical band fallback:',historical_bands(config()))
