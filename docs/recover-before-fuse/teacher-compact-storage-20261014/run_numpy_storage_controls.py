# Strict import-only sentinel: any attempted tensor computation must fail.
import sys,types,runpy
for name in ('torch','torch.nn','torch.nn.functional'):
 m=types.ModuleType(name)
 def unavailable(attr):
  if attr.startswith('__'): raise AttributeError(attr)
  raise RuntimeError('tensor execution outside this NumPy-only storage control: '+attr)
 m.__getattr__=unavailable
 sys.modules[name]=m
sys.modules['torch'].nn=sys.modules['torch.nn']
sys.modules['torch.nn'].functional=sys.modules['torch.nn.functional']
class UnavailableTensorModule:
 def __init__(self,*a,**kw):raise RuntimeError('tensor model outside raw-factor controls')
sys.modules['torch.nn'].Module=UnavailableTensorModule
sys.argv=['test_compact_witness_storage.py','-v']
runpy.run_path('tests/event_track_v2x/test_compact_witness_storage.py',run_name='__main__')
