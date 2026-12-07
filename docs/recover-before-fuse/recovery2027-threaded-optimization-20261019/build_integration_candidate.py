"""Build isolated, pinned integration overlay. Never submit or mutate old tasks."""
import ast,hashlib,json,pathlib,difflib
HERE=pathlib.Path(__file__).resolve().parent
SOURCE=HERE.parent/'teacher-compact-storage-20261014/recovery2027-frozen-source-inspection-20261015/transvision/models/event_track_v2x'
old=(SOURCE/'recovery_off_tracking.py').read_bytes()
assert hashlib.sha256(old).hexdigest()=='4525e65a2a85a37c19aa5618a8cd5993d271fa4650266fbe3dcc61c1b3d465b2'
s=old.decode();needle="                tuple(self._row(i) for i in range(self.n))), self.restriction)\n"
assert s.count(needle)==1
replacement=needle+"            from .threaded_action_adapter import wrap_action_factors\n            factors = wrap_action_factors(factors)\n"
new=s.replace(needle,replacement)
adapter='''"""Explicit opt-in; fail closed on missing native library or invalid thread budget."""
import os
from .threaded_factors import ThreadedRestrictedFactors

def wrap_action_factors(factors):
    library = os.environ.get('RBF_THREADED_ACTION_LIBRARY')
    threads = os.environ.get('RBF_THREADED_ACTION_THREADS')
    if library is None and threads is None:
        return factors
    if not library or threads is None:
        raise RuntimeError('native library and thread budget must both be explicit')
    count = int(threads)
    if str(count) != threads or not 1 <= count <= 4:
        raise ValueError('qualified candidate supports 1..4 threads per rank')
    return ThreadedRestrictedFactors(factors, library, count)
'''
out=HERE/'integration-overlay';out.mkdir(exist_ok=True)
files={'recovery_off_tracking.py':new.encode(),'threaded_action_adapter.py':adapter.encode(),'threaded_factors.py':(HERE/'threaded_factors.py').read_bytes(),'restricted_children.cpp':(HERE/'restricted_children.cpp').read_bytes()}
for name,b in files.items():
 if name.endswith('.py'):ast.parse(b)
 (out/name).write_bytes(b)
# Prove the existing runtime body differs only by the explicit wrapper call.
assert new.replace('            from .threaded_action_adapter import wrap_action_factors\n            factors = wrap_action_factors(factors)\n','')==s
(HERE/'integration-overlay.diff').write_text(''.join(difflib.unified_diff(s.splitlines(True),new.splitlines(True),fromfile='frozen/recovery_off_tracking.py',tofile='candidate/recovery_off_tracking.py')))
manifest={'base_sha256':hashlib.sha256(old).hexdigest(),'files':{n:hashlib.sha256(b).hexdigest() for n,b in files.items()},'runtime_integration_verified':False,'candidate_only':True,'preserved':['kernel history admission','materialization','action budget','frontier cap','search heap and tie order','state exports','numeric tolerances']}
(HERE/'integration-overlay-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(manifest))
