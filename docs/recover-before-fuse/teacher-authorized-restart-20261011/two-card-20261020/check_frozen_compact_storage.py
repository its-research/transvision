"""Exercise storage parity using embedded frozen teacher modules, no GPU execution."""
import ast,base64,hashlib,importlib,json,sys,types,unittest,zlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[3]
sys.path.insert(0,str(REPO))
tree=ast.parse((ROOT/'teacher3407-two-card-compact-candidate.py').read_text())
patches=ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='PATCHES' for t in n.targets)))
loaded={}
for leaf in ('residual_frontier','exclusive_completion_tracking','exclusive_teacher_probe_witness','compact_witness_storage','compact_teacher_probe_witness'):
    name='transvision.models.event_track_v2x.'+leaf
    parent=importlib.import_module('transvision.models.event_track_v2x')
    spec=patches['transvision/models/event_track_v2x/'+leaf+'.py']
    raw=zlib.decompress(base64.b64decode(spec['data']));assert hashlib.sha256(raw).hexdigest()==spec['sha256']
    module=types.ModuleType(name);module.__package__='transvision.models.event_track_v2x';module.__file__=str(REPO/'transvision/models/event_track_v2x'/ (leaf+'.py'))
    sys.modules[name]=module;setattr(parent,leaf,module)
    exec(compile(raw,module.__file__,'exec'),module.__dict__);loaded[leaf]=spec['sha256']
sys.path.insert(0,str(REPO/'tests/event_track_v2x'))
tests=importlib.import_module('test_compact_witness_storage')
suite=unittest.TestSuite([tests.SolverTests('test_frozen_six_case_solver_predictions_labels_budgets_and_reopen')])
result=unittest.TextTestRunner(verbosity=2).run(suite)
report={'loaded_frozen_modules':loaded,'passed':result.wasSuccessful(),'tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),'scope':'Six-case finite teacher solver/storage parity using embedded frozen teacher/core modules and local common dependencies; not full train or CUDA qualification','scientific_acceptance':False}
(ROOT/'frozen-compact-storage-check.json').write_text(json.dumps(report,indent=2)+'\n')
raise SystemExit(not result.wasSuccessful())
