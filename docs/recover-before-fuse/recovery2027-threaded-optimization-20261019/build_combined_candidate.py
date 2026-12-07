"""Build a separate unqualified overlay; preserve both live validation sources."""
import ast
import difflib
import hashlib
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
FROZEN = HERE.parent/'teacher-compact-storage-20261014/recovery2027-frozen-source-inspection-20261015/transvision/models/event_track_v2x/recovery_off_tracking.py'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def build():
    original = FROZEN.read_bytes()
    assert sha(original) == '4525e65a2a85a37c19aa5618a8cd5993d271fa4650266fbe3dcc61c1b3d465b2'
    native = (HERE/'integration-overlay/recovery_off_tracking.py').read_text()
    assert sha(native.encode()) == '6588fc9b7482abe863351550223b61e5e2353ba2d500f733f982428318064d80'
    tree = ast.parse(native)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'HistoryRestriction')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'kernel_choice')
    lines = native.splitlines(keepends=True)
    replacement = ('    def kernel_choice(self, kernel, handle, root):\n'
                   '        from .kernel_projection_candidate import projected_kernel_choice\n'
                   '        return projected_kernel_choice(self, kernel, handle, root)\n')
    combined = ''.join(lines[:method.lineno-1])+replacement+''.join(lines[method.end_lineno:])
    # AST proof: only this method differs from the pinned native overlay.
    rebuilt = ast.parse(combined)
    new_cls = next(n for n in rebuilt.body if isinstance(n, ast.ClassDef) and n.name == cls.name)
    idx = next(i for i,n in enumerate(new_cls.body) if isinstance(n,ast.FunctionDef) and n.name == method.name)
    new_cls.body[idx] = method
    assert ast.dump(rebuilt,include_attributes=False) == ast.dump(tree,include_attributes=False)
    adapter = (HERE/'integration-overlay/threaded_action_adapter.py').read_text()
    assert adapter.count('not 1 <= count <= 4') == 1
    adapter = adapter.replace('not 1 <= count <= 4','not 1 <= count <= 64').replace(
        'qualified candidate supports 1..4 threads per rank','native wrapper accepts 1..64; selected count requires separate qualification')
    files = {'recovery_off_tracking.py':combined.encode(),'threaded_action_adapter.py':adapter.encode()}
    for name in ('kernel_projection_candidate.py','threaded_factors.py','restricted_children.cpp'):
        files[name] = (HERE/name).read_bytes()
    output = HERE/'combined-overlay'
    output.mkdir(exist_ok=True)
    for name,data in files.items():
        if name.endswith('.py'): ast.parse(data)
        target = output/name
        if target.exists() and target.read_bytes() != data:
            raise ValueError('refusing to replace different combined candidate')
        target.write_bytes(data)
    diff = ''.join(difflib.unified_diff(original.decode().splitlines(True),combined.splitlines(True),
                                       fromfile='frozen/recovery_off_tracking.py',tofile='combined/recovery_off_tracking.py'))
    (HERE/'combined-overlay.diff').write_text(diff)
    manifest = {'base_sha256':sha(original),'native_overlay_sha256':sha(native.encode()),
                'files':{name:sha(data) for name,data in files.items()},
                'AST_change_verified':'Only kernel_choice delegation differs from the pinned native overlay',
                'source_changes':['Native action-factor adapter','History projection reuse','Explicit selectable thread count matching native wrapper'],
                'scientific_budgets_and_tolerances_changed':False,'CPU_RAM_limits_added':False,
                'candidate_only':True,'Linux_combined_parity_verified':False,
                'real_combined_parity_verified':False,'multicore_performance_verified':False,
                'production_restart_allowed':False,'live_sources_modified':False}
    (HERE/'combined-overlay-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


if __name__=='__main__':print(json.dumps(build()))
