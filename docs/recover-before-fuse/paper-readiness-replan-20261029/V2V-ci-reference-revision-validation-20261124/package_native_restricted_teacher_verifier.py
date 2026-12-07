"""Package the independent teacher verifier with its pinned reference closure."""
import argparse
import ast
import hashlib
from inspect import getsource
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from dispatch_native_m1_readback import restricted_oracle_package
from dispatch_native_restricted_teacher import ROOT, canonical, witness_configuration
from read_native_metric_receipt import digest


ORACLE_DIRECTORY = 'tools/event_track_v2x'
VERIFIER = ROOT/'verify_native_restricted_teacher.py'
DRIVER = """\
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from teacher_verify import canonical, verify_production


def install_references():
    reference_root = Path('/Volumes/Data/test/recover-before-fuse/source-freezes')
    package = json.loads(Path(__file__).with_name('frozen-references.json').read_bytes())
    for relative, record in package.items():
        path = reference_root/relative
        raw = record['source'].encode()
        if (not path.resolve().is_relative_to(reference_root)
                or any(p.is_symlink() for p in (path,*path.parents))
                or hashlib.sha256(raw).hexdigest() != record['sha256']):
            raise ValueError('invalid frozen teacher reference')
        path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():
            with TemporaryDirectory(prefix='.teacher-reference-',dir=path.parent) as work:
                temporary = Path(work)/path.name
                temporary.write_bytes(raw)
                try:
                    os.link(temporary,path)
                except FileExistsError:
                    pass
        if path.is_symlink() or path.read_bytes() != raw:
            raise ValueError('existing frozen teacher reference differs')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Independently verify a staged native teacher cohort')
    parser.add_argument('replay',type=Path)
    parser.add_argument('schedule',type=Path)
    parser.add_argument('plan',type=Path)
    parser.add_argument('bindings',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--processes',type=int,required=True)
    args = parser.parse_args()
    spec = json.loads(args.bindings.read_bytes())
    plan_raw = args.plan.read_bytes()
    if hashlib.sha256(plan_raw).hexdigest() != spec['plan_sha256']:
        raise ValueError('frozen teacher plan differs')
    plan = json.loads(plan_raw)
    install_references()
    result = verify_production(args.replay,args.schedule,plan['groups'][spec['group']],
                               plan['runtime_ci_source']['sha256'],spec['source_pins'],
                               processes=args.processes)
    with args.output.open('xb') as stream:
        stream.write(canonical(result))
"""


def files():
    source = VERIFIER.read_text()
    tree = ast.parse(source)
    cutoff = next(node.lineno for node in tree.body if isinstance(node,ast.FunctionDef) and node.name == 'collect')
    controller_imports = {'collect_native_clearml','collect_native_m1',
                          'dispatch_native_restricted_teacher','read_native_metric_receipt'}
    excluded = {node.lineno for node in tree.body if isinstance(node,ast.ImportFrom)
                and node.module in controller_imports}
    body = '\n'.join(line for i,line in enumerate(source.splitlines(),1) if i<cutoff and i not in excluded)
    helpers = '\n'.join(getsource(fn) for fn in (canonical,witness_configuration,digest))
    references = restricted_oracle_package()
    repo = ROOT.parents[3]
    return {
        'run_teacher_verifier.py': DRIVER.encode(),
        'teacher_verify.py': (body+'\n'+helpers).encode(),
        'recompute_native_restricted_teacher_probe.py': (ROOT/'recompute_native_restricted_teacher_probe.py').read_bytes(),
        f'{ORACLE_DIRECTORY}/recovery_off_structure_oracle.py': (repo/ORACLE_DIRECTORY/'recovery_off_structure_oracle.py').read_bytes(),
        f'{ORACLE_DIRECTORY}/rbf_independent_recovery_off_learned_trajectory.py': references['engine'].encode(),
        'frozen-references.json': (json.dumps(references['references'],sort_keys=True)+'\n').encode(),
    }


def build(output):
    members = files()
    with ZipFile(output,'x',compression=ZIP_DEFLATED) as archive:
        for name,source in sorted(members.items()):
            if name.endswith('.py'):
                compile(source,name,'exec')
            archive.writestr(ZipInfo(name),source,compress_type=ZIP_DEFLATED)
    return {'bundle_sha256':digest(output),'files':{name:hashlib.sha256(raw).hexdigest()
                                                   for name,raw in members.items()}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.output),sort_keys=True))
