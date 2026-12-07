"""Package the native bootstrap entry point and its bound input manifests."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from prepare_native_bootstrap_remote_inputs import FROZEN, OUTPUT_WITH_M0, ROOT
from stage_native_bootstrap_resampled_qualification import REGISTRY


REPOSITORY = ROOT.parents[3]
DEPENDENCIES = (
    'prepare_native_bootstrap_remote_inputs', 'stage_native_bootstrap_resampled_qualification',
    'native_bootstrap_block_artifacts', 'quartet_resources', 'run_native_cluster_bootstrap',
    'run_native_reuse_draw_block',
)
LAUNCH = """
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

with TemporaryDirectory(prefix='native-bootstrap-worker-') as workspace:
    root = Path(workspace)
    with ZipFile(sys.argv[0]) as bundle:
        bundle.extractall(root)
    entry = root / {entry!r}
    sys.path[:0] = [str(entry.parent),str(root)]
    sys.argv[0] = str(entry)
    runpy.run_path(str(entry),run_name='__main__')
"""
DISCOVER = """
import importlib,json,sys
from pathlib import Path
root=Path(sys.argv[1])
sys.path[:0]=sys.argv[1:4]
for module in sys.argv[4:]:
    importlib.import_module(module)
paths=set()
for module in tuple(sys.modules.values()):
    source=getattr(module,'__file__',None)
    if source:
        path=Path(source).resolve()
        if path.suffix=='.py' and path.is_relative_to(root):
            paths.add(str(path.relative_to(root)))
print(json.dumps(sorted(paths)))
"""


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def build(output):
    """Collect runtime Python sources and only the explicit experiment data files."""
    command = [sys.executable, '-I', '-c', DISCOVER, str(REPOSITORY), str(ROOT), str(FROZEN),
               *DEPENDENCIES]
    paths = json.loads(subprocess.check_output(command,text=True))
    sources = {name:(REPOSITORY/name).read_bytes() for name in paths}
    plan = FROZEN/'frozen-draws-plan.json'
    manifest_raw = OUTPUT_WITH_M0.read_bytes()
    manifest = json.loads(manifest_raw)
    plan_raw = plan.read_bytes()
    if sha(plan_raw) != manifest['frozen_draws_plan_sha256']:
        raise ValueError('bundle freeze plan does not match the canonical manifest')
    assets = {OUTPUT_WITH_M0:manifest_raw,plan:plan_raw,REGISTRY:REGISTRY.read_bytes()}
    for name,pin in json.loads(plan_raw)['files'].items():
        if Path(name).name != name:
            raise ValueError('draw plan contains an unexpected filename')
        path = FROZEN/name
        body = path.read_bytes()
        if sha(body) != pin:
            raise ValueError(f'frozen draw file changed: {name}')
        assets[path] = body
    sources.update((str(path.relative_to(REPOSITORY)),body) for path,body in assets.items())
    entry = ROOT/'prepare_native_bootstrap_remote_inputs.py'
    sources['__main__.py'] = LAUNCH.format(entry=str(entry.relative_to(REPOSITORY))).encode()
    with ZipFile(output,'x',compression=ZIP_DEFLATED,compresslevel=6) as archive:
        for name,body in sorted(sources.items()):
            # Fixed ZIP timestamps make identical source and manifest bytes reproducible.
            archive.writestr(ZipInfo(name),body,compress_type=ZIP_DEFLATED,compresslevel=6)
    return {'bundle_sha256':sha(output.read_bytes()),'manifest_sha256':sha(manifest_raw),
            'qualification_registry_sha256':sha(assets[REGISTRY]),'files':len(sources)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.output),sort_keys=True))
