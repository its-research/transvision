"""Register and release manifest-bound native bootstrap batches on the qualified A100 pool."""
import argparse
import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from collect_native_clearml import CoverageReader
from package_native_bootstrap_worker import REPOSITORY, build, sha
from prepare_control_census import enqueue_on_idle_four, register_derived_task
from prepare_native_bootstrap_remote_inputs import OUTPUT_WITH_M0, ROOT, batch_request, select_batch
from stage_native_bootstrap_resampled_qualification import require_live_qualification
from v2v_worker_batch import require_batch

PARENT = 'c8e22daf64604019b534a8d52520e6d0'
A100 = {'GPU4-A100':'10.100.34.18-A100'}
ENTRY = (ROOT/'prepare_native_bootstrap_remote_inputs.py').relative_to(REPOSITORY).as_posix()
CANONICAL = OUTPUT_WITH_M0.relative_to(REPOSITORY).as_posix()

PREAMBLE = """
import base64, hashlib, io, json, os, sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

PARALLEL_UNITS = {slots!r}
if __name__ == '__main__':
    workspace = TemporaryDirectory(prefix='clearml-native-bootstrap-')
    root = Path(workspace.name)
    archive = base64.b64decode({payload!r},validate=True)
    if hashlib.sha256(archive).hexdigest() != {bundle_sha!r}:
        raise ValueError('embedded worker package differs')
    with ZipFile(io.BytesIO(archive)) as bundle:
        bundle.extractall(root)
    __file__ = str(root/{entry!r})
    manifest_raw = (root/{canonical!r}).read_bytes()
    if hashlib.sha256(manifest_raw).hexdigest() != {manifest_sha!r}:
        raise ValueError('registered worker manifest differs')
    jobs = json.loads(manifest_raw)['jobs']
    batch, admission = root/'batch.json', root/'admission.json'
    batch.write_bytes({schedule_raw!r})
    admission.write_bytes({admission_raw!r})
    expected = [(jobs[n]['method'],jobs[n]['group']) for n in PARALLEL_UNITS]
    configured = [(row['method'],row['group']) for row in json.loads(batch.read_bytes())]
    if len(set(expected)) < 2 or configured != expected:
        raise ValueError('registered batch differs from the active parallel cohorts')
    sys.path[:0] = [str(Path(__file__).parent),str(root)]
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    sys.argv = [__file__,'--include-m0','--publish-clearml','--run-batch',str(batch),
                '--batch-sha256',{schedule_sha!r},'--output',str(root/'results'),
                '--manifest-sha256',{manifest_sha!r},'--resource-admission',
                str(admission),{admission_sha!r}]
"""


def worker_program(bundle, cohorts, admission_raw, manifest_sha):
    payload = bundle.read_bytes()
    with ZipFile(bundle) as archive:
        manifest_raw = archive.read(CANONICAL)
        source = archive.read(ENTRY).decode()
    if sha(manifest_raw) != manifest_sha:
        raise ValueError('worker package manifest differs from the approved execution')
    jobs = {(row['method'],row['group']):position
            for position,row in enumerate(json.loads(manifest_raw)['jobs'])}
    slots = [jobs[row['method'],row['group']] for row in cohorts]
    schedule_raw = json.dumps(cohorts,sort_keys=True).encode()
    prefix = PREAMBLE.format(slots=slots,payload=base64.b64encode(payload).decode(),
        bundle_sha=sha(payload),entry=ENTRY,canonical=CANONICAL,manifest_sha=manifest_sha,
        schedule_raw=schedule_raw,schedule_sha=sha(schedule_raw),
        admission_raw=admission_raw,admission_sha=sha(admission_raw))
    code = prefix + '\n' + source
    compile(code,ENTRY,'exec')
    require_batch({'name':'V2V native bootstrap batch','script':{'diff':code}})
    return code


def dispatch(client, schedule, index, admission_path, admission_sha, *, enqueue=False):
    from run_native_cluster_bootstrap import require_resource_admission

    manifest_sha = sha(OUTPUT_WITH_M0.read_bytes())
    admission = require_resource_admission({'path':admission_path,'sha256':admission_sha},manifest_sha)
    if admission['execution_route'] != 'qualified_A100_CPU_worker':
        raise ValueError('formal ClearML dispatch requires the qualified A100 CPU route')
    cohorts = batch_request(json.loads(schedule.read_bytes()),index,manifest_sha)
    manifest,_ = select_batch(OUTPUT_WITH_M0,manifest_sha,cohorts,admission['CPU_quota'])
    require_live_qualification(client,manifest['native_runtime']['sha256'])
    admission_raw = admission_path.read_bytes()
    if sha(admission_raw) != admission_sha:
        raise ValueError('approved admission changed before dispatch')
    parent = client.get_task(PARENT)
    if parent['status'] != 'completed' or not parent['last_worker'].startswith(A100['GPU4-A100']+':'):
        raise ValueError('formal dispatch parent has no completed A100 deployment')
    with TemporaryDirectory(prefix='native-bootstrap-dispatch-') as work:
        bundle = Path(work)/'worker.zip'
        build(bundle)
        code = worker_program(bundle,cohorts,admission_raw,manifest_sha)
    tag = sha(code.encode())[:16]
    task = register_derived_task(client,parent,f'V2V native formal bootstrap batch {tag}',
                                 'formal-native-bootstrap.py',code)
    queue = enqueue_on_idle_four(client,task['id'],pool_hosts=A100) if enqueue else None
    current = client._api('tasks.get_by_id',{'task':task['id']})['task']
    return dict(task=task['id'],status=current['status'],queue=queue,cohorts=cohorts,program_sha256=sha(code.encode()),
                manifest_sha256=manifest_sha,admission_sha256=admission_sha)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('schedule',type=Path)
    parser.add_argument('index',type=int)
    parser.add_argument('admission',type=Path)
    parser.add_argument('admission_sha256')
    parser.add_argument('--enqueue',action='store_true')
    args = parser.parse_args()
    print(json.dumps(dispatch(CoverageReader(),args.schedule,args.index,args.admission,
                              args.admission_sha256,enqueue=args.enqueue)))
