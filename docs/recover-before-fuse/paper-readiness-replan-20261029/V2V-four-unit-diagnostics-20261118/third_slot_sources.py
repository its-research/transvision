"""Live origin and byte validation of the isolated event 273, 275 and 68 branches."""
import ast
import base64
import hashlib
import io
import json
from pathlib import Path
import tarfile
from clearml import Task

import build_four_unit_batch as common
from build_resume_diagnostic_batch import bytes_ref


def read(path): return json.loads(path.read_bytes())
def sha(raw): return hashlib.sha256(raw).hexdigest()

def verify_assets(raw,paths):
    for row in raw:
        path=Path(row['path'])
        assert path.is_absolute() and '..' not in path.parts
        assert str(path).startswith(('/Volumes/Data/test/recover-before-fuse/','/Users/lbin/transvision/docs/recover-before-fuse/'))
        content=base64.b64decode(row['base64'],validate=True)
        assert len(content)==row['bytes'] and sha(content)==row['sha256']
        assert paths.setdefault(str(path),row['sha256'])==row['sha256']

def registered(task,label,pin):
    return bytes_ref(Task.get_task(task_id=task),label,pin)

def single(runner):
    assert runner.count(common.FOUR)==1 and runner.count("device='cuda:0'")==1
    new=runner.replace(common.FOUR,common.ONE)
    compile(new,'single-slot.py','exec')
    return new

def unit41(work,assets):
    c=work/'unit41-event275-materialized-prefix-candidate'
    spec=common.unit_inputs(work,41,275,{},gate_items(work))
    task=Task.get_task(task_id=spec['draft_id'])
    assert str(task.status)=='created' and sha(task.data.script.diff.encode())==spec['draft_sha256']
    package,raw=registered(spec['source_task'],'unit41-event275-inputs',dict(bytes=spec['bytes'],sha256=spec['sha256']))
    with tarfile.open(fileobj=io.BytesIO(raw)) as t:
        binding=json.load(t.extractfile('candidate41/source-binding.json'))
        verified_assets=json.load(t.extractfile('candidate41/nominal-assets.json'))
        verify_assets(verified_assets,assets)
        runner=t.extractfile('candidate41/run_event275_worker.py').read()
    assert binding==read(c/'source-binding.json')
    prior=read(work/'unit41-failed-partial-stream-readback.json')
    assert prior['task_id']==binding['source_task'] and prior['archive']==binding['failed_archive']
    archive,_=bytes_ref(Task.get_task(task_id=binding['source_task']),prior['archive']['name'],prior['archive'],False)
    spec.update(allowed_states=['created'],package=package,checkpoint=archive,
                original_database=binding['failed_members']['sequence-0.sqlite'],historical_events=275,
                outputs=['transaction-start.json','terminal.json','prediction.json','audit.json','diagnostic-copy.sqlite'])
    return spec,{},verified_assets

def gate_items(work):
    s=(work/'units25-28-3090-four-card-production.py').read_text()
    assert sha(s.encode())==common.BASE_SHA
    plan=next(ast.literal_eval(n.value) for n in ast.parse(s).body if isinstance(n,ast.Assign) and n.targets[0].id=='PLAN')
    return {i['name']:i for i in plan['items']}

def unit53(work,assets):
    c=work/'unit53-event68-state-replay-candidate'
    job=read(c/'clearml-pinned-3090-task.json')
    task=Task.get_task(task_id=job['task_id'])
    assert str(task.status)=='created' and sha(task.data.script.diff.encode())==job['worker_sha256']==sha((c/'clearml_worker_pinned_3090.py').read_bytes())
    package=read(c/'worker-package-receipt.json')
    ref,raw=bytes_ref(task,'unit53-event68-inputs',dict(bytes=package['bytes'],sha256=job['input_sha256']))
    base,data=registered('61a3f9c034c64e0fa54b4d9ea578f378','unit35-event68-inputs',dict(bytes=172896636,sha256=package['shared_unit35_package_sha256']))
    with tarfile.open(fileobj=io.BytesIO(data)) as t:
        assert {'cache/manifest.json','candidate/runtime-overlay-manifest.json'}<=set(t.getnames())
    with tarfile.open(fileobj=io.BytesIO(raw)) as t:
        runner=t.extractfile('candidate53/run_event68_worker.py').read().decode()
        prep=json.load(t.extractfile('candidate53/preparation-receipt.json'))
        m=t.getmember('source53.sqlite')
        assert m.size==prep['original_database']['bytes']
        with t.extractfile(m) as stream: assert hashlib.file_digest(stream,'sha256').hexdigest()==prep['original_database']['sha256']
    assert prep==read(c/'preparation-receipt.json') and prep['original_database']['sha256']==package['original_source_sha256']
    adapted=single(runner)
    nominal,raw=registered('bfb87a2a34514485a4b25ce444052252','unit35-original-path-assets',dict(bytes=3589962,sha256='db02a9aad16c2705e062e289379aaa84cba02460dd29fb9bfaa3bb2997a7e685'))
    asset_rows=json.loads(raw)
    verify_assets(asset_rows,assets)
    prior=read(work/'unit53-event68-original-diagnostic-independent-feature-probe.json')
    assert prior['task_id']==job['prior_task'] and prior['mismatches']==64 and prior['observations']==128
    return dict(draft_id=task.id,draft_sha256=job['worker_sha256'],allowed_states=['created'],
        package=ref,base=base,nominal=nominal,original_database=prep['original_database'],historical_events=68,
        history_sha256=prep['committed_history_sha256'],sha256=ref['sha256'],preexisting_feature_mismatches=64,
        original_runner_sha256=sha(runner.encode()),runner_sha256=sha(adapted.encode()),event=68,
        copy_and_source_bytes=5*1024**3,outputs=['transaction-start.json','terminal.json','prediction.json','audit.json','diagnostic-copy.sqlite']),{},asset_rows

def unit14(work,assets):
    repo=work.parent
    template=repo/'rbf-V2V-unit14-static-candidate-preparation-20261110/physical-accounting-resume273-20261113'
    old=repo/'rbf-V2V-unit14-failure-readback-20261112'
    scope=work/'unit14-event273-shared-prefix-single-event'
    reopen=work/'unit14-shared-retired-prefix-reopen'
    manifest=old/'actual-production-runtime-manifest'
    frozen=read(scope/'candidate-preflight.json')
    assert frozen['committed_history_verified']==273 and frozen['input_members_verified']==7985
    assert read(scope/'readback-negative-control.json')['rejected_original_as_completed']
    publication=read(template/'single-event-publish-once.json')
    spec,raw=registered(publication['task_id'],'single-event-candidate',publication['package'])
    with tarfile.open(fileobj=io.BytesIO(raw)) as t:
        bootstrap=t.extractfile('unit14-native-production-root-unsubmitted-candidate.py').read()
        contract=json.load(t.extractfile('single-event-contract.json'))
        for n in ('run_single_event.py','single-event-contract.json','single_event_common.py'):
            assert t.extractfile(n).read()==(template/n).read_bytes()
    assert sha(bootstrap)==contract['original_bootstrap']['sha256']
    plan=next(ast.literal_eval(n.value) for n in ast.parse(bootstrap).body if isinstance(n,ast.Assign) and n.targets[0].id=='PLAN')
    asset_rows=plan['nominal_original_path_assets'];verify_assets(asset_rows,assets)
    assert {i['path']:i['sha256'] for i in asset_rows}=={i['path']:i['sha256'] for i in contract['nominal_assets']}
    a=contract['failed_archive']
    archive,_=bytes_ref(Task.get_task(task_id=a['task']),a['artifact'],a,False)
    assert contract['original_database']==frozen['original_checkpoint']
    assert sha(manifest.read_bytes())==contract['actual_runtime_manifest']['sha256']
    common_sources=plan['runtime_manifest']['sources']
    changed=[name for name,pin in contract['runtime_sources'].items() if common_sources.get(name)!=pin]
    assert changed==['transvision/models/event_track_v2x/persistent_forest.py']
    files={}
    def add(name,file):
        files[name]=base64.b64encode(file.read_bytes()).decode()
    add('actual-production-runtime-manifest',manifest)
    for name in ('preflight.py','readback_event273.py'):
        add(name,scope/name)
    for name in ('verify_reopen.py','shared_retired_prefix_tracker.py','verified-input.json','runtime-reopen.json'):
        add('reopen/'+name,reopen/name)
    for name in changed:
        assert sha((reopen/'runtime'/name).read_bytes())==contract['runtime_sources'][name]['sha256']
        add('reopen/runtime/'+name,reopen/'runtime'/name)
    runner=(scope/'run_event273.py').read_text()
    assert sha(runner.encode())==frozen['single_event_runner_sha256']
    four="    require(torch.cuda.is_available() and torch.cuda.device_count() == 4, 'four-card original CUDA admission required')"
    assert runner.count(four)==1 and runner.count('range(4)')==2
    adapted=runner.replace(four,common.ONE.replace('    import os\n','')).replace('range(4)','range(1)')
    adapted=adapted.replace('cards=cards,permitted_event_calls=1',"cards=cards,slot_gpu_uuid=os.environ['V2V_SLOT_UUID'],permitted_event_calls=1")
    adapted=adapted.replace('card_names=cards,budget=BUDGET',"card_names=cards,slot_gpu_uuid=os.environ['V2V_SLOT_UUID'],budget=BUDGET")
    compile(adapted,'run_slot.py','exec')
    files['run_slot.py']=base64.b64encode(adapted.encode()).decode()
    original=Task.get_task(task_id=read(template/'single-event-dispatch-once.json')['task_id'])
    return dict(draft_id=original.id,draft_sha256=sha(original.data.script.diff.encode()),allowed_states=['created','queued','in_progress','completed','failed','stopped'],
        package=spec,checkpoint=archive,member=a['member'],original_database=contract['original_database'],
        historical_events=273,history_sha256=frozen['history_sha256'],event=273,sha256=spec['sha256'],
        original_runner_sha256=sha(runner.encode()),runner_sha256=sha(adapted.encode()),
        numeric_environment=contract['original_environment'],copy_and_source_bytes=7*1024**3,
        outputs=['transaction-start.json','terminal.json','prediction.json','audit.json','diagnostic-copy.sqlite']),files,asset_rows
