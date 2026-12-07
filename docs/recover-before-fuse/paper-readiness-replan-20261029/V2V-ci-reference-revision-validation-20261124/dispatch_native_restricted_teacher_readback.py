"""Dispatch independent teacher readback after the paired production archives exist."""
import argparse
import hashlib
from inspect import getsource
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from collect_native_clearml import CoverageReader, OUT, metadata_for
from dispatch_native_learned_ci import PREAMBLE, idle_queue
from dispatch_native_pair_binding import asset
from dispatch_native_restricted_teacher import PLAN, REGISTRY, ROOT, canonical
from export_native_restricted_priority_training import validate_readback
from package_native_restricted_teacher_verifier import build
from prepare_control_census import register_derived_task, save_once
from quartet_resources import resources
from read_native_metric_receipt import digest
from v2v_worker_batch import require_batch


ENTRY = 'native_restricted_teacher_readback_worker.py'
OUTPUT = OUT/'restricted-teacher'
WORKER = """
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile


def run(group, root, processes):
    case = INPUT['cases'][group]
    work = root/f'cohort{group}'
    work.mkdir()
    replay = work/'replay'
    replay.mkdir()
    production = json.loads(download(case['receipt']).read_bytes())
    if (production['task'],production['group'],production['input_plan_sha256'],
        production['evidence_sha256'],production['evidence_bytes']) != (
            case['archive']['task'],group,INPUT['plan_sha256'],
            case['archive']['sha256'],case['archive']['bytes']):
        raise ValueError('teacher producer receipt differs from its registered archive')
    with tarfile.open(download(case['archive']),'r|gz') as archive:
        seen = set()
        for member in archive:
            if not member.isfile() or Path(member.name).name != member.name or member.name in seen:
                raise ValueError('invalid independent teacher archive member')
            seen.add(member.name)
            archive.extract(member,replay,filter='data')
    if sha(replay/'receipt.json') != case['replay_receipt_sha256'] or (
            production['replay_receipt_sha256'] != case['replay_receipt_sha256']):
        raise ValueError('teacher replay receipt differs')
    binding = work/'bindings.json'
    binding.write_text(json.dumps(dict(group=group,plan_sha256=INPUT['plan_sha256'],
                                      source_pins=case['source_pins'])))
    output = work/'proof.json'
    command = [sys.executable,str(root/'verifier/run_teacher_verifier.py'),str(replay),
               str(root/'schedules'/case['schedule']['path']),str(root/'plan.json'),str(binding),
               str(output),'--processes',str(processes)]
    print('RESTRICTED_TEACHER_READBACK_START',group,processes,flush=True)
    subprocess.run(command,check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',
                   OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1'))
    proof = json.loads(output.read_bytes())
    proof.update(group=group,task=production['task'],teacher_script_sha256=case['script_sha256'],
                 replay_receipt_sha256=production['replay_receipt_sha256'],
                 evidence_sha256=case['archive']['sha256'],remote_receipt_sha256=case['receipt']['sha256'],
                 input_plan_sha256=INPUT['plan_sha256'],verifier_bundle_sha256=INPUT['bundle_sha256'])
    output.write_bytes(canonical(proof))
    return output


if __name__ == '__main__':
    if CASES != PARALLEL_UNITS or len(set(CASES)) < 2 or set(CASES) != set(INPUT['cases']):
        raise ValueError('teacher readback groups differ from dispatch')
    cpu, memory = resources()
    active = min(4,len(CASES))
    processes = min(8,cpu//active)
    if processes < 1:
        raise ValueError('insufficient CPU capacity for independent teacher cohorts')
    task = Task.init(auto_connect_frameworks=False)
    with TemporaryDirectory(prefix='native-teacher-readback-',dir='/clearml_agent_cache') as temporary:
        root = Path(temporary).resolve()
        print('RESTRICTED_TEACHER_READBACK_RESOURCES',cpu,memory,active,processes,flush=True)
        overlay = root/'verifier.zip'
        overlay.write_bytes(bytes.fromhex(OVERRIDES))
        if sha(overlay) != INPUT['bundle_sha256']:
            raise ValueError('independent teacher verifier package differs')
        with ZipFile(overlay) as archive:
            archive.extractall(root/'verifier')
        (root/'plan.json').write_bytes(bytes.fromhex(INPUT['plan_hex']))
        for group in CASES:
            spec = INPUT['cases'][group]['schedule']
            dest = (root/'schedules'/spec['path']).resolve()
            if not dest.is_relative_to(root/'schedules'):
                raise ValueError('teacher schedule path escapes staging')
            dest.parent.mkdir(parents=True,exist_ok=True)
        schedules = {INPUT['cases'][group]['schedule']['path']:INPUT['cases'][group]['schedule']['sha256']
                     for group in CASES}
        with tarfile.open(download(INPUT['schedules']),'r|gz') as archive:
            for member in archive:
                if member.name in schedules:
                    if not member.isfile():
                        raise ValueError('teacher schedule must be a regular file')
                    archive.extract(member,root/'schedules',filter='data')
        if any(sha(root/'schedules'/name) != pin for name,pin in schedules.items()):
            raise ValueError('staged teacher schedule differs')
        with ThreadPoolExecutor(active) as pool:
            pending = {pool.submit(run,group,root,processes):group for group in CASES}
            for future in as_completed(pending):
                group = pending[future]
                if not task.upload_artifact(f'restricted-teacher-independent-{group}',future.result(),wait_on_upload=True):
                    raise RuntimeError('failed to register teacher acceptance receipt')
    task.close()
"""


def ready_batch(client, row, plan, source_pins):
    parent = client._api('tasks.get_by_id',{'task':row['task']})['task']
    required = {key for g in row['groups'] for key in (f'restricted-teacher-{g}',f'restricted-teacher-receipt-{g}')}
    keys = {a['key'] for a in parent.get('execution',{}).get('artifacts',[])}
    if not required <= keys or parent['status'] != 'completed':
        return None
    if hashlib.sha256(parent['script']['diff'].encode()).hexdigest() != row['script_sha256']:
        raise ValueError('registered teacher producer script differs')
    inputs = {}
    for g in row['groups']:
        record = asset(parent,f'restricted-teacher-receipt-{g}')
        actual = client.read_artifact(metadata_for(parent,record['key']))
        if hashlib.sha256(actual).hexdigest() != record['sha256'] or len(actual) != record['bytes']:
            raise ValueError('registered teacher producer receipt differs')
        archive = asset(parent,f'restricted-teacher-{g}')
        receipt = json.loads(actual)
        group = plan['groups'][g]
        if (receipt['task'],receipt['group'],receipt['seed'],receipt['delay_us'],receipt['events'],
            receipt['evidence_sha256'],receipt['evidence_bytes'],receipt['input_plan_sha256'],
            receipt['witness_mode']) != (
                parent['id'],g,group['seed'],group['delay_us'],group['events'],archive['sha256'],
                archive['bytes'],digest(PLAN),'restricted_raw_v1'):
            raise ValueError('teacher archive is not bound to the planned cohort')
        inputs[g] = dict(archive=archive,receipt=record,schedule=group['schedule'],
                         source_pins=dict(source_pins,**row['witness_source_sha256']),script_sha256=row['script_sha256'],
                         replay_receipt_sha256=receipt['replay_receipt_sha256'])
    return parent,inputs


def worker_program(plan_raw, cases, schedules, bundle):
    inputs = dict(cases=cases,schedules=schedules,plan_hex=plan_raw.hex(),plan_sha256=hashlib.sha256(plan_raw).hexdigest(),
                  bundle_sha256=digest(bundle))
    prefix = PREAMBLE.replace('[1337, 2027, 3407]',repr(list(cases)))
    prefix = prefix.replace('__INPUT__',repr(inputs)).replace('__OVERRIDES__',repr(bundle.read_bytes().hex()))
    code = prefix+'\n'+getsource(canonical)+'\n'+getsource(resources)+'\n'+WORKER
    # The canonical preamble supplies the task/download helpers. Readback uploads as each cohort finishes.
    code = 'from concurrent.futures import as_completed\n'+code
    compile(code,ENTRY,'exec')
    require_batch({'name':'V2V native restricted teacher independent readback','script':{'diff':code}})
    return code


def collect_receipts(client, task, cases, plan, bundle_sha):
    names = {f'restricted-teacher-independent-{g}':g for g in cases}
    registered = {a['key'] for a in task.get('execution',{}).get('artifacts',[])}
    if task['status'] == 'completed' and not names.keys() <= registered:
        raise ValueError('completed teacher verification is missing cohort receipts')
    verified = []
    for key,g in names.items():
        if key not in registered:
            continue
        metadata = metadata_for(task,key)
        raw = client.read_artifact(metadata)
        if len(raw) != metadata['content_size'] or hashlib.sha256(raw).hexdigest() != metadata['hash']:
            raise ValueError('registered teacher acceptance bytes differ')
        proof = json.loads(raw)
        case = cases[g]
        expected = dict(group=g,task=case['archive']['task'],teacher_script_sha256=case['script_sha256'],
                        replay_receipt_sha256=case['replay_receipt_sha256'],evidence_sha256=case['archive']['sha256'],
                        remote_receipt_sha256=case['receipt']['sha256'],input_plan_sha256=digest(PLAN),
                        verifier_bundle_sha256=bundle_sha)
        if any(proof[k] != v for k,v in expected.items()):
            raise ValueError('independent teacher receipt has a different cohort binding')
        validate_readback(proof,plan['groups'][g])
        OUTPUT.mkdir(exist_ok=True)
        save_once(OUTPUT/f'cohort{g}-remote-trace-readback.json',raw)
        verified.append(g)
    return verified


def dispatch_ready(client, *, enqueue=False):
    plan_raw = PLAN.read_bytes()
    plan = json.loads(plan_raw)
    source = json.loads((ROOT/'native-resource-measurement-code-package.json').read_bytes())
    if source['archive_sha256'] != plan['assets']['code']['sha256']:
        raise ValueError('teacher production code package differs')
    results = []
    for row in json.loads(REGISTRY.read_bytes()):
        ready = ready_batch(client,row,plan,source['members'])
        if ready is None:
            continue
        parent,cases = ready
        with TemporaryDirectory() as work:
            bundle = Path(work)/'verifier.zip'
            bundle_sha = build(bundle)['bundle_sha256']
            code = worker_program(plan_raw,cases,plan['assets']['data'],bundle)
        pin = hashlib.sha256(code.encode()).hexdigest()
        task = register_derived_task(client,parent,f'V2V native restricted teacher readback {pin[:12]}',ENTRY,code)
        accepted = collect_receipts(client,task,cases,plan,bundle_sha)
        submitted = False
        if enqueue and task['status'] == 'created' and (queue:=idle_queue(client)):
            client._api('tasks.enqueue',{'task':task['id'],'queue':queue['id']})
            task = client._api('tasks.get_by_id',{'task':task['id']})['task']
            submitted = True
        results.append(dict(task=task['id'],status=task['status'],groups=list(cases),accepted=accepted,
                            submitted=submitted,program_sha256=pin))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--enqueue',action='store_true')
    args = parser.parse_args()
    print(json.dumps(dispatch_ready(CoverageReader(),enqueue=args.enqueue),sort_keys=True))
