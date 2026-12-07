"""Preserve explicitly selected registered quartets; no scientific execution.

Mac performs SDK orchestration and opaque byte transport only. All hashing and
original30 checks run on112. No Task state changes or completed45 inference.
"""
from pathlib import Path
import argparse
import base64
import datetime
import json
import shlex
import subprocess

HERE = Path(__file__).absolute().parent
PLAN = HERE.parent
TASK = '18abed2123c14d63ac411ec7ea6ba611'
PREFIXES = ('execution', 'independent-targets', 'process', 'log')
CHECKER = PLAN/'teacher3407-metadata-only-refresh-20261031T192040/audit_partial_remote_path_candidate.py'
ENTRY = PLAN/'teacher3407-3090-optimized-restart-20261029/entry'


def snapshot(task, sequences):
    task.reload()
    assert task.id == TASK and task.data.last_worker
    status = getattr(task.status, 'value', str(task.status))
    assert status in ('in_progress', 'stopped', 'completed')
    artifacts = {}
    for sid in sequences:
        for prefix in PREFIXES:
            key = prefix+'-'+sid
            a = task.artifacts[key]
            artifacts[key] = dict(key=key, task_id=TASK, url=a.url,
                                  bytes=a.size, sha256=a.hash)
    return dict(kind='legacy_teacher_independent_registration_snapshot_v1',
                task_id=TASK, worker_id=task.data.last_worker, task_status=status,
                producer_report_used_as_platform_observation=False,
                observed_epoch=datetime.datetime.now(datetime.timezone.utc).timestamp(),
                artifacts=artifacts)


REMOTE = r'''
from pathlib import Path
import base64,contextlib,hashlib,importlib.util,io,json,runpy,sys,tempfile,urllib.request
p=json.load(sys.stdin)
class NoRedirect(urllib.request.HTTPRedirectHandler):
 def redirect_request(self,*a,**k):return None
root=Path(tempfile.mkdtemp(prefix='rbf-legacy-subset-preservation-'))
entry=root/'entry';entry.mkdir()
for name,encoded in p['entry'].items():
 assert Path(name).name==name
 (entry/name).write_bytes(base64.b64decode(encoded,validate=True))
checker=base64.b64decode(p['checker'],validate=True)
assert hashlib.sha256(checker).hexdigest()=='8098445cc6e63e14824ebafe2c423110d32d4ee96ae267ed2a19f6db636e59ba'
cp=root/'audit_registered_partial_targets.py';cp.write_bytes(checker)
module=base64.b64decode(p['binding_module'],validate=True)
assert hashlib.sha256(module).hexdigest()=='76a7a6e407432c62717e8bc590140239d243b2f609585cb16c6dcc79b41bd69c'
mp=root/'legacy_subset_registration_binding.py';mp.write_bytes(module)
opener=urllib.request.build_opener(NoRedirect());records=[];downloaded={};total=0
for sid in p['sequences']:
 quartet={}
 for prefix in ('execution','independent-targets','process','log'):
  key=prefix+'-'+sid;a=p['before']['artifacts'][key]
  assert type(a['bytes']) is int and 0<a['bytes']<=32*1024**2
  total+=a['bytes'];assert total<=128*1024**2
  assert a['url'].startswith('http://10.100.34.118:8081/')
  request=urllib.request.Request(a['url'],headers=p['headers'])
  with opener.open(request,timeout=90) as response:
   assert response.status==200 and response.headers.get('Content-Encoding','identity')=='identity'
   raw=response.read(a['bytes']+1)
  assert len(raw)==a['bytes'] and hashlib.sha256(raw).hexdigest()==a['sha256']
  path=root/key;path.write_bytes(raw)
  quartet[prefix]=dict(relative_path=key,bytes=len(raw),sha256=a['sha256'])
  downloaded[key]=dict(path=str(path),bytes=len(raw),sha256=a['sha256'])
 records.append(dict(sequence_id=sid,quartet=quartet))
snapshot=dict(kind='teacher3407_registered_partial_bytes_preservation_v1',
 task_id=p['before']['task_id'],final_completed_task_collection_still_required=True,
 full46_source_join_still_required=True,scientific_acceptance=False,
 sequences={sid:dict(quartet_complete=True,reported_sequence_matches=True,
 child_reports_success=True) for sid in p['sequences']},downloaded=downloaded)
sp=root/'snapshot.json';sp.write_text(json.dumps(snapshot))
# Flags above are required input fields, not evidence: the unchanged checker
# independently reads process/execution/report and enforces all original30 gates.
sys.argv=[str(cp),'--snapshot',str(sp),'--output',str(root/'checked')]
with contextlib.redirect_stdout(io.StringIO()):runpy.run_path(str(cp),run_name='__main__')
proof=root/'checked/unchanged-original30-partial-source-check.json'
files=[]
for name,path in [(key,root/key) for key in downloaded]+[
 ('unchanged-original30-partial-source-check.json',proof),('snapshot.json',sp)]:
 raw=path.read_bytes();files.append(dict(name=name,bytes=len(raw),
 sha256=hashlib.sha256(raw).hexdigest(),data=base64.b64encode(raw).decode()))
(root/'records.json').write_text(json.dumps(records))
print(json.dumps(dict(remote_root=str(root),records=records,files=files,
 original30_source_checks_executed=True,numerical_oracles_executed=False)))
'''

VERIFY = r'''
from pathlib import Path
import base64,hashlib,importlib.util,json,sys
p=json.load(sys.stdin);root=Path(p['remote_root'])
spec=importlib.util.spec_from_file_location('saved_subset_binding',root/'legacy_subset_registration_binding.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
assert m.digest(m.__file__)=='76a7a6e407432c62717e8bc590140239d243b2f609585cb16c6dcc79b41bd69c'
for row in p['saved_files']:
 raw=base64.b64decode(row['data'],validate=True)
 assert len(raw)==row['bytes'] and hashlib.sha256(raw).hexdigest()==row['sha256']
 original=root/('checked/'+row['name'] if row['name']=='unchanged-original30-partial-source-check.json' else row['name'])
 assert original.stat().st_size==len(raw) and m.digest(original)==row['sha256']
result=m.validate(p['records'],root,p['before'],p['after'],p['before']['worker_id'])
result.update(original30_source_check_report_saved_and_SHA_verified=True,
 all_saved_files_reverse_SHA_verified_on112=True,
 SDK_observations_supplied_by_readonly_collector=True,
 full_teacher_scientific_acceptance=False)
print(json.dumps(result))
'''


def remote(code, payload):
    run = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
                          'lbin@10.100.35.112', 'python3 -B -c '+shlex.quote(code)],
                         input=json.dumps(payload), capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sequences', required=True)
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    ids = a.sequences.split(',')
    assert 0<len(ids)<=45 and len(ids)==len(set(ids))
    assert all(len(sid)==4 and sid.isascii() and sid.isdigit() and sid!='0087' for sid in ids)
    out=a.output.absolute()
    assert out.is_relative_to('/Volumes/Data/test/recover-before-fuse')
    assert not out.exists() and out.parent.is_dir()
    assert not any(p.is_symlink() for p in (out,*out.parents))
    from clearml import Task
    from clearml.backend_api.session import Session
    task=Task.get_task(task_id=TASK)
    before=snapshot(task,ids)
    out.mkdir()
    (out/'first-attempt.json').write_text(json.dumps(dict(before=before,automatic_retry=False),indent=2))
    try:
        payload=dict(sequences=ids,before=before,
            headers=Session().add_auth_headers({'Accept-Encoding':'identity'}),
            entry={p.name:base64.b64encode(p.read_bytes()).decode() for p in ENTRY.iterdir()
                   if p.is_file() and p.suffix in ('.py','.json')},
            checker=base64.b64encode(CHECKER.read_bytes()).decode(),
            binding_module=base64.b64encode((HERE/'legacy_subset_registration_binding.py').read_bytes()).decode())
        received=remote(REMOTE,payload)
        for row in received['files']:
            name=row['name'];assert Path(name).name==name
            with (out/name).open('xb') as handle:handle.write(base64.b64decode(row['data'],validate=True))
            row['data']=base64.b64encode((out/name).read_bytes()).decode()
        after=snapshot(task,ids)
        # Preserve the real platform observation even if the remote binding rejects it.
        (out/'SDK-after.json').write_text(json.dumps(after,indent=2))
        checked=remote(VERIFY,dict(remote_root=received['remote_root'],records=received['records'],
                     before=before,after=after,saved_files=received['files']))
        (out/'complete-saved-subset-binding.json').write_text(json.dumps(checked,indent=2))
        print(json.dumps(dict(output=str(out),sequences=ids,full_teacher_scientific_acceptance=False)))
    except BaseException as error:
        with (out/'failure.json').open('x') as handle:
            json.dump(dict(error=str(error),automatic_retry=False,partial_outputs_preserved=True),handle)
        raise


if __name__=='__main__':main()
