"""Prepare/check sources and existing bytes on112; no model, oracle or Docker run."""
from pathlib import Path
import base64
import json
import shlex
import subprocess

HERE=Path(__file__).absolute().parent
NAMES=['run_mixed_teacher_single_pass.py','single_pass_sequence_executor.py','single_pass_report_contract.py',
    'guarded_single_pass.py','mixed_single_pass_cohort_reader.py','single_pass_supervised_process_contract.py',
    'supervise_single_pass_sequence.py','read_native0087_qualification.py','independent_readback.py',
    'native0087_qualification_once.py']
REMOTE=r'''
from pathlib import Path
import ast,base64,hashlib,json,shutil,sys,datetime
p=json.load(sys.stdin)
root=Path('/home/lbin/rbf-native0087-full-entry-preparation-20261102');root.mkdir(exist_ok=False)
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(4*1024**2),b''):h.update(block)
 return h.hexdigest()
try:
 candidate=root/'candidate';candidate.mkdir();base=root/'base';base.mkdir()
 for name,encoded in p['sources'].items():
  assert Path(name).name==name
  b=base64.b64decode(encoded,validate=True);compile(b,name,'exec');(candidate/name).write_bytes(b)
 oldroot=Path('/tmp/rbf-teacher3407-0036-source-readback-v3qjzub9/entry')
 fixture=Path('/home/lbin/rbf-mixed-single-pass-driver-source-controls-20261102/source-lock-software-fixture.json')
 prior=json.loads(fixture.read_bytes());assert len(prior['base_files'])==19
 for name,pin in prior['base_files'].items():
  assert Path(name).name==name and sha(oldroot/name)==pin
  shutil.copyfile(oldroot/name,base/name);assert sha(base/name)==pin
 new_names=['run_mixed_teacher_single_pass.py','single_pass_sequence_executor.py','single_pass_report_contract.py','guarded_single_pass.py']
 closure=dict(prior,new_sources={name:sha(candidate/name) for name in new_names})
 lock=candidate/'source-lock.json';lock.write_text(json.dumps(closure,indent=2)+'\n')
 # Source import only; do not invoke any main or numerical/native function.
 sys.path.insert(0,str(candidate));import run_mixed_teacher_single_pass as driver
 assert driver.source_lock(lock,sha(lock),base)==closure
 original=driver.load_base(base);data=original.read_manifest(base/'candidate-input-manifest.json',
  '235690ce3e619606add1c7ebd8a09f8d2e107e321f53e9d0e0829943891d0120')
 row=next(r for r in data['rows'] if r['sequence_id']=='0087')
 archive=Path('/home/lbin/rbf-teacher-numeric0087-reference-complete-20261028/archives')/row['source_task']/(row['artifact']+'.tar.gz')
 assert archive.stat().st_size==row['archive_bytes']==38252385 and sha(archive)==row['archive_sha256']
 runtime=Path('/home/lbin/rbf-teacher-source-load-restored-20261027T1246/base/runtime-and-references.tar.gz')
 assert sha(runtime)=='c2f672f4ffcbf1ea5705a1049695e50162e0e4501e3d7dc4f7db415d8e08e619'
 references=Path('/home/lbin/rbf-teacher-numeric0087-reference-complete-20261028/references')
 assert sorted(q.name for q in references.iterdir() if q.is_file())==['manifest.json']+['reference-%02d.bin'%i for i in range(10)]
 baseline=Path('/home/lbin/rbf-teacher-single-numeric-pass-source-candidate-20261102/output/once')
 import read_native0087_qualification as reader
 for name,pin in reader.BASELINE.items():assert sha(baseline/name)==pin
 for phase in ('baseline-numeric','baseline-trajectory','candidate'):
  for suffix,pin in [('requests',reader.REQUEST_SHA),('results',reader.RESULT_SHA)]:
   q=baseline/(phase+'-'+suffix+'.bin');assert q.stat().st_size==553824 and sha(q)==pin
 inputs={'/input/runtime-and-references.tar.gz':sha(runtime),
  '/archives/'+row['source_task']+'/'+row['artifact']+'.tar.gz':sha(archive)}
 for q in references.iterdir():
  assert q.is_file() and not q.is_symlink();inputs['/references/'+q.name]=sha(q)
 for name in [*reader.BASELINE,*[phase+'-'+suffix+'.bin' for phase in ('baseline-numeric','baseline-trajectory','candidate') for suffix in ('requests','results')]]:
  inputs['/baseline/'+name]=sha(baseline/name)
 for name,pin in reader.PINS.items():assert sha(candidate/name)==pin
 plan=dict(scope='teacher3407_native_source_factor_full0087_entry_qualification_once',
  container_image=driver.IMAGE,input_manifest_SHA256=reader.MANIFEST_SHA,
  qualification_sources={q.name:sha(q) for q in candidate.iterdir() if q.is_file()},
  base_sources=prior['base_files'],input_files=inputs,driver_source_lock_SHA256=sha(lock))
 path=root/'qualification-input-lock.json';path.write_text(json.dumps(plan,indent=2)+'\n')
 result=dict(at=datetime.datetime.now().astimezone().isoformat(),remote_root=str(root),
  qualification_plan_SHA256=sha(path),qualification_plan=plan,
  existing_source_paths=dict(base=str(base),candidate=str(candidate),runtime=str(runtime),archive_root=str(archive.parents[1]),
    references=str(references),baseline=str(baseline)),
  original19_sources_and_current_manifest_verified=True,existing_archive_runtime_and_reference_files_full_SHA_read=True,
  sealed_original_label_stream_SHA_read=True,actual_source_native_or_factor_oracles_executed=False,
  actual_container_or_child_launched=False,qualification_attempts_consumed=0,
  separate_specific_qualification_authorization_still_required=True,live_Task_modified=False)
 (root/'preparation.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
except BaseException as error:
 (root/'failure.json').write_text(json.dumps(dict(failure_type=type(error).__name__,automatic_retry=False)))
 raise
'''

def main():
    payload=dict(sources={name:base64.b64encode((HERE/name).read_bytes()).decode() for name in NAMES})
    r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112',
        'python3 -B -c '+shlex.quote(REMOTE)],input=json.dumps(payload),capture_output=True,text=True)
    with (HERE/'native0087-full-entry-preparation-execution.json').open('x') as f:
        json.dump(dict(exit=r.returncode,stderr=r.stderr),f)
    assert r.returncode==0,r.stderr
    with (HERE/'native0087-full-entry-preparation-on112.json').open('x') as f:f.write(r.stdout+'\n')
    value=json.loads(r.stdout)
    print(json.dumps({k:value[k] for k in ('remote_root','qualification_plan_SHA256',
        'original19_sources_and_current_manifest_verified','existing_archive_runtime_and_reference_files_full_SHA_read',
        'actual_container_or_child_launched','qualification_attempts_consumed')}))

if __name__=='__main__':main()
