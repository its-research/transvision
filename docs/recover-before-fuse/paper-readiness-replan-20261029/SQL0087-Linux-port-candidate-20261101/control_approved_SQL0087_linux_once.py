"""Use the existing unused SQL pair slot, held until112 is actually idle.
Mac performs metadata/byte transport only. No retry and no live task mutation.
"""
from pathlib import Path
import json,subprocess,shlex,base64,datetime,argparse
P=Path(__file__).absolute().parent;PLAN=P.parent
LEGACY=PLAN/'fresh-SQL-row-cache-reuse-20261030/full0087-pair-once-output'
AUTH=PLAN/'current-pending-requests-blanket-human-approval-20261101.json'
REMOTE=r'''
from pathlib import Path
import json,sys,hashlib,subprocess,shutil,datetime,base64
p=json.load(sys.stdin);parent=json.loads(base64.b64decode(p['original_authority_bytes'],validate=True))
assert parent['direct_human_reply']=='未授权的授权'
assert 'teacher3407_full0087_fresh_SQL_pair_once' in parent['approved_existing_request_ids']
assert parent['original_single_attempt_limits_retained'] is True and parent['no_Mac_computation_retained'] is True
root=Path('/home/lbin/rbf-approved-SQL0087-Linux-candidate-20261101');B=Path('/Volumes/Data/test/recover-before-fuse');relative=Path('local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/SQL0087-Linux-port-candidate-20261101');D=root/'namespace'/relative
def sha(q):return hashlib.sha256(q.read_bytes()).hexdigest()
assert sha(D/'full0087_pair_once.py')=='3a48a1b881228dcb0cfabae38bcff845ba647af1b8edb7a014cc2462a4c03e7a'
assert sha(D/'full0087-pair-preparation.json')=='e7fcde778f0200e39f307b6521b0a572a3bb2d288229c79d7f9df56b10e1af0d'
assert sha(D/'read_full0087_pair.py')=='0b68c4dfc0ecce4dcb8c9dd917abb386e1a31ec3af2f90076e4e8cf12a956571'
active=subprocess.check_output(['docker','ps','-q'],text=True).split()
if active:
 print(json.dumps(dict(at=datetime.datetime.now().astimezone().isoformat(),held_existing112_containers=True,active_container_ids=active,real_pair_attempt_consumed=False,new_resource_caps_or_GPU_masks=False)));raise SystemExit(0)
mem=int(next(r.split()[1] for r in Path('/proc/meminfo').read_text().splitlines() if r.startswith('MemAvailable:')))*1024
assert mem>8*1024**3 and shutil.disk_usage(root).free>1024**3
assert not (root/'actual-Linux-pair-launch.json').exists()
if not p['execute']:
 print(json.dumps(dict(at=datetime.datetime.now().astimezone().isoformat(),prepared_sources_passed=True,fresh112_idle_resource_gate_passed=True,real_pair_attempt_consumed=False)));raise SystemExit(0)
assert p['original_slot_claimed_on_Mac'] is True
grant=dict(kind='direct_human_full0087_fresh_SQL_pair_once_v1',approved=True,entry_sha256=sha(D/'full0087_pair_once.py'),preparation_sha256=sha(D/'full0087-pair-preparation.json'),output=str(B/'teacher3407-SQL0087-Linux-output-20261101/once'))
raw=(json.dumps(grant,indent=2)+'\n').encode();grant_path=D/'specific-approved-Linux-pair-once.json';assert not grant_path.exists();grant_path.write_bytes(raw)
out=root/'output-root';out.mkdir();anchor=root/'namespace/teacher3407-SQL0087-Linux-output-20261101';anchor.mkdir()
with (root/'original-approval-parent.json').open('xb') as f:f.write(base64.b64decode(p['original_authority_bytes'],validate=True))
lineage=dict(original_user_scope='teacher3407_full0087_fresh_SQL_pair_once',original_Mac_pair_entry_sha256='ee9f71ba89f566f198291c4a0b964cf5c162301e2cfc921eae3a747947ac6801',same_original_database_sha256='6fa8f386718155f26b7f5e1605633bd9f62cd7cd851285bbdc90830921ec04f9',actual_explicit_Linux_entry_sha256=grant['entry_sha256'],reason_for_explicit_remote_route='Later user instruction prohibits computation on Mac',old_runtime_not_masked=True,scope_events=20,scope_states=2773,scope_predictions=1261,ATOL_RTOL=[1e-8,1e-8],maximum_real_pair_attempts_across_legacy_and_Linux=1,formal_same_resource_comparison=False,teacher_switch_authorized_by_this_control=False)
with (root/'approval-lineage.json').open('x') as f:json.dump(lineage,f,indent=2)
cmd=['docker','run','--detach','--name','rbf-approved-teacher3407-SQL0087-Linux-pair-20261101','--restart=no','--pull=never','--gpus','all','--read-only','--network=none','--cap-drop=ALL','--security-opt=no-new-privileges','--user=1000:1000','--mount','type=bind,src='+str(root/'namespace')+',dst='+str(B)+',readonly','--mount','type=bind,src='+str(out)+',dst='+str(B/'teacher3407-SQL0087-Linux-output-20261101'),'--entrypoint','python','sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb','-B','-u',str(B/relative/'full0087_pair_once.py'),'--grant',str(B/relative/grant_path.name),'--grant-sha256',hashlib.sha256(raw).hexdigest()]
r=subprocess.run(cmd,capture_output=True,text=True);result=dict(at=datetime.datetime.now().astimezone().isoformat(),actual_launch_exit=r.returncode,container_id=r.stdout.strip(),stderr=r.stderr,entry_sha256=grant['entry_sha256'],grant_sha256=hashlib.sha256(raw).hexdigest(),original_global_once_slot_consumed=True,automatic_retry=False,Mac_computation=False)
with (root/'actual-Linux-pair-launch.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result));assert r.returncode==0,r.stderr
'''
ap=argparse.ArgumentParser();ap.add_argument('--execute-authorized-once',action='store_true');a=ap.parse_args()
if LEGACY.exists():
 owned=LEGACY/'ported-to112-original-slot-claim.json'
 assert owned.exists() and not (P/'actual-approved-Linux-pair-launch.json').exists(),'Original global SQL pair slot already consumed; do not duplicate'
 reserve=json.loads(owned.read_bytes())
 assert reserve['scope']=='teacher3407_full0087_fresh_SQL_pair_once' and reserve['same_global_one_attempt_slot'] is True
parent=AUTH.read_bytes()
def call(execute,claimed=False):
 r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],input=json.dumps(dict(original_authority_bytes=base64.b64encode(parent).decode(),execute=execute,original_slot_claimed_on_Mac=claimed)),capture_output=True,text=True,timeout=45)
 assert r.returncode==0,r.stderr
 return json.loads(r.stdout)
observed=call(False)
if observed.get('held_existing112_containers') or not a.execute_authorized_once:
 with (P/('idle-resource-observation-'+datetime.datetime.now().strftime('%Y%m%dT%H%M%S%f')+'.json')).open('x') as f:json.dump(observed,f,indent=2)
 print(json.dumps(observed));raise SystemExit(0)
if not LEGACY.exists():
 LEGACY.mkdir()
 with (LEGACY/'ported-to112-original-slot-claim.json').open('x') as f:json.dump(dict(at=datetime.datetime.now().astimezone().isoformat(),scope='teacher3407_full0087_fresh_SQL_pair_once',original_approval=str(AUTH),same_global_one_attempt_slot=True,Mac_computation=False),f,indent=2)
result=call(True,True)
if result.get('held_existing112_containers'):
 with (P/('idle-resource-race-hold-'+datetime.datetime.now().strftime('%Y%m%dT%H%M%S%f')+'.json')).open('x') as f:json.dump(result,f,indent=2)
 print(json.dumps(result));raise SystemExit(0)
with (P/'actual-approved-Linux-pair-launch.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
