"""Fail-closed one-attempt Linux qualification then preserved 3090 replacement.

Default validate mode is offline. Mutations require an explicit command plus
--execute, sealed release, exact publication grant/readback, and all prerequisites.
Ambiguous clone/enqueue/stop outcomes resume only the same recorded operation.
"""
from pathlib import Path
import argparse,ast,datetime,fcntl,hashlib,json,os,re,sys
from preserve_registered_and_logs import ref,verify_ref,sha,safe_url,preserve,validate_snapshot
P=Path(__file__).resolve().parent
OLD='8c007e2ab4a84fc0985ddbf0cfedf94b'
BASE_SHA='b39feb297d004c178077d46e67f3d3622f9b418c4969c345de71f9caf24a28be'
IMAGE='gitlab.zhht.ai.com:5000/aitech/ultralytics_rfdetr@sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
MODES={'qualify':'linux_full0087_qualification','replace':'remaining45'}
ROUTES={
 'qualify':dict(host='ubuntu26-2',queue='fba9d89ec29e485a9f35df12dd7639ad',other_queue='9f096a047a6c426fae3650186aebd8ff',target_sets=[[0,1,2,3],[4,5,6,7]]),
 'replace':dict(host='10.100.34.27-3090',queue='f599c282a8a848d1a0c8d47519a679c3',other_queue='a42b106a00ce4ac09a42454df7541e89',target_sets=[list(range(8))])}

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(path):return json.loads(Path(path).read_bytes())
def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False)
def atomic(path,value):
 path=Path(path);tmp=path.with_name(path.name+'.writing')
 with tmp.open('x') as stream:
  json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())
 os.replace(tmp,path)
def read_bound(spec):return read(verify_ref(spec))

def validate_local_pair(spec):
 pair=read_bound(spec)
 assert pair['source_bound_local_optimization_control_qualified']
 assert pair['all_seven_source_members_fully_SHA_verified'] and pair['all_control_artifacts_fully_SHA_verified']
 assert pair['numeric_functions_recomputed_for_every_candidate'] and pair['semantic_ATOL_RTOL']==[1e-8,1e-8]
 assert not pair['full46_accepted'] and not pair['same_resource_isolated_three_repeat_benchmark']
 assert set(pair['phases'])=={'numeric','trajectory'}
 for phase in pair['phases'].values():
  assert phase['events']==20 and phase['labels']==17307
  assert phase['all_label_result_digests_byte_equal'] and phase['all_frozen_summary_values_equal_except_elapsed']
 assert 0<pair['two_phase_candidate_wall_seconds']<pair['two_phase_baseline_wall_seconds'], 'No observed end-to-end improvement'
 for value in pair['evidence']:verify_ref(value)
 return pair

def validate_published(asset):
 safe_url(asset['url']);assert len(asset['sha256'])==64 and asset['bytes']>0
 file=verify_ref(asset['complete_file_readback']);assert file.stat().st_size==asset['bytes'] and sha(file)==asset['sha256']
 record=read_bound(asset['publication_receipt'])
 assert record['url']==asset['url'] and record['sha256']==asset['sha256']
 assert record.get('bytes',record.get('size'))==asset['bytes']
 assert record.get('all_bytes_SHA_read_back') or record.get('stage')=='full_SHA_readback_passed'
 return record

def validate_bootstrap_binding(release):
 source=verify_ref(release['bootstrap']).read_text();tree=ast.parse(source);constants={}
 for node in tree.body:
  if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
   try:constants[node.targets[0].id]=ast.literal_eval(node.value)
   except (ValueError,TypeError):pass
 pins=constants['PINS']
 assert pins['overlay_sha256']==release['optimized_overlay']['sha256'] and pins['overlay_bytes']==release['optimized_overlay']['bytes']
 assert pins['manifest_sha256']==release['candidate_manifest']['sha256']
 assert constants['OLD']==OLD and constants['IMAGE']==IMAGE and constants['BASE_SHA']==BASE_SHA
 assert constants['BASE_BYTES']==release['original_input']['bytes'] and constants['RESERVE']==454501766510
 by_name={Path(value['path']).name:value for value in release['entry_sources']}
 assert set(pins['overlay_files'])==set(by_name)
 for name,spec in pins['overlay_files'].items():
  value=by_name[name];verify_ref(value)
  assert spec=={k:value[k] for k in ('bytes','sha256')}
 return pins

def validate_physical_identity(release):
 reference=read_bound(release['physical_identity_reference'])
 assert reference['kind']=='teacher3407_explicit_two_basis_physical_identity_reference_v2'
 actual=release['physical_identity_by_mode'];assert set(actual)==set(MODES)
 assert actual==reference['physical_identity_by_mode'],'Physical basis/map differs from source evidence'
 for mode in MODES:
  item=actual[mode]
  basis='whole_host_inventory_index_uuid' if mode=='qualify' else 'device_minor'
  key='expected_host_index_uuid' if mode=='qualify' else 'expected_host_uuid_by_minor'
  other='expected_host_uuid_by_minor' if mode=='qualify' else 'expected_host_index_uuid'
  assert item['basis']==basis and other not in item
  mapping=item[key];assert set(mapping)==set(map(str,range(8)))
  assert len(set(mapping.values()))==8 and all(re.fullmatch(r'GPU-[0-9a-fA-F-]{36}',v) for v in mapping.values())
  for name,value in item.items():
   if name.endswith('_ref'):verify_ref(value)
  if mode=='qualify':
   assert item['indices_are_DeviceMinor'] is False and item['host_DeviceMinor_mapping_available'] is False
   assert item['whole_eight_inventory_verified']
 return actual

def physical_authorization(release,mode):
 item=validate_physical_identity(release)[mode]
 key='expected_host_index_uuid' if mode=='qualify' else 'expected_host_uuid_by_minor'
 return dict(physical_identity_basis=item['basis'],physical_identity_source_sha256=release['physical_identity_reference']['sha256'],**{key:item[key]})

def validate_release(path):
 release=read(path)
 assert release['kind']=='teacher3407_optimized_restart_release_v1' and release['sealed_for_execution'] is True
 for name in ('dispatch_once.py','preserve_registered_and_logs.py','collect_linux_qualification.py','qualification_artifact_checks.py'):
  assert release['local_execution_sources'][name]==ref(P/name)
 assert re.fullmatch('[a-zA-Z0-9_-]{8,96}',release['release_id'])
 assert release['old_task_id']==OLD and release['frozen_image']==IMAGE
 auth=read_bound(release['direct_authorization'])
 assert auth['old_task']==OLD and auth['approved_optimization_and_replacement']
 assert auth['parallel_sequences']==8 and auth['CUDA_disabled']
 assert not release['automatic_retry'] and release['parallel_sequences']==8 and release['CUDA_disabled']
 assert release['resource_contract']==dict(min_available_CPU=8,min_available_RAM_bytes=64*1024**3,min_free_disk_bytes=700*1024**3,teacher_reserve_bytes=454501766510,per_sequence_BLAS_threads=1)
 assert release['routes']==ROUTES
 assert release['qualification_resource_contract']==dict(min_available_CPU=1,min_available_RAM_bytes=2*1024**3,min_free_disk_bytes=10*1024**3)
 validate_physical_identity(release)
 verify_ref(release['bootstrap']);verify_ref(release['candidate_manifest']);verify_ref(release['source_materialization'])
 for value in release['entry_sources']:verify_ref(value)
 validate_bootstrap_binding(release)
 assert release['original_input']['sha256']==BASE_SHA
 validate_published(release['original_input']);validate_published(release['optimized_overlay'])
 # A new code bundle publication is a separate human scope, never inferred from retry authority.
 pub=read_bound(release['publication_authorization'])
 assert pub['approved_publish_and_full_SHA_readback'] and pub['destination']=='http://10.100.34.118:8081'
 assert pub['approved'] is True and pub['direct_human_reply_received'] is True
 assert pub['scope']=='teacher3407_3090_optimized_overlay_publication_once' and pub['publication_count']==1
 assert pub['package_sha256']==release['optimized_overlay']['sha256'] and pub['package_bytes']==release['optimized_overlay']['bytes']
 validate_local_pair(release['local_pair_acceptance'])
 assert release['linux_qualification']['artifact_key']=='linux-full0087-qualified'
 assert release['linux_qualification']['receipt_path']
 return release

def check_idle(api,route,now_utc=None):
 now_utc=now_utc or datetime.datetime.now(datetime.timezone.utc)
 workers=api('workers','get_all',{'last_seen':120})['workers']
 host=route['host'];sets=[list(range(8)),[0,1,2,3],[4,5,6,7]]
 expected={host+':gpu'+','.join(map(str,indices)) for indices in sets}
 rows=[w for w in workers if w['id'].startswith(host+':gpu')]
 assert {w['id'] for w in rows}==expected,'Need all three current 4/8-worker bindings'
 for worker in rows:
  assert not worker.get('task'),'Physical GPU intersection occupied'
  age=(now_utc-datetime.datetime.fromisoformat(worker['last_activity_time'].replace('Z','+00:00'))).total_seconds()
  assert 0<=age<120,'Stale worker'
 for q in [route['queue'],route['other_queue']]:
  assert not api('queues','get_by_id',{'queue':q})['queue'].get('entries'),'Host queue is not empty'
 owners={w['id'] for w in workers if any(q['id']==route['queue'] for q in w.get('queues',[]))}
 allowed={host+':gpu'+','.join(map(str,indices)) for indices in route['target_sets']}
 assert owners==allowed,'Queue has unexpected or missing physical consumers'
 return dict(at=now_utc.isoformat(),idle_workers=sorted(expected),queue_consumers=sorted(owners),queue=route['queue'],whole_host_physical_intersection_checked=True)

def validate_linux_receipt(release,qstate,task):
 receipt_path=Path(release['linux_qualification']['receipt_path']);receipt=read(receipt_path)
 assert receipt['kind']=='teacher3407_linux_qualification_complete_readback_v1'
 assert receipt['task_id']==qstate['task_id']==task.id and str(task.status)=='completed'
 assert receipt['release_sha256']==qstate['release_sha256']
 assert receipt['all_registered_artifacts_SHA_read_back'] and receipt['all_qualification_checks_passed']
 assert receipt['local_evidence_consistency_verified'] and receipt['four_label_digest_files_directly_compared']
 assert receipt['all_paired_evidence_found_and_SHA_equal'] and receipt['actual_run_mixed_report_matches_paired_summaries']
 local=read_bound(receipt['local_evidence_check']);verify_ref(local['checker'])
 assert local['kind']=='teacher3407_linux_downloaded_bytes_and_report_comparison_v1' and local['all_passed']
 assert local['four_label_digest_files_directly_compared'] and local['digest_file_count']==4
 assert local['all_paired_evidence_found_and_SHA_equal'] and local['actual_run_mixed_report_matches_paired_summaries']
 assert local['numeric_oracle_executed'] is False
 snapshot=validate_snapshot(verify_ref(receipt['snapshot']),task.id,'linux_qualification')
 key=release['linux_qualification']['artifact_key'];assert key in snapshot['artifacts']
 report_ref=receipt['qualified_report'];assert report_ref==snapshot['artifacts'][key]
 report=read_bound(report_ref);artifact=task.artifacts[key]
 assert artifact.hash==report_ref['sha256'] and artifact.size==report_ref['bytes']
 assert artifact.url==snapshot['registered_specs'][key]['url']
 assert report['kind']=='teacher3407_full0087_linux_paired_qualification_v1'
 assert report['task_id']==task.id and report['passed'] and report['paired_digest_and_reports_exact']
 assert report['events']==20 and report['labels']==17307 and report['semantic_ATOL_RTOL']==[1e-8,1e-8]
 assert report['actual_run_mixed_entry_qualified'] and report['factor_rows']==442 and report['factor_ATOL_RTOL']==[1e-4,1e-4]
 actual=report['actual_run_mixed_report']
 assert any(v['sha256']==actual['sha256'] and v['bytes']==actual['bytes'] for v in snapshot['artifacts'].values()),'Actual production entry report not fully read back'
 assert report['frozen_image']==release['frozen_image']
 assert report['candidate_manifest_sha256']==release['candidate_manifest']['sha256']
 assert report['candidate_overlay_sha256']==release['optimized_overlay']['sha256']
 assert report['local_pair_prerequisite_sha256']==release['local_pair_acceptance']['sha256']
 assert report['numerical_attempt_count']==1 and report['scientific_full46_qualified'] is False
 assert receipt['paired_readback_sha256']==report['paired_readback_sha256']
 assert any(v['sha256']==report['paired_readback_sha256'] for v in snapshot['artifacts'].values())
 from qualification_artifact_checks import independently_compare_downloaded
 paired=read_bound(next(v for v in snapshot['artifacts'].values() if v['sha256']==report['paired_readback_sha256']))
 assert independently_compare_downloaded(snapshot,paired,report)==local
 return dict(receipt=ref(receipt_path),report=report_ref,task_id=task.id,url=artifact.url,key=key)

def clone_identity(task,release,name):
 task.reload();assert task.id!=OLD and task.name==name
 data=task.data.to_dict();assert (data.get('container') or {}).get('image')==release['frozen_image']
 assert str(task.status)=='created','Existing launched/failed attempt must not be reused as new clone'
 return task

def obtain_task(Task,api,release,state,state_path,mode):
 """At most one clone request. Unknown outcomes are resolved by exact unique name."""
 name=state['task_name']
 if state.get('task_id'):return Task.get_task(task_id=state['task_id'])
 if state.get('create_requested_at'):
  matches=api('tasks','get_all',{'name':'^'+re.escape(name)+'$','only_fields':['id','name','created'],'page_size':100}).get('tasks',[])
  assert len(matches)==1,'Unknown clone outcome: cannot prove one task; do not create again'
  task=clone_identity(Task.get_task(task_id=matches[0]['id']),release,name)
  created=task.data.to_dict().get('created');assert created
  created_at=datetime.datetime.fromisoformat(str(created).replace('Z','+00:00'))
  requested=datetime.datetime.fromisoformat(state['create_requested_at'])
  assert created_at>=requested-datetime.timedelta(seconds=5),'Task predates this exact request'
 else:
  old=Task.get_task(task_id=OLD);old.reload()
  assert (old.data.to_dict().get('container') or {}).get('image')==release['frozen_image']
  assert hashlib.sha256((old.data.script.diff or '').encode()).hexdigest()==release['old_script_sha256']
  state['create_requested_at']=now();state['stage']='create_requested';atomic(state_path,state)
  task=Task.clone(source_task=old,name=name)
  clone_identity(task,release,name)
 state.update(task_id=task.id,stage='created');atomic(state_path,state);return task

def configure_once(task,api,release,state,state_path,mode,linux_proof=None,preservation=None):
 if state.get('configured'):
  task.reload();assert hashlib.sha256((task.data.script.diff or '').encode()).hexdigest()==release['bootstrap']['sha256'];return
 assert str(task.status)=='created'
 source=verify_ref(release['bootstrap']).read_text();script=task.data.script.to_dict()
 script.update(repository='',working_dir='.',entry_point='teacher3090_optimized_bootstrap.py',diff=source)
 api('tasks','edit',{'task':task.id,'script':script})
 auth=dict(kind='teacher3407_optimized_one_execution_authorization_v1',old_task=OLD,mode=MODES[mode],execution_count=1,
           bootstrap_sha256=release['bootstrap']['sha256'],candidate_overlay_sha256=release['optimized_overlay']['sha256'],
           candidate_manifest_sha256=release['candidate_manifest']['sha256'],local_pair_prerequisite_sha256=release['local_pair_acceptance']['sha256'],
           direct_authorization_sha256=release['direct_authorization']['sha256'],CUDA_disabled=True,parallel_sequences=8 if mode=='replace' else 1,automatic_retry=False,
           frozen_image=release['frozen_image'],eligible_workers=[ROUTES[mode]['host']+':gpu'+','.join(map(str,v)) for v in ROUTES[mode]['target_sets']],
           source_input_unchanged=True,
           semantic_ATOL_RTOL=[1e-8,1e-8],factor_ATOL_RTOL=[1e-4,1e-4],semantic_atol=1e-8,semantic_rtol=1e-8,factor_atol=1e-4,factor_rtol=1e-4,
           resource_contract=release['resource_contract'] if mode=='replace' else release['qualification_resource_contract'])
 auth.update(physical_authorization(release,mode))
 encoded=canonical(auth)
 params={'General/mode':MODES[mode],'General/input_url':release['original_input']['url'],'General/input_sha256':BASE_SHA,
         'General/optimized_overlay_url':release['optimized_overlay']['url'],'General/optimized_overlay_sha256':release['optimized_overlay']['sha256'],
         'General/human_authorization_json':encoded,'General/human_authorization_sha256':hashlib.sha256(encoded.encode()).hexdigest()}
 if mode=='replace':
  assert linux_proof and preservation
  params.update({'General/linux_qualification_task_id':linux_proof['task_id'],
    'General/linux_qualification_artifact_key':linux_proof['key'],
    'General/linux_qualification_sha256':linux_proof['report']['sha256'],
    'General/linux_qualification_bytes':linux_proof['report']['bytes'],'General/linux_qualification_url':linux_proof['url'],
    'General/predecessor_preservation_json':canonical(preservation),
    'General/predecessor_preservation_sha256':hashlib.sha256(canonical(preservation).encode()).hexdigest()})
 task.set_parameters(params);task.output_uri='http://10.100.34.118:8081'
 task.set_tags(['teacher3407','optimized-jumps-once','CPU-only','no-automatic-retry','release-'+release['release_id']])
 task.reload();assert task.data.script.diff==source
 assert task.data.to_dict()['container']['image']==release['frozen_image']
 assert task.get_parameters()=={k:str(v) for k,v in params.items()}
 state.update(stage='configured',configured=True,parameters_sha256=hashlib.sha256(canonical(params).encode()).hexdigest());atomic(state_path,state)

def enqueue_once(task,Task,api,release,state,state_path,mode):
 task.reload();status=str(task.status);queue=ROUTES[mode]['queue']
 if state.get('enqueue_requested_at'):
  if status in ('queued','in_progress','completed','failed','stopped'):
   state.update(stage='attempt_observed',status=status);atomic(state_path,state);return
  entries=api('queues','get_by_id',{'queue':queue})['queue'].get('entries') or []
  if any((e.get('task') or e.get('id'))==task.id for e in entries):
   state.update(stage='queued_same_task_observed');atomic(state_path,state);return
  raise RuntimeError('Enqueue outcome unknown; no duplicate enqueue or clone')
 assert status=='created'
 state['pre_enqueue_resources']=check_idle(api,ROUTES[mode]);state['enqueue_requested_at']=now();state['stage']='enqueue_requested';atomic(state_path,state)
 Task.enqueue(task,queue_id=queue);task.reload();state.update(stage='submitted',status=str(task.status));atomic(state_path,state)

def main():
 parser=argparse.ArgumentParser();parser.add_argument('command',choices=['validate','qualify','replace']);parser.add_argument('--release',type=Path,default=P/'release.json');parser.add_argument('--execute',action='store_true');a=parser.parse_args()
 assert not sys.flags.optimize
 release=validate_release(a.release);release_ref=ref(a.release)
 if a.command=='validate':
  assert not a.execute;print(json.dumps(dict(offline_release_valid=True,release=release_ref,remote_changed=False)));return
 assert a.execute,'Explicit --execute required for reviewed dispatch'
 from clearml import Task
 from clearml.backend_api.session import Session
 session=Session()
 def api(service,action,payload):
  response=session.send_request(service,action,json=payload);response.raise_for_status();body=response.json();assert body['meta']['result_code']==200;return body['data']
 with (P/'dispatch.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  state_path=P/(a.command+'-state.json')
  if state_path.exists():
   state=read(state_path);assert state['release_sha256']==release_ref['sha256']
  else:
   state=dict(kind='teacher3407_optimized_once_dispatch_state_v1',at=now(),release_sha256=release_ref['sha256'],mode=MODES[a.command],
              task_name='teacher3407-'+release['release_id']+'-'+a.command,task_id=None,stage='not_started',automatic_retry=False,
              source_sha256=release['bootstrap']['sha256'],overlay_sha256=release['optimized_overlay']['sha256'],
              manifest_sha256=release['candidate_manifest']['sha256'],original_input_sha256=BASE_SHA,
              source_family='3090_jumps_once',predecessor=OLD,parallel_sequences=8 if a.command=='replace' else 1,CUDA_disabled=True)
   atomic(state_path,state)
  proof=preservation=None
  if a.command=='replace':
   qstate=read(P/'qualify-state.json');assert qstate['release_sha256']==state['release_sha256'] and qstate['task_id']
   qtask=Task.get_task(task_id=qstate['task_id']);qtask.reload();proof=validate_linux_receipt(release,qstate,qtask)
   old=Task.get_task(task_id=OLD);old.reload();root=P/'old-task-preservation'
   if not state.get('pre_stop_snapshot'):
    before=preserve(old,api,session,root/'before-stop','pre_stop',release['old_script_sha256'],release['frozen_image'])
    assert not before['added_during_snapshot'],'Artifact set changed; inspect before authorized stop'
    state['pre_stop_snapshot']=ref(root/'before-stop/snapshot-complete.json');atomic(state_path,state)
   validate_snapshot(verify_ref(state['pre_stop_snapshot']),OLD,'pre_stop')
   old.reload()
   if not state.get('stop_requested_at') and str(old.status) in ('completed','failed','stopped'):
    raise RuntimeError('Predecessor terminal before this stop request; preserve and reconcile, no automatic replacement')
   if str(old.status) not in ('stopped','completed','failed'):
    if not state.get('stop_requested_at'):
     state.update(stop_requested_at=now(),stage='stop_requested',linux_qualified_before_stop=proof);atomic(state_path,state)
     api('tasks','stop',{'task':OLD,'force':False,'status_reason':'Direct human authorized optimized teacher replacement after complete local and Linux qualification and preservation'})
    old.reload()
    if str(old.status) not in ('stopped','completed','failed'):
     print(json.dumps(dict(stage='waiting_same_stop_request',old_task=OLD,status=str(old.status),new_task_started=False)));return
   if not state.get('post_stop_snapshot'):
    after=preserve(old,api,session,root/'after-stop','post_stop',release['old_script_sha256'],release['frozen_image'])
    assert not after['added_during_snapshot'],'Terminal artifact set changed; preserve before replacement'
    state['post_stop_snapshot']=ref(root/'after-stop/snapshot-complete.json');atomic(state_path,state)
   validate_snapshot(verify_ref(state['post_stop_snapshot']),OLD,'post_stop')
   preservation=dict(kind='teacher3407_predecessor_two_snapshot_preservation_v1',task_id=OLD,old_task=OLD,old_task_id=OLD,old_task_stopped=True,
     registered_evidence_preserved=True,complete_logs_preserved=True,pre_stop=state['pre_stop_snapshot'],post_stop=state['post_stop_snapshot'],
     stop_requested_under_direct_user_authority=bool(state.get('stop_requested_at')),predecessor_terminal_status=str(old.status),
     unregistered_workdir_fully_archived=False,linux_qualification=proof,automatic_retry=False)
   state['preservation']=preservation;atomic(state_path,state)
  # Every full attempt starts only after predecessor terminal and both complete snapshots.
  if not state.get('task_id') and not state.get('create_requested_at'):state['pre_create_resources']=check_idle(api,ROUTES[a.command]);atomic(state_path,state)
  task=obtain_task(Task,api,release,state,state_path,a.command)
  configure_once(task,api,release,state,state_path,a.command,proof,preservation)
  enqueue_once(task,Task,api,release,state,state_path,a.command)
  print(json.dumps(dict(stage=state['stage'],task_id=state['task_id'],status=state.get('status'),mode=state['mode'],automatic_retry=False)))
if __name__=='__main__':main()
