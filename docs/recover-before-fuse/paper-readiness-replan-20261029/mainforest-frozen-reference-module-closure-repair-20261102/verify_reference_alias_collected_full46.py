"""Independent local source/input/mixed-semantic receipt verification.
Consumes only fully SHA-readback metadata; never replays models or mutates tasks.
Acceptance is the supplied seed2027 train cohort, never all A–K or paper results.
"""
from pathlib import Path
import hashlib,json,sys,tarfile,uuid
JOB_SHA='da312c03a7bab0619d15e2fbe504399cd17bdd2e9000ed134ff4f97b6d599b4f'
OLD_SHA='979dd0ea38489215b487297ae554b1bdf6147543c51e1c98c29447f921660e53'
GPU_IDS={'4c2f5864-985f-a768-63f4-8e018a8722fb','decfb0b5-3433-6a46-d51f-e3e295928133','fb345e2e-e231-9037-fbd3-ba0218db9997','fca4bf43-c561-4454-5a83-74680cf58784'}
TEACHER_GPU_IDS={'34b2e1f1-f1e9-9b47-b959-25a229ad3f8c','61cda1ee-cb79-9c9c-16fe-8e77bc60c51f','805b5ff4-452d-24ef-5ceb-cf0531a9e6dc','1127a71f-f719-b690-0ba8-964a5aae51a1'}
BASE=Path('/Volumes/Data/test/recover-before-fuse')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for block in iter(lambda:f.read(4*1024**2),b''):h.update(block)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def canonical(v):return str(uuid.UUID(str(v).removeprefix('GPU-')))
def validate_published_job(job,archive):
 assert sha(archive)==JOB_SHA
 seen=set()
 with tarfile.open(archive,'r|gz') as ar:
  for member in ar:
   assert member.isfile() and member.name not in seen and '..' not in Path(member.name).parts and not Path(member.name).is_absolute()
   data=ar.extractfile(member).read();path=job/member.name
   assert not path.is_symlink() and path.stat().st_size==len(data) and sha(path)==hashlib.sha256(data).hexdigest();seen.add(member.name)
 pins=read(job/'source-pins.json');assert seen==set(pins)|{'source-pins.json'}
 for name,pin in pins.items():assert sha(job/name)==pin
 return pins


def validate_collected_worker(task_id,resources):
 front='10.100.34.18-A100:gpu0,1,2,3';rear='10.100.34.18-A100:gpu4,5,6,7';eight='10.100.34.18-A100:gpu0,1,2,3,4,5,6,7'
 groups={front:TEACHER_GPU_IDS,rear:GPU_IDS}
 selected=resources['selected_worker'];assert selected in groups
 reserved=rear if selected==front else front
 assert resources['reserved_A100_worker']==reserved
 assert resources['legacy_teacher_reserved_field_role']=='opposite_A100_group_reservation_not_current_teacher_binding'
 assert {canonical(x) for x in resources['reserved_A100_physical_UUIDs']}==groups[reserved]
 rows=resources['observed_A100_workers'];assert len(rows)==3
 observed={r['worker']:r['task'] for r in rows};assert set(observed)=={front,rear,eight}
 assert observed[selected]==task_id and not observed[eight]
 return groups[selected],groups[reserved]

def validate_module_preflight(bootstrap,pins):
 proof=bootstrap['module_import_preflight']
 assert type(proof['exit']) is int and proof['exit']==0
 assert proof['stderr']=='' and proof['numerical_or_model_inputs_supplied'] is False
 names=['oracle.py','frozen_cpu_reference.py','independent_batched_history.py','full_sequence_GPU_candidate.py','bulk_kernel_candidate.py','qualify_bulk_full_sequence_module_fix.py']
 assert proof['source_files']=={n:pins['cuda-fresh/'+n] for n in names}
 assert proof['source_files']['oracle.py']==proof['source_files']['frozen_cpu_reference.py']=='46d5f6b474202961077e43f9c572f6ecfb0a98e992e9f4b19fcd37cccfce1c58'
 observed=json.loads(proof['stdout'])
 assert observed['only_module_import_and_source_checks'] is True
 assert observed['original_CPU_reference_loaded'] is True
 assert observed['GPU_or_model_or_database_math_executed'] is False
 assert observed['full_numeric_acceptance'] is False
 return proof

def verify_collected(*,task_id,job,job_archive,metadata,index,request,request_sha256,bootstrap,resources,namespace,producer_artifacts):
 assert not sys.flags.optimize
 job=Path(job);metadata=Path(metadata);pins=validate_published_job(job,job_archive)
 validate_module_preflight(bootstrap,pins)
 assert request['attempt_id']==task_id and request['source_pins']==pins
 assert request['producer_id']=='bb9fb313fca94978973795cb3fd327e0' and request['producer_status']=='completed'
 assert request['environment_contract']==bootstrap['resources']==resources
 assert bootstrap['pipeline_exit_code']==0 and bootstrap['full46_numeric_receipt_coverage_complete'] is True
 assert bootstrap['full_forest_accepted'] is False and bootstrap['teacher_modified'] is False and bootstrap['automatic_retry'] is False and 'error' not in bootstrap
 assert resources['qualification_scope']=='original_four_A100_paired_semantic_audit'
 devices=resources['devices'];assert len(devices)==4 and [d['logical_index'] for d in devices]==list(range(4))
 actual={canonical(d['uuid']) for d in devices};teacher={canonical(x) for x in resources['teacher_reserved_physical_UUIDs']}
 expected_ids,reserved_ids=validate_collected_worker(task_id,resources)
 assert actual==expected_ids and teacher==reserved_ids and not actual.intersection(teacher)
 assert all('A100' in d['name'] and d['total_memory']>=39*1024**3 for d in devices)
 assert len(resources['CPU_affinity'])>=32 and resources['available_memory']['MemAvailable']>=64*1024**3
 assert resources['disk_free']>=resources['required_pre_input_free'] and resources['required_post_input_free']==2*37353806804+2*17179869184
 expected_pre=resources['required_post_input_free']+3249817600+1791462+sum((job/n).stat().st_size for n in pins)+(job/'source-pins.json').stat().st_size
 assert resources['required_pre_input_free']==expected_pre
 assert resources['added_CPU_RAM_limits'] is False and resources['teacher_modified'] is False
 assert namespace['files']==32696 and namespace['bytes']==3188374977 and namespace['all_original_member_SHA_passed'] is True
 assert namespace['manifest_sha256']==sha(job/'full-original-namespace-union-manifest-20261024.json')
 pipeline=read(metadata/'pipeline-terminal.json');assert pipeline['complete'] is True and pipeline['error'] is None and pipeline['automatic_retry'] is False and pipeline['teacher_modified'] is False
 inputproof=read(metadata/'complete-input-readback.json');assert inputproof['files']==32696 and inputproof['bytes']==3188374977 and inputproof['all_original_input_SHA_verified'] is True and inputproof['manifest_sha256']==namespace['manifest_sha256']
 # The pipeline/child observations contain a subset of the admitted resource contract.
 pipeline_env=read(metadata/'resource-observation.json')
 assert [canonical(x['uuid']) for x in pipeline_env['devices']]==[canonical(x['uuid']) for x in devices]
 assert pipeline_env['torch_version']==resources['torch_version'] and pipeline_env['torch_CUDA_version']==resources['torch_CUDA_version'] and pipeline_env['added_resource_limits'] is False
 for name in ('paired_fresh_state_candidate','aggregate_paired_semantics_candidate','forest_rank_inputs_candidate','original_semantic_admission_candidate'):
  assert name not in sys.modules,'fresh verifier process required for source isolation'
 sys.dont_write_bytecode=True;sys.path.insert(0,str(job))
 from original_semantic_admission_candidate import original_software_gates,ORIGINAL_PINS,DRIVER_SHA
 gate=original_software_gates(job,BASE);assert gate['original_statement_count']==29 and gate['fresh_cloud_gate_verified'] is True
 from forest_rank_inputs_candidate import load_rank_inputs
 from aggregate_paired_semantics_candidate import aggregate_semantics,MODE
 from verify_registered_attempt_archive import map_evidence
 members={r['name']:r for r in index['members']}
 def remap(remote):return map_evidence(remote,source_root=index['source_root'],metadata_root=metadata,member_rows=members)
 coord=read(metadata/'ranks/coordination-result.json');launch=read(metadata/'ranks/coordination-request.json')
 assert coord['remaining_rank_processes_complete'] is True and not coord['errors'] and not coord['not_started'] and coord['old_rank0_reused'] is True and coord['old_rank0_sha256']==OLD_SHA
 assert coord['automatic_retry'] is False and coord['existing_processes_terminated'] is False
 assert launch['entry_sha256']==pins['paired_rank_entry_candidate.py'] and launch['request_sha256']==request_sha256
 rows=coord['new_ranks'];assert len(rows)==7 and sorted(r['rank'] for r in rows)==list(range(1,8))
 old=job/'reuse/rank0-verification.json';assert sha(old)==OLD_SHA
 contracts={0:dict(mode='five_frozen',receipt_sha256=OLD_SHA,semantic_rank_sha256='04efde9219ccfc76883441211332465983c2ce71889aed97ffa51d1c9f09be0d',semantic_adapter_sha256='1a49975ee0ae4aa864298c9900b20cd7688299a4603ed00dc49d40999dccabee')}
 paths=[old];evidence={};bindings=[];all_counts=None
 for row in sorted(rows,key=lambda r:r['rank']):
  rank=row['rank'];directory=metadata/'ranks'/('rank'+str(rank));report=remap(row['report']);assert report==directory/'verification.json' and sha(report)==row['report_sha256']
  storage=read(directory/'split-storage.json')
  assert storage['root_required_post_input_free_bytes']==471681635694
  assert storage['root_free_bytes']>=storage['root_required_post_input_free_bytes']
  assert storage['workspace_device']!=storage['root_device']
  assert storage['teacher_workspace_reserve_bytes']==0 and storage['teacher_root_reserve_bytes']==454501766510
  assert sha(report.with_name(report.name+'.released.json'))==row['released_receipt_sha256']
  terminal=read(directory/'terminal.json');assert terminal['rank']==rank and terminal['complete'] is True and terminal['exit_code']==0 and terminal['error'] is None and terminal['retried'] is False and terminal['device']==row['device']
  child_launch=read(directory/'launch.json');assert child_launch['entry_sha256']==pins['paired_rank_entry_candidate.py'] and child_launch['device']==row['device'] and child_launch['automatic_retry'] is False
  child=read(directory/'child-result.json');assert child['rank']==rank and child['device']==row['device'] and child['report_sha256']==row['report_sha256'] and child['request_sha256']==request_sha256 and child['source_pins']==pins and child['automatic_retry'] is False
  assert child['original_admission_sha256']==sha(directory/'original-admission.json') and child['environment_observation_sha256']==sha(directory/'resource-observation.json')
  proof=read(directory/'original-admission.json');assert proof['CacheAdmission_passed'] is True and proof['original_statement_count']==29 and proof['omitted_statement_count']==0 and proof['all_original_software_gate_assertions_passed'] is True and proof['fresh_cloud_gate_verified'] is True
  assert proof['source_pins']==ORIGINAL_PINS and proof['original_driver_sha256']==DRIVER_SHA
  assert proof['sequences']==46 and proof['events']==7445 and len(proof['sequence_events'])==46 and sum(proof['sequence_events'].values())==7445
  if all_counts is None:all_counts=proof['sequence_events']
  else:assert all_counts==proof['sequence_events']
  env=read(directory/'resource-observation.json');assert env['selected_device']==row['device'] and env['added_resource_limits'] is False
  assert [canonical(x['uuid']) for x in env['devices']]==[canonical(x['uuid']) for x in devices] and env['torch_version']==resources['torch_version'] and env['torch_CUDA_version']==resources['torch_CUDA_version']
  contracts[rank]=dict(mode=MODE,receipt_sha256=row['report_sha256'],semantic_rank_sha256=pins['verify_semantic_rank_paired_candidate.py'],semantic_adapter_sha256=pins['semantic_sequence_adapter_paired_candidate.py'],paired_wrapper_sha256=pins['paired_fresh_state_candidate.py'])
  for sequence in read(report)['verification']['sequences']:
   digest=sequence['database_sha256'];assert digest not in evidence
   remote=sequence['semantic_checks']['fresh_state']['paired_fresh_state_equivalence']['qualification_report'];q=remap(remote)
   assert q.is_relative_to(directory/'paired-fresh-evidence')
   evidence[digest]=dict(qualification=str(q),request=str(remap(str(Path(remote).with_name('request.json')))),terminal=str(remap(str(Path(remote).with_name('terminal.json')))))
  paths.append(report);bindings.append(dict(rank=rank,child_result_sha256=sha(directory/'child-result.json'),gate_proof_sha256=sha(directory/'original-admission.json'),environment_proof_sha256=sha(directory/'resource-observation.json')))
 assert len(evidence)==40
 plan=read(job/'dispatch-binding.json')['jobs'][0]['plan']
 for name,row in request['artifacts'].items():
  current=producer_artifacts[name];assert current['bytes']==row['bytes'] and current['sha256']==row['sha256']
 checkpoint,expected,events,groups,proof=load_rank_inputs(plan,BASE/'receipts/rbf-final-refit-three-seed-all-row-full-independent-numeric-acceptance-20261004.json',BASE/'artifacts/rbf-original-cache-CPU-metadata-export-v1-20261001/seed2027/events.json',rank=0,world=8)
 assert all_counts=={s:len(e) for s,e in groups.items()} and proof['full_reference_rows_verified']==225177
 for rank in range(1,8):
  rp=read(metadata/'ranks'/('rank'+str(rank))/'input-proof.json')
  assert rp['reference_rows_by_sequence']==proof['reference_rows_by_sequence'] and rp['full_reference_rows_verified']==225177 and rp['index_sha256']==proof['index_sha256'] and rp['events_sha256']==proof['events_sha256']
  assert rp['selected_sequences']==sorted(groups)[rank::8]
 actual=aggregate_semantics(paths,source_contracts_by_rank=contracts,paired_evidence_by_database=evidence,factor_aggregate_path=job/'aggregate_rank_receipts_candidate.py',plan=plan,groups=groups,rows_by_sequence=proof['reference_rows_by_sequence'],registered_artifacts=request['artifacts'],verifier_sha256=pins['verify_original_forest_rank_v2_candidate.py'],extractor_sha256=pins['stream_archive.py'])
 reported=read(metadata/'aggregate/cohort-coverage.json');assert reported['request_sha256']==request_sha256 and reported['source_pins']==pins and reported['child_admission_bindings']==bindings
 parent=read(metadata/'aggregate/original-input-admission.json');assert reported['parent_input_admission_sha256']==sha(metadata/'aggregate/original-input-admission.json') and parent['sequence_events']==all_counts and parent['fresh_cloud_gate_verified'] is True and parent['original_statement_count']==29 and parent['omitted_statement_count']==0
 for key in ('sequences','events','reference_rows','plan_sha256','all46_original_semantic_standard_receipts_checked','old_rank0_reused'):assert reported[key]==actual[key]
 assert {(r['rank'],r['sha256']) for r in reported['receipt_bindings']}=={(r['rank'],r['sha256']) for r in actual['receipt_bindings']}
 return dict(supplied_train_mainforest2027_independent_validation_accepted=True,sequences=46,events=7445,factor_rows=225177,original_old_sequences_reused=6,new_independently_paired_sequences=40,all_five_original_semantic_standards_checked=True,all_five_frozen_oracle_bodies_executed_for_every_sequence=False,source_modes_by_rank=actual['semantic_modes_by_rank'],factor_ATOL=1e-4,factor_RTOL=1e-4,semantic_ATOL=1e-8,semantic_RTOL=1e-8,full_reference_rows_byte_reverified=proof['full_reference_rows_verified'],fresh_cloud_software_gate_verified=True,scope='complete supplied mainforest2027 train cohort only; four frozen checks plus independently CPU/GPU-paired optimized fresh-state on40 new sequences',full_goal_A_K_accepted=False,paper_performance_complete=False,teacher_modified=False)
