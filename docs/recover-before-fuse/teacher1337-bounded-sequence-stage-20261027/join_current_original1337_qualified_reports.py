"""Join immutable qualified reports; never run or resume a scientific job."""
from pathlib import Path
import argparse,copy,datetime,hashlib,importlib.util,json
HERE=Path(__file__).resolve().parent
BASE=Path('/Volumes/Data/test/recover-before-fuse')
INDEX=HERE/'original1337-seven-targets-seven-factors-current-source-join-20261028.json'
INDEX_SHA='cef95def8d0de952e623752fb007ae6579982fa57c0ce9ff9087b1c7d254d141'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def read(p,pin=None):
 p=Path(p).absolute()
 assert p.is_relative_to(BASE) and not any(x.is_symlink() for x in (p,*p.parents))
 if pin:assert sha(p)==pin
 return json.loads(p.read_bytes())

def pinned(p):return dict(path=str(p),sha256=sha(p))

def reports(n,row,common):
 assert n['seed']==1337 and n['sequence_id']==row['sequence'] and n['unchanged_six_oracles_complete']
 assert n['original_database_sha256']==row['original_database_SHA']
 v=n['numeric'];assert v['targets']['events']==row['events']
 assert v['causal']['observations']==row['original_final_model_forward_rows']
 for key in ['structure','fresh_state','action','runtime_raw_cache203_context','targets']:
  assert v[key]['atol']==v[key]['rtol']==1e-8
 context=v['runtime_raw_cache203_context']
 assert context['seed']==1337 and context['sequence_id']==row['sequence'] and context['complete_original_sequence']
 for key,value in common.COMMON.items():assert context[key]==value
 return common.original_postconditions(v)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--qualified0030',type=Path);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
 assert a.output.is_absolute() and a.output.is_relative_to(BASE) and not a.output.exists()
 d=read(INDEX,INDEX_SHA);original=copy.deepcopy(d)
 post=HERE/'postcheck_original_rank6_completed.py'
 assert sha(post)=='61a6ea943a1206fdb77364ee12ac2a8ba7f1291db4f0b4df47effeeb4e8467bc'
 spec=importlib.util.spec_from_file_location('frozen_original_report_postconditions',post);common=importlib.util.module_from_spec(spec);spec.loader.exec_module(common)
 for key in ['source_cohort','prior_target_index','final_model_admission']:
  ref=d[key];read(ref['path'],ref['sha256'])
 assert len(d['rows'])==46 and len({r['sequence'] for r in d['rows']})==46
 assert sum(r['events'] for r in d['rows'])==7445
 assert sum(r['original_final_model_forward_rows'] for r in d['rows'])==229212
 checks={}
 for row in d['rows']:
  if not row['scoped_target_report_joined']:continue
  n=read(row['report'],row['report_SHA']);read(row['audit'],row['audit_SHA'])
  checks[row['sequence']]=reports(n,row,common)
  if row['sequence'] in {'0032','0047','0079'}:
   factor_source=read(row['factor_readback'],row['factor_readback_SHA'])
   factor_row=next(r for r in factor_source['cases'] if r['sequence']==row['sequence'])
   assert factor_row['original_database_SHA']==row['original_database_SHA']
   assert factor_row['original_factor_report']==row['factor_report']
  else:
   factor_join=read(row['factor_proof']['path'],row['factor_proof']['sha256'])
   assert factor_join['actual_whole_factor_collection_tool_exit_code']==0
   read(factor_join['factor_readback'],factor_join['factor_readback_SHA'])
   factor_row=next(r for r in factor_join['rows'] if r['sequence']==row['sequence'])
   assert factor_row['original_database_SHA']==row['original_database_SHA']
   assert factor_row['factor_report']==row['factor_report']
   assert factor_row['target_report_SHA']==row['report_SHA'] and factor_row['target_audit_SHA']==row['audit_SHA']
  f=row['factor_report'];assert row['factor_parity_accepted'] and f['rows']==row['original_final_model_forward_rows']
  assert f['atol']==f['rtol']==1e-4
 assert len(checks)==7
 if a.qualified0030:
  proof=read(a.qualified0030)
  assert proof['sequence']=='0030' and proof['seed']==1337 and proof['events']==148 and proof['factor_rows']==3299
  assert proof['actual_container_exit_code']==proof['actual_SSH_exit_code']==0
  for key in ['all_small_outputs_and_source_SHA_read_back','source_gzip_full_SHA_reread_on112','registered_original_archive_size_SHA_refreshed','all7_original_source_members_current_SHA_reread','original_six_numeric_oracles_passed']:
   assert proof[key] is True
  assert proof['semantic_ATOL_RTOL']==[1e-8,1e-8] and proof['factor_ATOL_RTOL']==[1e-4,1e-4]
  row=next(r for r in d['rows'] if r['sequence']=='0030');assert not row['scoped_target_report_joined']
  n=read(proof['target_report'],proof['target_report_SHA']);checks['0030']=reports(n,row,common)
  root=a.qualified0030.parent/'readback';pins=read(a.qualified0030.parent/'all-small-files-SHA-readback.json')
  for name,pin in pins.items():
   rel=Path(name);assert not rel.is_absolute() and '..' not in rel.parts
   path=root/rel;assert path.stat().st_size==pin['bytes'] and sha(path)==pin['sha256']
  contract=read(root/'first0030-complete-cache-candidate-contract.json',proof['contract_SHA'])
  assert contract['task_id']==d['source_task']
  f=proof['original_factor_report'];assert f['rows']==3299 and f['atol']==f['rtol']==1e-4
  row.update(scoped_target_report_joined=True,factor_parity_accepted=True,report=proof['target_report'],report_SHA=proof['target_report_SHA'],audit=str(a.qualified0030),audit_SHA=sha(a.qualified0030),factor_readback=str(a.qualified0030),factor_readback_SHA=sha(a.qualified0030),factor_report=f,teacher_model_improvement_labels=n['numeric']['targets']['labels'],physical_compact_SHA=n['compact_database_sha256'],source_format='source-bound compact with independently byte-qualified payload reader cache')
 rows=[r for r in d['rows'] if r['scoped_target_report_joined']];factors=[r for r in d['rows'] if r['factor_parity_accepted']]
 count=len(rows);factor_rows=sum(r['factor_report']['rows'] for r in factors)
 d.update(at=datetime.datetime.now().astimezone().isoformat(),kind='original1337_current_qualified_immutable_reports_join',supersedes_current_index=str(INDEX),supersedes_current_index_SHA=INDEX_SHA,joined_scoped_target_sequences=count,joined_scoped_target_events=sum(r['events'] for r in rows),joined_target_observations=sum(r['original_final_model_forward_rows'] for r in rows),joined_target_labels=sum(r['teacher_model_improvement_labels'] for r in rows),remaining_target_sequences=46-count,factor_parity_accepted_sequences=len(factors),factor_qualified_sequences=len(factors),factor_rows_accepted=factor_rows,factor_qualified_rows=factor_rows,remaining_factor_sequences=46-len(factors),full46_targets_accepted=False,full46_accepted=False,priority_training_admitted=False,new_numeric_execution=False,source_deleted=False,full_A_K_complete=False,current_join_source=pinned(Path(__file__)),all_original_report_postconditions=checks,new_numeric_execution_scope='No numerical execution; current immutable source and report checks only.')
 for row,prior in zip(d['rows'],original['rows']):
  if prior['sequence']!='0030':assert row==prior
 a.output.parent.mkdir(parents=True,exist_ok=True)
 with a.output.open('x') as f:json.dump(d,f,ensure_ascii=False,indent=2);f.write('\n')
 assert read(a.output)==d
 print(json.dumps(dict(output=str(a.output),sha256=sha(a.output),sequences=count,events=d['joined_scoped_target_events'],factor_rows=factor_rows,new_numeric_execution=False)))

if __name__=='__main__':main()
