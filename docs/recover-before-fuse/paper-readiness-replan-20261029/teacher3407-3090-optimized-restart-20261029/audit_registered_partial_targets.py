"""Check saved partial targets with the unchanged frozen per-report loop.

Does not satisfy/replace the completed-task collector, full46 source join or
six-scope cohort. No model, numeric oracle, upload or task operation.
"""
from pathlib import Path
import argparse,ast,copy,datetime,hashlib,importlib.util,json,sys
HERE=Path(__file__).resolve().parent
ENTRY=HERE/'entry'
PINS={'candidate-input-manifest.json':'235690ce3e619606add1c7ebd8a09f8d2e107e321f53e9d0e0829943891d0120','run_mixed_teacher_numeric.py':'e019b98fb2f3b07deef6754b94c3cd496b9e9be08b27b355fe8ac4af6cbfa085','join_mixed_teacher_numeric.py':'0f26f4085759bd3bb056df6d99724397b8b84741e0fd8f09acd9ab83da1b056e'}
def ref(p):
 p=Path(p).resolve();return dict(path=str(p),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def read(pin):
 assert ref(pin['path'])==pin
 return json.loads(Path(pin['path']).read_bytes())
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--snapshot',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();assert not sys.flags.optimize
 assert not a.output.exists() and a.output.resolve().is_relative_to('/Volumes/Data/test/recover-before-fuse')
 snapshot=json.loads(a.snapshot.read_bytes());assert snapshot['kind']=='teacher3407_registered_partial_bytes_preservation_v1' and snapshot['task_id']=='18abed2123c14d63ac411ec7ea6ba611'
 assert snapshot['final_completed_task_collection_still_required'] and snapshot['full46_source_join_still_required'] and not snapshot['scientific_acceptance']
 for n,h in PINS.items():assert ref(ENTRY/n)['sha256']==h
 sys.path.insert(0,str(ENTRY));spec=importlib.util.spec_from_file_location('frozen_current_join',ENTRY/'join_mixed_teacher_numeric.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 data=mod.read_manifest(ENTRY/'candidate-input-manifest.json',PINS['candidate-input-manifest.json'])
 source=next(x for x in ast.parse((ENTRY/'join_mixed_teacher_numeric.py').read_bytes()).body if isinstance(x,ast.FunctionDef) and x.name=='join')
 isloop=lambda x:isinstance(x,ast.For) and isinstance(x.iter,ast.Name) and x.iter.id=='reports'
 i=next(i for i,x in enumerate(source.body) if isloop(x));original_loop=source.body[i];count=sum(isinstance(x,ast.Assert) for x in ast.walk(original_loop));assert count==30
 derived=copy.deepcopy(source);derived.name='unchanged_loop_partial_only';derived.body=derived.body[:i+1]
 derived.body[0]=ast.parse('assert len(data["rows"])==46 and 0<len(reports)<=46').body[0]
 derived.body+=ast.parse('return dict(sequences=sorted(seen),labels=labels,source_counts=source_counts,common_factor_reference=reference)').body
 assert ast.dump(original_loop,include_attributes=False)==ast.dump(next(x for x in derived.body if isloop(x)),include_attributes=False)
 ns=dict(vars(mod));exec(compile(ast.fix_missing_locations(ast.Module(body=[derived],type_ignores=[])),'<unchanged-original-report-loop>','exec'),ns)
 reports=[];records=[]
 for sid,row in sorted(snapshot['sequences'].items()):
  if not row['quartet_complete']:continue
  assert row['reported_sequence_matches'] and row['child_reports_success']
  quartet={prefix: snapshot['downloaded'][prefix+'-'+sid] for prefix in ['process','execution','independent-targets','log']}
  for pin in quartet.values():assert ref(pin['path'])==pin
  process=read(quartet['process']);execution=read(quartet['execution']);report=read(quartet['independent-targets'])
  assert process['exit_code']==0 and process['automatic_retry'] is False
  assert execution['sequence']==sid and execution['failure'] is None and execution['automatic_retry'] is False
  assert report['sequence_id']==sid
  reports.append(report);records.append(dict(sequence_id=sid,quartet=quartet,events=report['events'],labels=report['numeric']['labels'],factors=report['original_factors']['rows'],target_wall_seconds=report['numeric']['elapsed_seconds'],trajectory_wall_seconds=report['trajectory']['elapsed_seconds'],child_wall_seconds=execution['wall_seconds'],target_max_abs_error=report['numeric']['max_abs_error'],trajectory_max_abs_error=report['trajectory']['max_abs_error'],factor_max_abs_error=report['original_factors']['max_abs_error']))
 assert reports
 checked=ns['unchanged_loop_partial_only'](reports,data,PINS['candidate-input-manifest.json'])
 # Mutations exercise meaningful metadata/source binding; never rerun numerics.
 controls=[]
 for key,value in [('database_sha256','0'*64),('source_task','wrong-source')]:
  changed=copy.deepcopy(reports);changed[0][key]=value
  try:ns['unchanged_loop_partial_only'](changed,data,PINS['candidate-input-manifest.json'])
  except AssertionError:controls.append(dict(changed=key,rejected=True))
  else:raise AssertionError('unbound report accepted')
 for name,key,value in [('numeric','atol',1e-7),('original_factors','rows',0),('structural_optimization','numeric_results_cached',True)]:
  changed=copy.deepcopy(reports);changed[0][name][key]=value
  try:ns['unchanged_loop_partial_only'](changed,data,PINS['candidate-input-manifest.json'])
  except AssertionError:controls.append(dict(changed=name+'/'+key,rejected=True))
  else:raise AssertionError('mutated bound report accepted')
 result=dict(kind='teacher3407_registered_partial_unchanged_original30_report_gates_v1',at=datetime.datetime.now().astimezone().isoformat(),registered_snapshot=ref(a.snapshot),frozen_source_pins={n:ref(ENTRY/n) for n in PINS},original_per_report_assertions_preserved=count,original_loop_AST_identical_in_this_interpreter=True,records=records,checked_subset=checked,metadata_mutation_rejections=controls,cohort_cardinality_assertion_not_satisfied_and_not_claimed=True,completed_task_transport_check_not_satisfied_or_replaced=True,full_remaining45_collector_still_required=True,full46_six_scope_join_still_required=True,scientific_acceptance=False,priority_training_admitted=False,new_numeric_execution=False,report_headers_rewritten=False,checker=ref(__file__))
 a.output.mkdir();(a.output/'unchanged-original30-partial-source-check.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(output=str(a.output),source_checked_sequences=checked['sequences'],labels=checked['labels'],events=sum(r['events'] for r in records),factor_rows=sum(r['factors'] for r in records),scientific_acceptance=False)))
if __name__=='__main__':main()
