"""Closed collector source admission tests only; do not invoke report joining."""
from pathlib import Path
import base64,json,shlex,subprocess
H=Path(__file__).absolute().parent
NAMES=['join_mixed_single_pass_reports.py','mixed_single_pass_cohort_reader.py','run_mixed_teacher_single_pass.py',
       'single_pass_sequence_executor.py','single_pass_report_contract.py','guarded_single_pass.py']
REMOTE=r'''
from pathlib import Path
import ast,base64,copy,hashlib,importlib.util,json,sys
p=json.load(sys.stdin);sys.dont_write_bytecode=True
root=Path('/home/lbin/rbf-single-pass-cohort-cli-source-controls-20261102');root.mkdir(exist_ok=False)
for name,value in p['sources'].items():
 assert Path(name).name==name
 body=base64.b64decode(value,validate=True);compile(body,name,'exec');(root/name).write_bytes(body)
entry=root/'join_mixed_single_pass_reports.py'
spec=importlib.util.spec_from_file_location('independent_join_cli_source_only',entry)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
value=dict(kind='teacher_single_pass_independent_reader_sources_v1',
 source_files={name:m.sha(root/name) for name in p['sources']},legacy_source_checker_SHA256=m.LEGACY_CHECKER_SHA)
path=root/'reader-sources-software-fixture.json'
def save(v):path.write_text(json.dumps(v,indent=2)+'\n');return m.sha(path)
pin=save(value);assert m.reader_sources(path,pin)==value
rejected=[]
for keys,wrong in [(['kind'],'old'),(['source_files','mixed_single_pass_cohort_reader.py'],'0'*64),
 (['source_files','run_mixed_teacher_single_pass.py'],'0'*64),(['source_files','single_pass_report_contract.py'],'0'*64),
 (['source_files','single_pass_sequence_executor.py'],'0'*64),(['legacy_source_checker_SHA256'],'0'*64)]:
 bad=copy.deepcopy(value);cursor=bad
 for key in keys[:-1]:cursor=cursor[key]
 cursor[keys[-1]]=wrong;wrong_pin=save(bad)
 try:m.reader_sources(path,wrong_pin)
 except (AssertionError,KeyError,ValueError):rejected.append('.'.join(keys))
 else:raise AssertionError('wrong source accepted:'+str(keys))
for mode in ('extra_source','missing_source'):
 bad=copy.deepcopy(value)
 if mode=='extra_source':bad['source_files']['unexpected.py']='0'*64
 else:bad['source_files'].pop('guarded_single_pass.py')
 wrong_pin=save(bad)
 try:m.reader_sources(path,wrong_pin)
 except (AssertionError,KeyError,ValueError):rejected.append(mode)
 else:raise AssertionError(mode)
pin=save(value)
try:m.reader_sources(path,'0'*64)
except AssertionError:rejected.append('reader_sources_outer_SHA')
else:raise AssertionError('wrong external source pin accepted')
assert m.load('_software_only_cohort_core','mixed_single_pass_cohort_reader.py',m.CORE_SHA).MANIFEST_SHA=='235690ce3e619606add1c7ebd8a09f8d2e107e321f53e9d0e0829943891d0120'
assert m.load('_software_only_driver_contract','run_mixed_teacher_single_pass.py',m.DRIVER_SHA).BASE_SHA=='e019b98fb2f3b07deef6754b94c3cd496b9e9be08b27b355fe8ac4af6cbfa085'
assert callable(m.load('_software_only_protocol_contract','single_pass_report_contract.py',m.PROTOCOL_READER_SHA).validate)
source=entry.read_text();tree=ast.parse(source)
calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call)]
assert sum(isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name) and n.func.value.id=='core' and n.func.attr=='join_records' for n in calls)==1
for required in ('task_execution_and_transport_binding_validated=False','full_five_scope_same_database_bridge_executed=False',
                 'all_provided_input_and_reader_SHA_rechecked=True','partial_outputs_preserved=True'):
 assert required in source
for forbidden in ('setrlimit','sched_setaffinity','os.environ','CUDA_VISIBLE_DEVICES','Task.enqueue','Task.clone','verify_targets('):
 assert forbidden not in source
result=dict(collector_cli_SHA256=m.sha(entry),collector_cli_bytes=entry.stat().st_size,
 reader_sources_SHA256=pin,source_files=value['source_files'],closed_source_positive_passed=True,
 negative_controls=rejected,negative_controls_passed=len(rejected),pinned_module_imports_passed=3,
 terminal_transport_and_five_scope_acceptance_not_inferred=True,source_and_input_end_SHA_recheck_present=True,
 actual_main_or_join_records_called=False,actual_legacy_family_children_executed=False,
 actual_models_or_numerical_oracles_executed=False,actual_runtime_or_full_cohort_qualified=False,
 new_tasks_submitted=False,existing_tasks_modified=False)
with (root/'controls.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
'''
def main():
    p=dict(sources={n:base64.b64encode((H/n).read_bytes()).decode() for n in NAMES})
    r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -B -c '+shlex.quote(REMOTE)],input=json.dumps(p),capture_output=True,text=True)
    with (H/'cohort-cli-source-controls-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr),f)
    assert r.returncode==0,r.stderr
    with (H/'cohort-cli-source-controls-on112.json').open('x') as f:f.write(r.stdout+'\n')
    print(r.stdout)
if __name__=='__main__':main()
