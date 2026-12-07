"""Synthetic metadata controls; no Linux process probe or native model run."""
from pathlib import Path
import ast,datetime,hashlib,importlib.util,json,tempfile
from unittest.mock import patch
P=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('sample',P/'readonly_memory_attribution.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
checks=[]
def ok(name):checks.append(dict(name=name,passed=True))
def stat(pid,start):
 tail=['S','1']+['0']*17+[str(start)]+['0']*10
 return '%d (sample process with spaces) '%pid+' '.join(tail)
rollup='Rss: 100 kB\nPss: 60 kB\nPrivate_Clean: 1 kB\nPrivate_Dirty: 9 kB\nPrivate_Hugetlb: 0 kB\n'
r=m.parse_rollup(rollup);assert r['PSS_bytes']==61440 and r['USS_bytes']==10240 and not r['RSS_sum_is_unique_memory'];ok('PSS_USS_bytes_and_shared_RSS_distinguished')
r=m.parse_rollup('Rss: 10 kB\n');assert r['PSS_bytes'] is r['USS_bytes'] is None;ok('missing_PSS_USS_is_unknown_not_zero')
assert m._identity(stat(123,456),123)==dict(pid=123,parent_pid=1,start_ticks=456);ok('stat_process_name_with_spaces_start_identity')
with patch.object(Path,'read_text',side_effect=[stat(123,456),rollup,stat(123,456)]):r=m.process_snapshot(123)
assert r['available'] and r['PSS_bytes']==61440;ok('stable_PID_sample_validated')
with patch.object(Path,'read_text',side_effect=[stat(123,456),rollup,stat(123,457)]):r=m.process_snapshot(123)
assert not r['available'] and r['PSS_bytes'] is None and 'identity changed' in r['unavailable'];ok('PID_reuse_does_not_attribute_old_rollup')
for exc in [PermissionError('denied'),FileNotFoundError('gone')]:
 with patch.object(Path,'read_text',side_effect=exc):r=m.process_snapshot(123)
 assert not r['available'] and r['PSS_bytes'] is None;ok(type(exc).__name__+'_is_unknown_not_success')
for raw in ['Pss: 5 MB\n','Pss: -1 kB\n']:
 try:m.parse_rollup(raw)
 except ValueError:ok('reject_invalid_unit_or_negative')
 else:raise AssertionError('invalid metadata accepted')
for pid in [0,True,-1]:
 try:m.process_snapshot(pid)
 except ValueError:ok('reject_invalid_PID_'+str(pid))
 else:raise AssertionError('invalidPID')
# All original non-main bootstrap helpers except read-only telemetry remain exact.
N=P.parents[1]/'native-eight-rank-integration'
old=ast.parse((N/'native-eight-rank-bootstrap.py').read_text());new=ast.parse((P/'native-eight-rank-bootstrap.py').read_text())
def funcs(tree):return {x.name:ast.dump(x,include_attributes=False) for x in tree.body if isinstance(x,ast.FunctionDef)}
a,b=funcs(old),funcs(new)
for key in a:
 if key not in ['main','diagnostic_memory_sample']:assert a[key]==b[key],key
ok('download_authorization_original_memorywatch_and_SHA_helpers_preserved')
# Reverse exact added diagnostic lines: all model/source/runtime main lines remain.
s=(P/'native-eight-rank-bootstrap.py').read_text();o=(N/'native-eight-rank-bootstrap.py').read_text()
added="\n  import importlib.util\n  global MEMORY_ATTRIBUTION\n  spec=importlib.util.spec_from_file_location('readonly_task_memory_attribution',candidate/'readonly_memory_attribution.py')\n  MEMORY_ATTRIBUTION=importlib.util.module_from_spec(spec);spec.loader.exec_module(MEMORY_ATTRIBUTION)"
s=s.replace(added,'');sn=ast.parse(s);assert funcs(sn)['main']==funcs(old)['main'];ok('main_all_original_resources_assets_model_side_loops_and_budget_AST_preserved')
assert (P/'collect_native_outputs.py').read_bytes()==(N/'collect_native_outputs.py').read_bytes();ok('all_original_collector_numeric_oom_and_actual192worker_gates_byte_exact')
assert (P/'validate_native_transport.py').read_bytes()==(N/'validate_native_transport.py').read_bytes();ok('all_original_transport_SHA_RNG_and_worker_identity_checks_byte_exact')
for path in P.glob('*.py'):ast.parse(path.read_text(),feature_version=(3,8))
ok('all_candidate_source_Python38_parse')
for n in ast.walk(ast.parse((P/'readonly_memory_attribution.py').read_text())):
 if isinstance(n,ast.Call):
  name=n.func.attr if isinstance(n.func,ast.Attribute) else n.func.id if isinstance(n.func,ast.Name) else ''
  assert name not in ['kill','killpg','sched_setaffinity','setrlimit','system','run','Popen','exec','eval','write_text','write_bytes']
ok('read_only_memory_helper_no_signals_limits_commands_or_writes')
result=dict(at=datetime.datetime.now().astimezone().isoformat(),all_passed=True,checks=checks,new_Linux_or_native_model_execution=False,OOM_fixed=False)
(P/'memory-source-software-controls.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(all_passed=True,checks=len(checks))))
