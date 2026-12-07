from pathlib import Path,PurePosixPath
import importlib.util,copy,ast,hashlib,json,datetime
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('readonly_probe_controls',HERE/'probe.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
checks=[]
a=dict(approved=True,direct_human_reply_received=True,scope='3090_current_teacher_host_CPU_cgroup_readonly_namespace_auxfix_once',probe_SHA=m.sha(HERE/'probe.py'),target_task=m.TARGET,target_source_SHA=m.TARGET_SOURCE,eligible_workers=sorted(m.WORKERS),execution_count=1,host_PID_and_cgroup_namespaces_authorized=True,physical_overlap_exception_for_readonly_CPU_only=True,metadata_only=True,no_environment_reads=True,no_GPU_calls=True,preserve_current_tasks=True,code_to_ClearML_API_authorized=True,metadata_to_files_host_authorized=True,automatic_retry=False,sample_seconds=5)
m.validate_grant(a,a['probe_SHA']);checks.append('exact synthetic grant accepted without persistence or execution')
for key,value in [('approved',False),('direct_human_reply_received',False),('scope','other'),('probe_SHA','0'*64),('target_task','other'),('target_source_SHA','0'*64),('eligible_workers',['other']),('execution_count',2),('host_PID_and_cgroup_namespaces_authorized',False),('physical_overlap_exception_for_readonly_CPU_only',False),('metadata_only',False),('no_environment_reads',False),('no_GPU_calls',False),('preserve_current_tasks',False),('code_to_ClearML_API_authorized',False),('metadata_to_files_host_authorized',False),('automatic_retry',True),('sample_seconds',6)]:
 b=copy.deepcopy(a);b[key]=value
 try:m.validate_grant(b,a['probe_SHA'])
 except (AssertionError,KeyError):checks.append(key+' mismatch rejected')
 else:raise AssertionError('scope accepted')
argv=['python',m.ROOT+'/driver/run_mixed_teacher_numeric.py','--manifest-sha256',m.MANIFEST,'--sequence','0002','--output',m.ROOT+'/outputs/0002'];assert m.target_identity(argv)=='0002';checks.append('known exact target command matched')
for key,value in [('--manifest-sha256','0'*64),('--sequence','0087'),('--sequence','2'),('--output',m.ROOT+'/outputs/../0002')]:
 b=list(argv);b[b.index(key)+1]=value;assert m.target_identity(b) is None;checks.append('wrong target '+key+' rejected')
assert m.target_identity(argv+['--sequence','0002']) is None;checks.append('duplicate target flag rejected')
b=list(argv);b[1]='/other/run_mixed_teacher_numeric.py';assert m.target_identity(b) is None;checks.append('other task root rejected')
assert m.unified_group('0::/system.slice/docker-test.scope\n')==PurePosixPath('/system.slice/docker-test.scope');checks.append('unified cgroup path parsed')
assert m.legacy_cpu_group('8:cpu,cpuacct:/docker/test\n')==PurePosixPath('/docker/test');checks.append('legacy cpu/cpuacct group parsed')
for text in ['0::relative','0::/../escape','0::/a\n0::/b','1:memory:/a']:assert m.unified_group(text) is None
checks.append('unsafe or ambiguous unified paths rejected')
assert m.ancestor_groups(PurePosixPath('/a/b'))==[PurePosixPath('/a/b'),PurePosixPath('/a'),PurePosixPath('/')];checks.append('every visible ancestor through root retained')
source=(HERE/'probe.py').read_text();tree=ast.parse(source)
for node in ast.walk(tree):
 if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute):assert node.func.attr not in ['kill','killpg','setrlimit','sched_setaffinity','system','Popen','run']
assert all(s not in source for s in ['CUDA_VISIBLE_DEVICES','NVIDIA_VISIBLE_DEVICES','/environ','import torch','import numpy','nvidia-smi','docker.sock'])
assert 'auto_resource_monitoring=False' in source;checks.append('no signals subprocess GPU tools environment reads or resource mutations; SDK automatic GPU monitoring disabled')
report=dict(at=datetime.datetime.now().astimezone().isoformat(),passed=len(checks),checks=checks,synthetic_only=True,proc_or_cgroup_scan_executed=False,remote_execution=False,publication=False,synthetic_grant_persisted=False,probe_SHA=m.sha(HERE/'probe.py'),checker_SHA=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
with (HERE/'offline-controls.json').open('x') as f:json.dump(report,f,indent=2);f.write('\n')
print(json.dumps(report))
