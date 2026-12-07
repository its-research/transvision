"""Restore the missing original-oracle module name; source/import tests only."""
from pathlib import Path
import base64,json,subprocess,shlex
H=Path(__file__).absolute().parent
J=Path('/Volumes/Data/test/recover-before-fuse/forest2027-a100-gpu0-3-20261023/gpu-candidate/prefix-hybrid-112-unrestricted-20261024/full46-integration-preparation/per-filesystem-storage-optimization-20261026/job/cuda-fresh')
pins={'oracle.py':'46d5f6b474202961077e43f9c572f6ecfb0a98e992e9f4b19fcd37cccfce1c58','full_sequence_GPU_candidate.py':'f7a5de2ec15c14d475867e8983dbeb5289f860be559e40ba137e649ce418b3fe','independent_batched_history.py':'97ead2aff30e45a2acac4f9aea62ee9677de5a0b89d97abb75e8b86f1bfed005','bulk_kernel_candidate.py':'03f2799e73ed27324d97c02b5ed3996af1c81a2da76c11160618329fe649fa46','qualify_bulk_full_sequence_module_fix.py':'f6846813a98481d337b45d7660b65068f966a3f305e50769a6ae71e9b4512474'}
CODE=r'''
from pathlib import Path
import sys,json,base64,hashlib,subprocess,datetime
p=json.load(sys.stdin);root=Path('/home/lbin/rbf-mainforest-frozen-reference-module-repair-20261102');root.mkdir(exist_ok=False)
for variant in ['broken','fixed','tampered']:
 d=root/variant;d.mkdir()
 for n,raw in p['files'].items():
  b=base64.b64decode(raw,validate=True);assert hashlib.sha256(b).hexdigest()==p['pins'][n];(d/n).write_bytes(b)
 if variant!='broken':
  oracle=(d/'oracle.py').read_bytes();(d/'frozen_cpu_reference.py').write_bytes(oracle if variant=='fixed' else oracle+b'\n# deliberate synthetic tamper\n')
image='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
code="""
from pathlib import Path
import sys,json,hashlib,importlib.util
sys.path.insert(0,'/source');variant=sys.argv[1]
try:
 import independent_batched_history as backend
except ModuleNotFoundError as exc:
 assert variant=='broken' and exc.name=='frozen_cpu_reference';print(json.dumps(dict(variant=variant,expected_missing_module_reproduced=True,model_or_database_or_GPU_math_executed=False)));raise SystemExit(0)
except AssertionError:
 assert variant=='tampered';print(json.dumps(dict(variant=variant,tampered_original_reference_SHA_rejected=True,model_or_database_or_GPU_math_executed=False)));raise SystemExit(0)
assert variant=='fixed'
import frozen_cpu_reference as reference
import full_sequence_GPU_candidate as candidate
import bulk_kernel_candidate as bulk
assert Path(reference.__file__)==Path('/source/frozen_cpu_reference.py')
assert hashlib.sha256(Path(reference.__file__).read_bytes()).hexdigest()=='46d5f6b474202961077e43f9c572f6ecfb0a98e992e9f4b19fcd37cccfce1c58'
assert Path(reference.__file__).read_bytes()==Path('/source/oracle.py').read_bytes()
assert reference.ATOL==reference.RTOL==candidate.ATOL==candidate.RTOL==1e-8
bulk.make_kernel(candidate.Kernel)
print(json.dumps(dict(variant=variant,real_isolated_child_local_imports_passed=True,original_reference_bytes_exact=True,source_only_bulk_class_construction_passed=True,NumPy=sys.modules['numpy'].__version__,actual_database_or_model_or_GPU_math_executed=False,full_runtime_or_scientific_qualification=False)))
"""
results=[]
for variant in ['broken','fixed','tampered']:
 cmd=['docker','run','--name','rbf-mainforest-reference-alias-'+variant+'-20261102','--gpus','all','--read-only','--mount','type=bind,src='+str(root/variant)+',dst=/source,readonly','--entrypoint','python',image,'-B','-c',code,variant]
 r=subprocess.run(cmd,capture_output=True,text=True);result=dict(variant=variant,exit=r.returncode,stdout=r.stdout,stderr=r.stderr);(root/(variant+'-execution.json')).write_text(json.dumps(result,indent=2)+'\n');results.append(result)
 if r.returncode:break
assert len(results)==3 and all(r['exit']==0 for r in results),results
files=[dict(name=q.name,bytes=q.stat().st_size,sha256=hashlib.sha256(q.read_bytes()).hexdigest()) for q in sorted((root/'fixed').iterdir())]
proof=dict(at=datetime.datetime.now().astimezone().isoformat(),source_change='add frozen_cpu_reference.py verbatim from unchanged original oracle.py',image=image,results=results,fixed_source_files=files,existing_five_source_files_unchanged=True,source_PINS_and_independent_reference_SHA_preserved=True,original_ATOL_RTOL=[1e-8,1e-8],model_input_or_budget_or_numeric_functions_modified=False,new_model_or_event_attempt_used=False,A100_or_teacher_modified=False,qualified_full46=False)
(root/'proof.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','lbin@10.100.35.112','python3 -B -c '+shlex.quote(CODE)],input=json.dumps(dict(pins=pins,files={n:base64.b64encode((J/n).read_bytes()).decode() for n in pins})),text=True,capture_output=True)
(H/'source-alias-control-execution.json').write_text(json.dumps(dict(exit=r.returncode,stderr=r.stderr),indent=2)+'\n');assert r.returncode==0,r.stderr;(H/'source-alias-controls-on112.json').write_text(r.stdout+'\n');print(r.stdout)
