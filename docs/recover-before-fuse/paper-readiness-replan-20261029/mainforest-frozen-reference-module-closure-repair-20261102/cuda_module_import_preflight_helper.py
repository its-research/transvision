def verify_cuda_module_closure(job,workspace):
 # No database/model inputs; use the exact interpreter and cwd of the later child.
 root=Path(job)/'cuda-fresh';pins=json.loads((Path(job)/'source-pins.json').read_bytes())
 names=['oracle.py','frozen_cpu_reference.py','independent_batched_history.py','full_sequence_GPU_candidate.py','bulk_kernel_candidate.py','qualify_bulk_full_sequence_module_fix.py']
 for name in names:assert sha(root/name)==pins['cuda-fresh/'+name]
 assert pins['cuda-fresh/frozen_cpu_reference.py']==pins['cuda-fresh/oracle.py']=='46d5f6b474202961077e43f9c572f6ecfb0a98e992e9f4b19fcd37cccfce1c58'
 assert (root/'frozen_cpu_reference.py').read_bytes()==(root/'oracle.py').read_bytes()
 code="""
from pathlib import Path
import sys,json,hashlib
import independent_batched_history as backend
import frozen_cpu_reference as original
import full_sequence_GPU_candidate as candidate
import bulk_kernel_candidate as bulk
root=Path.cwd();assert Path(original.__file__).resolve()==root/'frozen_cpu_reference.py'
assert hashlib.sha256(Path(original.__file__).read_bytes()).hexdigest()=='46d5f6b474202961077e43f9c572f6ecfb0a98e992e9f4b19fcd37cccfce1c58'
assert original.ATOL==original.RTOL==candidate.ATOL==candidate.RTOL==1e-8
bulk.make_kernel(candidate.Kernel)
print(json.dumps(dict(only_module_import_and_source_checks=True,original_CPU_reference_loaded=True,NumPy=sys.modules['numpy'].__version__,GPU_or_model_or_database_math_executed=False,full_numeric_acceptance=False)))
"""
 run=subprocess.run([sys.executable,'-B','-c',code],cwd=root,env=dict(os.environ,PYTHONPATH=str(root)),capture_output=True,text=True)
 result=dict(exit=run.returncode,stdout=run.stdout,stderr=run.stderr,source_files={n:pins['cuda-fresh/'+n] for n in names},numerical_or_model_inputs_supplied=False)
 durable(Path(workspace)/'cuda-module-preflight.json',result)
 assert run.returncode==0,run.stderr
 observed=json.loads(run.stdout);assert observed['original_CPU_reference_loaded'] is True and observed['GPU_or_model_or_database_math_executed'] is False
 return result

