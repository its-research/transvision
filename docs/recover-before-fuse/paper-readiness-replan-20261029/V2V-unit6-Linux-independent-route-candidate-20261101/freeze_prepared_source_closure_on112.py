"""Seal the prepared Linux source set on112; never assert runtime acceptance."""
from pathlib import Path
import subprocess,shlex,json,base64
D=Path(__file__).absolute().parent
remote=r'''
from pathlib import Path
import hashlib,json,datetime,base64
root=Path('/home/lbin/rbf-approved-V2V-unit6-control-preparation-20261101');ns=root/'namespace';base=ns/'local-workspace/transvision/docs/recover-before-fuse';U=base/'paper-readiness-replan-20261029/V2V-unit6-held-original-complete-preparation-20261030';L=base/'paper-readiness-replan-20261029/V2V-unit6-Linux-independent-route-candidate-20261101';Q=base/'V2V-fresh-state-query-cache-candidate-20261027'
paths=[L/n for n in ['runtime_readonly.py','qualified_query_cache_linux_entry.py','read_linux_source_aware_cases.py','run_complete_unit6_six_checks_linux.py','collect_unit6_six_checks_linux.py','complete_unit6_pipeline_linux_terminal_once.py','historical_archive_stream.py','collection_storage_admission.py','admit_registered_collection_storage_once.py','collection_capacity_proof_gate.py','failed_preservation_capacity_gate.py','route-source-pins.json','storage-route-source-pins.json']]
paths += [U/n for n in ['unit6_release_gate.py','specific-unit6-first-once-authorization.json','unit6-source-bound-execution-contract.json','unit6-release-identity.json','unit6-qualified-output-prefilter-bootstrap.py','run_complete_unit6_six_checks.py','collect_unit6_six_checks.py','collect_complete_unit6_candidate.py','collect_four_card_probe_once.py','readonly_four_gpu_resources.py']]
paths += [Q/n for n in ['qualified_query_cache_entry.py','oracle_query_cache_candidate.py','join_full81_qualified_query_cache_candidate.py','blas_readonly.py']]
rows=[]
for path in paths:
 assert path.is_file() and not any(p.is_symlink() for p in (path,*path.parents))
 before=path.stat();h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1024**2),b''):h.update(b)
 after=path.stat();assert (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns)
 rows.append(dict(relative_to_namespace=str(path.relative_to(ns)),bytes=after.st_size,sha256=h.hexdigest()))
result=dict(kind='prepared_Linux_unit6_source_closure_candidate_not_execution_qualification',at=datetime.datetime.now().astimezone().isoformat(),files=rows,source_file_count=len(rows),semantic_ATOL_RTOL=[1e-8,1e-8],factor_ATOL_RTOL=[1e-4,1e-4],original_producer_bootstrap_SHA256='43ea0c8f7c116420f98e7d146df0ea8d24ca72f7123de19e3b2930856911717e',source_preparation_only=True,historical_control_actual_payloads_present=False,full_runtime_preflight_passed=False,actual_collection_capacity_passed=False,producer_resource_probe_fresh=False,first_production_attempt_consumed=False,complete_runtime_route_qualified=False,failed_outputs_or_source_data_deleted=False,Mac_computation=False)
raw=(json.dumps(result,indent=2)+'\n').encode();path=L/'prepared-Linux-source-closure.json';assert not path.exists();path.write_bytes(raw)
print(json.dumps(dict(closure_sha256=hashlib.sha256(raw).hexdigest(),closure_bytes=len(raw),source_file_count=len(rows),complete_runtime_route_qualified=False,source_base64=base64.b64encode(raw).decode())))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],capture_output=True,text=True,timeout=45)
with (D/'prepared-source-closure-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr,Mac_computation=False),f)
assert r.returncode==0,r.stderr
result=json.loads(r.stdout)
with (D/'prepared-Linux-source-closure.json').open('xb') as f:f.write(base64.b64decode(result.pop('source_base64'),validate=True))
with (D/'prepared-Linux-source-closure-SHA-on112.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
