"""Check concrete0008 grant boundaries and retained full result postconditions offline."""
from pathlib import Path
import ast,copy,hashlib,importlib.util,json,datetime
P=Path(__file__).resolve().parent

def load(name):
 spec=importlib.util.spec_from_file_location(name,P/(name+'.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);compile(m.REMOTE,name+'-remote','exec');return m
control=load('control_first0008_once');collect=load('collect_first0008_once')
manifest_sha=control.sha(P/'candidate-stage-manifest.json');controller_sha=control.sha(P/'control_first0008_once.py')
# Synthetic evidence only: never saved as an actual human grant.
auth=dict(approved=True,direct_human_reply_received=True,scope='original1337_first0008_full_independent_numeric_once',stage_manifest_SHA=manifest_sha,controller_SHA=controller_sha,stage_count=1,source_preflight_count=1,execution_count=1,preserve_current_tasks=True,semantic_ATOL_RTOL=[1e-8,1e-8],factor_ATOL_RTOL=[1e-4,1e-4],sequence='0008',seed=1337,expected_events=196,expected_factor_rows=10579,source_task='da292c8e4a084b689f8b1daedbc42cbd',automatic_retry=False)
checks=[]
for mode in ['stage','preflight','numeric']:
 control.validate_authorization(auth,mode,manifest_sha,controller_sha);checks.append('synthetic exact scope '+mode+' accepted without remote execution')
for key,value in [('approved',False),('direct_human_reply_received',False),('scope','original1337_first0037_full_independent_numeric_once'),('stage_manifest_SHA','0'*64),('controller_SHA','0'*64),('stage_count',2),('source_preflight_count',2),('execution_count',2),('preserve_current_tasks',False),('semantic_ATOL_RTOL',[1e-7,1e-7]),('factor_ATOL_RTOL',[1e-3,1e-3]),('sequence','0037'),('seed',3407),('expected_events',auth['expected_events']+1),('expected_factor_rows',auth['expected_factor_rows']+1),('source_task','other'),('automatic_retry',True)]:
 candidate=copy.deepcopy(auth);candidate[key]=value
 try:control.validate_authorization(candidate,'numeric',manifest_sha,controller_sha)
 except (AssertionError,KeyError):checks.append(key+' mismatch rejected')
 else:raise AssertionError('scope mismatch accepted: '+key)
for filename in ['control_first0008_once.py','collect_first0008_once.py']:
 raw=(P/filename).read_text();ast.parse(raw);assert 'if __name__' in raw;checks.append(filename+' local and remote syntax passed')
remote=control.REMOTE
assert "'--gpus','all'" in remote
assert all(t not in remote for t in ['CUDA_VISIBLE_DEVICES','--cpus','--cpuset','--memory=','--pids-limit','OMP_NUM_THREADS=','OPENBLAS_NUM_THREADS='])
checks.append('GPU visibility retained; no CPU RAM thread affinity or GPU mask added')
assert "with path.open('x')" in remote and "marker=root/(mode+'-request.json')" in remote
assert "assert not root.exists()" in remote and "assert name not in" in remote
checks.append('exclusive stage root mode markers and container name prevent duplicate attempts')
assert "pre['actual_container_exit_code']==0" in remote and "observed['numeric_oracle_called'] is False" in remote
checks.append('numeric requires completed source-only container preflight')
collector=(P/'collect_first0008_once.py').read_text()
for condition in ["d['state']['ExitCode']==0", "report['unchanged_six_oracles_complete']", "context['complete_original_sequence']", "factor['factor_report']['rows']==10579", "factor['factor_report']['rtol']==1e-4", "common.original_postconditions(n)", "all7_original_source_members_current_SHA_reread=True", "archive.hash==c['archive_sha256']", "sha(original)==member['sha256']", "full46_accepted=False", "priority_training_admitted=False"]:
 assert condition in collector,condition
checks.append('complete original postconditions factors SHA provenance and cohort boundaries retained')
manifest=json.loads((P/'candidate-stage-manifest.json').read_text());assert len(manifest['files'])==19 and manifest['total_bytes']==sum(r['bytes'] for r in manifest['files']);assert len({r['name'] for r in manifest['files']})==19
for row in manifest['files']:
 rel=Path(row['name']);assert not rel.is_absolute() and '..' not in rel.parts
 if row['name'].endswith('.gz'):
  assert Path(row['source']).stat().st_size==row['bytes']
 else:assert Path(row['source']).stat().st_size==row['bytes'] and control.sha(row['source'])==row['sha256']
checks.append('19 stage paths and total bytes validated; small files full SHA; sealed gzip SHA qualified in0008 completed flow')
post=collect.POSTCHECK;assert control.sha(post)=='61a6ea943a1206fdb77364ee12ac2a8ba7f1291db4f0b4df47effeeb4e8467bc';checks.append('original complete report postcondition source SHA unchanged')
record=dict(at=datetime.datetime.now().astimezone().isoformat(),passed=len(checks),checks=checks,synthetic_grant_never_persisted=True,SSH_or_ClearML_calls=0,container_calls=0,numeric_oracles_executed=0,source_staging=False,manifest_SHA=manifest_sha,controller_SHA=controller_sha,collector_SHA=control.sha(P/'collect_first0008_once.py'),full_numerical_acceptance=False)
with (P/'once-control-and-collection-offline-checks.json').open('x') as f:json.dump(record,f,ensure_ascii=False,indent=2);f.write('\n')
print(json.dumps(dict(passed=len(checks),execution=False,record=str(P/'once-control-and-collection-offline-checks.json'))))
