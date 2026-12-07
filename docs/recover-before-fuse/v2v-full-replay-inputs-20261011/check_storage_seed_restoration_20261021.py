"""Restore sealed transport bytes and import sources locally; never dispatch or load models."""
import argparse
import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,choices=(1337,3407),required=True);seed=parser.parse_args().seed
    directory=HERE/f'full-scorer-seed{seed}-candidate-20261021/storage-optimized'
    package=json.loads((HERE/f'A100-complete-scorer-storage-payload-seed{seed}-20261021.json').read_text())
    assert sha(package['plan'])==package['plan_sha256']
    plan=json.loads(Path(package['plan']).read_text());assert plan['seed']==seed
    bootstrap=directory/'bootstrap_complete_scorer.py'
    pins=json.loads((directory/'storage-entry-pins.json').read_text())
    assert sha(bootstrap)==pins[bootstrap.name]
    spec=importlib.util.spec_from_file_location('restore_bootstrap',bootstrap);boot=importlib.util.module_from_spec(spec);spec.loader.exec_module(boot)
    originals={r['original_path']:r['sha256'] for r in plan['payload_members'].values() if r['kind']=='absolute_metadata'}
    assert all(Path(p).is_file() and sha(p)==h for p,h in originals.items())
    for name in ('cache_archive','source_metadata_archive'):
        record=plan[name];assert Path(record['path']).stat().st_size==record['bytes'] and sha(record['path'])==record['sha256']
    with tempfile.TemporaryDirectory(prefix=f'seed{seed}-scorer-restore-',dir='/Volumes/Data/test/recover-before-fuse/monitor-tmp') as temp:
        root=Path(temp)
        boot.unpack(plan['cache_archive']['path'],plan['cache_members'],root)
        boot.unpack(plan['source_metadata_archive']['path'],plan['payload_members'],root,payload=True)
        boot.check_restored_inputs(root,plan)
        program='''import hashlib,importlib,importlib.metadata,json,sys
from pathlib import Path
root=Path(sys.argv[1]);plan=json.loads(Path(sys.argv[2]).read_text())
sys.path[:0]=[str(root),str(root/'source')]
sys.path.append('/Users/lbin/.local/share/clearml/venv/lib/python3.12/site-packages')
names=['paper_native_cache','paper_nominal_admission','paper_evaluation_policy','forest_cache_stream','forest_tracking','forest_row_context','forest_training_checkpoint','forest_training_data','forest_training']
for name in names:importlib.import_module('transvision.models.event_track_v2x.'+name)
for name in ['score_cache_core','verify_cache_scores','scorer_storage']:
 m=importlib.import_module(name);path=Path(m.__file__).resolve();assert path.parent==root
 assert hashlib.sha256(path.read_bytes()).hexdigest()==plan['payload_members'][path.name]['sha256']
loaded={}
for name,module in list(sys.modules.items()):
 if name.startswith('transvision') and getattr(module,'__file__',None):
  path=Path(module.__file__).resolve();assert path.is_relative_to(root/'source'),str(path)
  member=str(path.relative_to(root));pin=hashlib.sha256(path.read_bytes()).hexdigest();assert pin==plan['payload_members'][member]['sha256'];loaded[member]=pin
print(json.dumps(dict(sealed_imports=loaded,versions={name:importlib.metadata.version(name) for name in ['numpy','scipy','torch','cryptography','cffi','pycparser']})))'''
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1')
        result=subprocess.run([sys.executable,'-I','-c',program,str(root),package['plan']],env=env,cwd=temp,capture_output=True,text=True,timeout=120)
        if result.returncode:
            failure=directory/'local-restoration-import-failure.json'
            with failure.open('x') as stream:json.dump(dict(seed=seed,restored_bytes_check_passed_before_import=True,stderr=result.stderr,script_sha256=sha(__file__),remote_task_failed=False,scientific_acceptance=False),stream,indent=2)
            raise RuntimeError('isolated source import failed: '+result.stderr[-4000:])
        imports=json.loads(result.stdout.strip().splitlines()[-1])
        boot.check_restored_inputs(root,plan)
    assert all(sha(p)==h for p,h in originals.items())
    report=dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),seed=seed,plan_sha256=package['plan_sha256'],bootstrap_sha256=sha(bootstrap),cache_files_restored=len(plan['cache_members']),payload_files_restored_or_existing_verified=len(plan['payload_members']),absolute_metadata_files_unchanged=len(originals),all_restored_bytes_verified=True,isolated_local_source_imports=imports,actual_Linux_runtime_tested=False,checkpoint_weights_restored=False,model_constructed=False,model_forward_executed=False,GPU_executed=False,resource_admitted=False,scientific_acceptance=False)
    target=directory/'local-restoration-import-control.json';assert not target.exists();target.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='isolated_local_source_imports'}))

if __name__=='__main__':main()
