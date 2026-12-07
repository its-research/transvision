"""Test-only frozen trajectory worker; accepts only the named synthetic fixtures."""
from pathlib import Path
import argparse,hashlib,importlib.util,json
R=Path('/Volumes/Data/test/recover-before-fuse')
ROOT=R/'artifacts/rbf-exclusive-teacher-initial-trajectory-Linux-CPU-controls-v1-20261002'
SOURCE=R/'source-freezes/rbf-independent-exclusive-teacher-capacity-model-bound-v1-20261002/trajectory.py'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=argparse.ArgumentParser()
for n in ('database','database-sha256','contract','contract-sha256','source-manifest-sha256','output'):p.add_argument('--'+n,required=True)
a=p.parse_args();db=Path(a.database).resolve();assert db.is_relative_to(ROOT.resolve()) and db.suffix=='.sqlite'
assert sha(db)==a.database_sha256 and sha(a.contract)==a.contract_sha256
c=json.loads(Path(a.contract).read_text());assert c['fixture_only'] is True and c['fixture_sha256']==a.database_sha256
assert sha(SOURCE)=='37ddf0a7437064d41f6df36a0879eb67b19a430e306c2fb1c8d6e48827c894a9'
s=importlib.util.spec_from_file_location('isolated_synthetic_frozen_trajectory',SOURCE);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
result=m.verify_database(db,a.database_sha256);assert sha(db)==a.database_sha256
record={'kind':'original_complete_trajectory_isolated_v1','status':'completed','database_sha256':a.database_sha256,
 'contract_sha256':a.contract_sha256,'source_manifest_sha256':a.source_manifest_sha256,'worker_sha256':sha(__file__),
 'transport_open_count':1,'oracle_result':result,'original_trajectory_invocations':1,'numerical_tolerances':[1e-8,1e-8]}
with Path(a.output).open('x') as f:json.dump(record,f,allow_nan=False)
