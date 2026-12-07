"""Test-only frozen trajectory through the exact cached compact SQL transport."""
from pathlib import Path
import argparse,hashlib,importlib.util,json,sys
R=Path('/Volumes/Data/test/recover-before-fuse');C=Path(__file__).resolve().parent
SOURCE=R/'source-freezes/rbf-independent-exclusive-teacher-capacity-model-bound-v1-20261002/trajectory.py'
READER=C.parent/'candidate_reader.py';ADAPTER=R/'local-workspace/transvision/tools/event_track_v2x/compact_teacher_oracle_adapter.py'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=argparse.ArgumentParser()
for n in ('database','database-sha256','contract','contract-sha256','source-manifest-sha256','output'):p.add_argument('--'+n,required=True)
a=p.parse_args();db=Path(a.database).resolve();assert db.is_relative_to(C.resolve()) and db.suffix=='.sqlite'
assert sha(db)==a.database_sha256 and sha(a.contract)==a.contract_sha256
c=json.loads(Path(a.contract).read_text());assert c['fixture_only'] is True and c['fixture_sha256']==a.database_sha256
assert sha(SOURCE)=='37ddf0a7437064d41f6df36a0879eb67b19a430e306c2fb1c8d6e48827c894a9'
assert sha(READER)=='99e985781b8b3edaafe45ac2d310684ba5a28d057ac3d89496912796b07b23cd'
assert sha(ADAPTER)=='8fe811b32ba8a1e41813184a90f5eebb58335f06799affc7b485fb65ed24cdcb'
s=importlib.util.spec_from_file_location('compact_teacher_reader',READER);reader=importlib.util.module_from_spec(s);sys.modules['compact_teacher_reader']=reader;s.loader.exec_module(reader)
s=importlib.util.spec_from_file_location('fixture_original_adapter',ADAPTER);adapter=importlib.util.module_from_spec(s);s.loader.exec_module(adapter)
s=importlib.util.spec_from_file_location('fixture_original_trajectory',SOURCE);oracle=importlib.util.module_from_spec(s);s.loader.exec_module(oracle)
with adapter.bind_compact_sqlite(db,a.database_sha256,[(oracle,sha(SOURCE))]) as transport:
 result=oracle.verify_database(db,a.database_sha256);opens=transport.open_count;assert opens>=1
assert sha(db)==a.database_sha256
record={'kind':'original_complete_trajectory_isolated_v1','status':'completed','database_sha256':a.database_sha256,
 'contract_sha256':a.contract_sha256,'source_manifest_sha256':a.source_manifest_sha256,'worker_sha256':sha(__file__),
 'transport_open_count':opens,'oracle_result':result,'original_trajectory_invocations':1,'numerical_tolerances':[1e-8,1e-8]}
with Path(a.output).open('x') as f:json.dump(record,f,allow_nan=False)
