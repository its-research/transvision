"""Verify full metadata bytes and original upstream identity function; no replay."""
import ast,hashlib,json,datetime,sys
from pathlib import Path
from types import SimpleNamespace
R=Path(__file__).resolve().parent;ROOT=R.parents[2];sys.path.insert(0,str(ROOT))
import runpy
require_vehicle_binding=runpy.run_path(str(ROOT/'transvision/models/event_track_v2x/paper_evaluation_policy.py'))['require_vehicle_binding']
source=ROOT/'transvision/models/event_track_v2x/forest_training_data.py'
node=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='frozen_cache_identity');env={'json':json};exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),env)
raw=Path('/private/tmp/rbf-native3407-checkpoint.json').read_bytes();readback=json.loads((R/'seed3407-checkpoint-SSH112-readback.json').read_text());assert readback['all_registered_bytes_independently_read'];q={'checkpoint_sha256':readback['registered_artifacts']['checkpoint']['sha256']};assert hashlib.sha256(raw).hexdigest()==q['checkpoint_sha256'];ck=json.loads(raw)
base=Path('/Volumes/Data/test/recover-before-fuse/artifacts/v2v4real-motion-contract-and-9d-bridge-20261006T155046228454Z');rows=[]
for split in ('train','official_test'):
 root=base/f'{split}-seed3407/cache';mb=(root/'manifest.json').read_bytes();m=json.loads(mb);require_vehicle_binding(m['producer']);index={}
 for f in m['frames']:
  spec=f['metadata'];p=root/spec['path'];assert p.resolve().is_relative_to(root.resolve());b=p.read_bytes();assert hashlib.sha256(b).hexdigest()==spec['sha256'];v=json.loads(b);key=(v['sequence_id'],v['side'],v['frame_id']);assert key not in index;index[key]=(None,b)
 identity=env['frozen_cache_identity'](SimpleNamespace(index=index));assert identity==ck['frozen_cache_identity']
 rows.append(dict(split=split,manifest_sha256=hashlib.sha256(mb).hexdigest(),metadata_files_read=len(index),sequences=len(m['sequences']),all_metadata_bytes_verified=True,frozen_upstream_identity_matches_checkpoint=True,vehicle_binding_verified=True))
o=dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),seed=3407,checkpoint_sha256=q['checkpoint_sha256'],splits=rows,identity_function_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),payload_arrays_reverified=False,actual_model_load_executed=False,full_replay_accepted=False)
(R/'native3407-train-test-upstream-compatibility.json').write_text(json.dumps(o,indent=2)+'\n');print(json.dumps(o))
