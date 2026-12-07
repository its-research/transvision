"""Build an explicit lossless-storage variant; never submit remote work."""
import ast
import base64
import hashlib
import json
from pathlib import Path
import zlib

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[3]
base = ROOT / 'teacher3407-two-card-candidate.py'
source = base.read_text()
tree = ast.parse(source)
node = next(n for n in tree.body if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == 'PATCHES' for t in n.targets))
patches = ast.literal_eval(node.value)
original = {k: v['sha256'] for k, v in patches.items()}
runtime = 'transvision/models/event_track_v2x/exclusive_witness_paper_runtime.py'
raw = zlib.decompress(base64.b64decode(patches[runtime]['data']))
old = b'from .exclusive_teacher_probe_witness import ExclusiveWitnessTeacher'
new = b'from .compact_teacher_probe_witness import CompactWitnessTeacher as ExclusiveWitnessTeacher'
assert raw.count(old) == 1
updates = {runtime: raw.replace(old, new)}
for name in ('compact_teacher_probe_witness.py', 'compact_witness_storage.py'):
    path = 'transvision/models/event_track_v2x/' + name
    updates[path] = (REPO / path).read_bytes()
for path, data in updates.items():
    ast.parse(data)
    patches[path] = {'sha256': hashlib.sha256(data).hexdigest(),
                     'data': base64.b64encode(zlib.compress(data)).decode()}
lines = source.splitlines(keepends=True)
lines[node.lineno-1:node.end_lineno] = ['PATCHES=' + repr(patches) + '\n']
source = ''.join(lines)
needle = " assert plan['two_card_scheduler_qualified'] is True and plan['two_card_resource_contract_qualified'] is True\n"
assert needle in source
source = source.replace(needle, needle + " assert plan['teacher_witness_storage']=='canonical_json_shared_list_chunks_v2'\n assert plan['compact_teacher_runtime_qualified'] is True\n")
helper = (ROOT / 'verified_archive_upload.py').read_text()
source = source.replace('def main():\n', helper + '\ndef main():\n', 1)
old_upload = "   task.upload_artifact(f'replay-rank{rank}',artifact_object=archive,wait_on_upload=True)"
assert source.count(old_upload) == 1
source = source.replace(old_upload, "   upload_verified_archive(task,f'replay-rank{rank}',archive)")
ast.parse(source)
out = ROOT / 'teacher3407-two-card-compact-candidate.py'
out.write_text(source)
plan = json.loads((ROOT / 'original-plan-readback.json').read_text())
old_recipe = hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(',',':')).encode()).hexdigest()
assert old_recipe == '0945776245e56f919266d321aded7250169fb7ca807ef71f25223b9577101218'
plan.update(bootstrap_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
            exclusive_patches={k:v['sha256'] for k,v in patches.items()},
            physical_gpu_count=2, admitted_GPU_UUIDs=[],
            two_card_scheduler_qualified=False, two_card_resource_contract_qualified=False,
            teacher_witness_storage='canonical_json_shared_list_chunks_v2',
            compact_teacher_runtime_qualified=False)
(ROOT / 'compact-plan-candidate.json').write_text(json.dumps(plan,indent=2)+'\n')
report = {'original_recipe_sha256':old_recipe,'base_source_sha256':hashlib.sha256(base.read_bytes()).hexdigest(),
          'compact_source_sha256':plan['bootstrap_sha256'],
          'original_module_hashes':original,'storage_modules':{k:patches[k]['sha256'] for k in updates},
          'runtime_change':'Only teacher class import changes; original frozen replay body and configuration preserved',
          'logical_world_size':plan['world_size'],'physical_GPU_count':2,
          'scientific_acceptance':False,'dispatched':False,
          'remaining':'Exact frozen-runtime parity, full train target/readback qualification, real GPU and storage admission'}
(ROOT / 'compact-build-report.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
