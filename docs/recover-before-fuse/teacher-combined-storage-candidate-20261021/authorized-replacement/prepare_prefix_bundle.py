"""Package pinned historical oracles with the prepared paired-prefix entry.

Byte/source controls only: no model inference or teacher target recomputation.
"""
import ast
import datetime
import hashlib
import json
from pathlib import Path
import shutil
import tarfile

P=Path(__file__).resolve().parent
C=P.parent
D=C.parent
F=D/'teacher-authorized-restart-20261011/four-A100-compact-20261020/portable-runtime-v2'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 pins={}
 files=['verify_portable_sequence_targets_candidate.py','collect_sequences.py']
 files += ['independent-storage-v2/'+name for name in ['oracle.py','trajectory.py','compact_teacher_live_reader.py','compact_teacher_live_oracle_adapter.py','native_rows.py','factors.py','frozen_tree.py','frozen_action.py']]
 for name in files:
  src=F/name;target=P/'prefix-oracle'/name
  target.parent.mkdir(parents=True,exist_ok=True)
  if target.exists():assert target.read_bytes()==src.read_bytes()
  else:shutil.copyfile(src,target)
  assert sha(target)==sha(src)
  ast.parse(target.read_text())
  pins[str(target.relative_to(P))]=sha(target)
 pins['verify_prefix_targets.py']=sha(P/'verify_prefix_targets.py')
 ast.parse((P/'verify_prefix_targets.py').read_text())
 (P/'prefix-oracle-source-pins.json').write_text(json.dumps(pins,indent=2)+'\n')
 old=json.loads((C/'readiness.json').read_text())['portable_source_bundle']
 srcbundle=C/'comparison-source-bundle.tar.gz'
 assert sha(srcbundle)==old['sha256'] and srcbundle.stat().st_size==old['bytes']
 output=P/'comparison-with-independent-targets.tar.gz'
 members={}
 with tarfile.open(output,'w:gz') as out:
  with tarfile.open(srcbundle) as original:
   for m in original:
    assert m.isfile() and m.name in old['members']
    stream=original.extractfile(m);data=stream.read();expected=old['members'][m.name]
    assert len(data)==expected['bytes'] and hashlib.sha256(data).hexdigest()==expected['sha256']
    import io
    out.addfile(m,io.BytesIO(data));members[m.name]=expected
  for name in list(pins)+['prefix-oracle-source-pins.json']:
   file=P/name;arc=str(file.relative_to(D));assert arc not in members
   out.add(file,arcname=arc,recursive=False)
   members[arc]=dict(bytes=file.stat().st_size,sha256=sha(file))
 with tarfile.open(output) as check:
  seen=set()
  for m in check:
   assert m.isfile() and m.name not in seen and m.name in members
   seen.add(m.name);data=check.extractfile(m).read();e=members[m.name]
   assert len(data)==e['bytes'] and hashlib.sha256(data).hexdigest()==e['sha256']
  assert seen==set(members)
 record=dict(created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),bundle=dict(path=str(output),bytes=output.stat().st_size,sha256=sha(output)),members=members,oracle_source_pins=pins,full_member_readback=True,paired_scope={'sequence':'0000','events':8},target_atol=1e-8,target_rtol=1e-8,remote_execution=False,full46_teacher_accepted=False)
 (P/'prefix-bundle-readiness.json').write_text(json.dumps(record,indent=2)+'\n')
 print(json.dumps({k:v for k,v in record.items() if k not in ('members','oracle_source_pins')}))
if __name__=='__main__':main()
