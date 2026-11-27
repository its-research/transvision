"""Verify staged sequence bytes against a pinned original rank inventory; no numeric execution."""
from pathlib import Path,PurePosixPath
import argparse,datetime,hashlib,json,re
import stage_verified_sequence as stage
STAGER_SHA='6bd6838fa82d481601c88d5e6a3ee463a2ec774e4ea660184139af910dac031f'

def bind(directory,ready_sha,inventory,rank,sequence):
 assert not __import__('sys').flags.optimize
 directory=stage.ordinary(directory);assert directory.is_dir() and directory.is_relative_to(stage.BASE)
 ready_path=stage.ordinary(directory/'staging-ready.json');assert stage.digest(ready_path)==ready_sha
 assert not (directory/'staging-failure.json').exists()
 ready=json.loads(ready_path.read_bytes());started=json.loads(stage.ordinary(directory/'staging-started.json').read_bytes())
 assert ready['ready'] is True and ready['numeric_execution'] is False and ready['independent_teacher_accepted'] is False
 assert ready['source_deleted'] is False and ready['successful_or_failed_scratch_deleted'] is False
 assert ready['rank']==started['rank']==rank and ready['sequence']==started['sequence']==sequence
 assert ready['complete_archive_sha256']==started['expected_archive_sha256']==inventory['archive_sha256']
 assert ready['complete_archive_bytes']==started['expected_archive_bytes']==inventory['archive_bytes']
 expected={r['name']:r for r in inventory['files']};assert len(expected)==len(inventory['files'])==ready['all_inventory_file_members_streamed']
 prefix=f'rank-{rank}/{sequence}/';selected={k:v for k,v in expected.items() if k.startswith(prefix)};assert len(selected)==7
 records=ready['staged_members'];assert len(records)==7 and {r['archive_member'] for r in records}==set(selected)
 assert len({r['path'] for r in records})==7
 assert ready['staged_payload_bytes']==started['selected_member_bytes']==sum(r['bytes'] for r in selected.values())
 allowed={r['path'] for r in records}|{'staging-ready.json','staging-started.json'}
 assert {p.name for p in directory.iterdir()}==allowed
 proofs=[]
 for r in records:
  relative=PurePosixPath(r['path']);assert len(relative.parts)==1 and relative.name not in ('','.','..')
  assert relative.name==PurePosixPath(r['archive_member']).name and r['archive_member'].startswith(prefix)
  expected_row=selected[r['archive_member']];assert type(r['bytes']) is int and r['bytes']==expected_row['bytes']
  assert re.fullmatch('[0-9a-f]{64}',r['sha256'])
  assert r['historical_member_sha_present']==bool(expected_row.get('sha256'))
  if expected_row.get('sha256'):assert r['sha256']==expected_row['sha256']
  p=stage.ordinary(directory/r['path']);assert p.is_file();before=p.stat();assert before.st_size==r['bytes']
  assert stage.digest(p)==r['sha256'];after=p.stat()
  assert (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns)
  proofs.append({'path':str(p),'archive_member':r['archive_member'],'bytes':r['bytes'],'sha256':r['sha256']})
 assert stage.digest(ready_path)==ready_sha
 return {'at':datetime.datetime.now().astimezone().isoformat(),'kind':'original_teacher_sequence_staged_bytes_consumer_binding','task_id':stage.TASK,'rank':rank,'sequence':sequence,'staging_receipt_path':str(ready_path),'staging_receipt_sha256':ready_sha,'original_archive_sha256':inventory['archive_sha256'],'original_archive_bytes':inventory['archive_bytes'],'all_seven_staged_members_independently_reread':True,'members':proofs,'staged_payload_bytes':sum(r['bytes'] for r in proofs),'staged_bytes_bound_for_later_admitted_consumer':True,'numerical_execution':False,'independent_teacher_accepted':False,'peak_disk_lifecycle_qualified':False,'cleanup_performed':False}

def main():
 ap=argparse.ArgumentParser(description=__doc__)
 for name in ('index','inventory','stage','output'):ap.add_argument('--'+name,type=Path,required=True)
 for name in ('index','inventory','staging-receipt'):ap.add_argument('--'+name+'-sha256',required=True)
 ap.add_argument('--rank',type=int,required=True);ap.add_argument('--sequence',required=True);a=ap.parse_args()
 assert not __import__('sys').flags.optimize and stage.digest(Path(stage.__file__))==STAGER_SHA
 assert type(a.rank) is int and 0<=a.rank<8 and len(a.sequence)==4 and a.sequence.isdecimal()
 inventory=stage.load_inventory(a.index,a.index_sha256,a.inventory,a.inventory_sha256,a.rank)
 result=bind(a.stage,a.staging_receipt_sha256,inventory,a.rank,a.sequence)
 assert stage.digest(a.index)==a.index_sha256 and stage.digest(a.inventory)==a.inventory_sha256
 out=stage.ordinary(a.output);assert out.is_relative_to(stage.BASE) and out.parent.is_dir() and not out.exists()
 result.update(index_sha256=a.index_sha256,inventory_sha256=a.inventory_sha256,stager_sha256=STAGER_SHA,consumer_binding_entry_sha256=stage.digest(Path(__file__)))
 stage.save(out,result);print(json.dumps({'seven_member_bytes_bound':True,'numeric_execution':False,'independent_teacher_accepted':False}))
if __name__=='__main__':main()
