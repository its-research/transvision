"""Collect a completed first local rank0/1 flow; no repeat extraction or large SHA scan."""
from pathlib import Path
import argparse,datetime,hashlib,json
P=Path(__file__).resolve().parent
KNOWN={0:dict(entry_SHA='90185a435e436f40c50a542414dd1d0d4c8992a65641c26835138da5dca3238c',prior_SHA='65cbd0a72d149d076d62f973d0178e3ac69a1b066dbb5ce130aff7be89411aca'),1:dict(entry_SHA='0b8e324859fab420f3484c3280231817200917502ff19c7d7807143dd9905c40',prior_SHA='5d498fb80f2d099b0eb1d6cfb7abf3b2172fb84d73d0b61a7b6df093812781ac')}
def ref(p):
 p=Path(p);b=p.read_bytes();return dict(path=str(p.resolve()),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def load(pin):assert ref(pin['path'])==pin;return json.loads(Path(pin['path']).read_bytes())
def identity(p):
 p=Path(p);assert p.is_file() and not any(q.is_symlink() for q in [p,*p.parents]);s=p.stat();return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]
def collect(rank):
 assert rank in KNOWN
 root=P/('teacher1337-local-rank'+str(rank)+'-source-materialization-20261031');out=root/'complete-local-source-qualified-followup.json'
 if out.exists():
  old=json.loads(out.read_bytes());assert old['rank']==rank and old['source_task']=='da292c8e4a084b689f8b1daedbc42cbd'
  load(old['materialization_complete_receipt']);load(old['actual_exit']);load(old['original_registered_member_receipt'])
  for path,pin in old['qualified_file_stat_identities'].items():assert identity(path)==pin
  return dict(state='already_collected_original_receipt_and_file_identities_unchanged',receipt=ref(out),new_source_or_numeric_execution=False)
 attempt=root/'attempt-once';end=attempt/'actual-exit.json'
 if not end.exists():return dict(state='await_same_original_process_terminal',rank=rank,new_attempt_or_retry=False)
 e=json.loads(end.read_bytes());assert e['exit_code']==0 and e['complete_receipt_written'],'Failure preserved; never auto retry'
 start=json.loads((attempt/'actual-start.json').read_bytes());launch=json.loads((root/'launch-once.json').read_bytes());assert launch['PID']==start['PID'] and launch['entry_SHA']==start['entry']['sha256']==KNOWN[rank]['entry_SHA']
 assert ref(start['entry']['path'])==start['entry']
 proof_path=attempt/'complete-original-files-readback.json';x=json.loads(proof_path.read_bytes());assert x['kind']=='first_local_teacher1337_rank'+str(rank)+'_original_source_materialization_v1'
 prior=load(x['source_receipt']);assert x['source_receipt']['sha256']==KNOWN[rank]['prior_SHA'] and prior['rank']==rank
 assert x['source_task']==prior['source_task']=='da292c8e4a084b689f8b1daedbc42cbd' and start['sequences']==x['sequences']==prior['sequences']
 assert not x['numeric_execution'] and not x['teacher_qualified'] and not x['source_transfer'] and not x['originals_deleted']
 assert x['all42_original_member_stream_and_independent_disk_SHA_passed'] and x['all49_member_names_sizes_types_and_directories_checked'] and x['registered_size_SHA_URL_before_after_passed']
 assert x['whole_archive_compressed_SHA']==prior['archive_sha256'] and x['whole_archive_compressed_bytes']==prior['archive_bytes']
 assert identity(x['source_archive_path'])==x['original_archive_stat_identity_before_after']==start['source_identity']
 expected={r['name']:r for r in prior['files']};assert len(expected)==42
 logs=[json.loads(s) for s in (attempt/'progress.jsonl').read_text().splitlines()];done={r['member']:r for r in logs if r['phase']=='original_member_SHA_established'};assert set(done)==set(expected)
 files=[];identities={}
 for r in x['files']:
  a=expected[r['name']];b=done[r['name']];assert r['bytes']==a['bytes']==b['bytes'] and r['sha256']==a['sha256']==b['sha256']
  q=Path(r['path']);assert q.is_relative_to(attempt/'original') and q.stat().st_size==r['bytes'];identities[str(q)]=identity(q)
  files.append(dict(archive_member=r['name'],path=str(q),bytes=r['bytes'],sha256=r['sha256'],stream_and_independent_disk_SHA_completed_at=b['at']))
 assert len(files)==42 and sum(r['bytes'] for r in files)==x['payload_bytes']==prior['unpacked_file_bytes']
 value=dict(at=datetime.datetime.now().astimezone().isoformat(),kind='first_local_rank_original_source_materialization_collection_v1',rank=rank,source_task=x['source_task'],sequences=x['sequences'],materialization_complete_receipt=ref(proof_path),actual_exit=ref(end),original_registered_member_receipt=x['source_receipt'],archive_path=x['source_archive_path'],archive_bytes=x['whole_archive_compressed_bytes'],archive_sha256=x['whole_archive_compressed_SHA'],archive_stat_identity=identity(x['source_archive_path']),all_original42_stream_and_independent_disk_SHA_receipts_verified=True,original49_member_names_types_sizes_and_directories_checked=True,registered_artifact_before_after_passed=True,files=files,qualified_file_stat_identities=identities,full_large_payload_SHA_not_repeated_by_this_metadata_collection=True,SHA_readback_times_are_per_member_not_retimed=True,actual_started=start['at'],actual_finished=e['at'],wall_seconds=x['wall_seconds'],process_CPU_seconds=x['process_CPU_seconds'],source_transfer=False,numeric_execution=False,new_teacher_qualified_sequences=0,all_originals_preserved=True,full_A_K_complete=False)
 with out.open('x') as f:json.dump(value,f,indent=2);f.write('\n')
 return dict(state='complete_local_source_only',rank=rank,receipt=ref(out),original_files=42,payload_bytes=x['payload_bytes'],wall_seconds=x['wall_seconds'],new_source_or_numeric_execution=False)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--rank',type=int,choices=[0,1],required=True);a=ap.parse_args();print(json.dumps(collect(a.rank)))
if __name__=='__main__':main()
