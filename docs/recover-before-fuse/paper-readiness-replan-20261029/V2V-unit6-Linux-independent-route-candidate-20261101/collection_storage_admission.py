"""112-only exact archive capacity admission; frozen collection stays unchanged.

The preflight consumes a full registered compressed stream without retaining or
extracting its payload. Subsequent collection must still use the frozen original
collector and its independent per-file SHA checks. No limits are imposed.
"""
from pathlib import Path,PurePosixPath
import gzip,hashlib,tarfile,shutil
from historical_archive_stream import ExactArchiveReader

REPLAY_FILES={'plan.json','predictions.jsonl','audit.jsonl','timings.json','resources.json','sequence-0.sqlite','receipt.json'}

def archive_sizes(source,*,archive_bytes,archive_sha256,seal):
 assert seal['events']==304 and set(seal['files'])==REPLAY_FILES
 root='complete-unit-0006';prefix=root+'/replay/'
 stream=ExactArchiveReader(source,archive_bytes);seen=set();replay=set();total=0;count=0
 with gzip.GzipFile(fileobj=stream,mode='rb') as gz:
  with tarfile.open(fileobj=gz,mode='r|') as tar:
   for member in tar:
    name=member.name;path=PurePosixPath(name)
    assert not path.is_absolute() and '..' not in path.parts
    assert path.parts and path.parts[0]==root and (member.isfile() or member.isdir())
    assert name not in seen;seen.add(name)
    if member.isdir():continue
    assert type(member.size) is int and member.size>=0
    total+=member.size;count+=1
    if name.startswith(prefix):
     relative=name[len(prefix):];assert relative in REPLAY_FILES
     assert member.size==seal['files'][relative]['bytes'];replay.add(relative)
  while gz.read(1024**2):pass
 while stream.read(1024**2):pass
 assert stream.bytes==archive_bytes and stream.digest.hexdigest()==archive_sha256
 assert replay==REPLAY_FILES
 return dict(compressed_bytes=stream.bytes,compressed_sha256=stream.digest.hexdigest(),all_materialized_member_bytes=total,file_count=count,replay_file_count=len(replay),all_archive_member_sizes_observed=True,gzip_CRC_and_ISIZE_checked=True,payload_retained_or_extracted=False,per_member_numeric_or_SHA_acceptance_claimed=False)

def capacity(plan,registered_artifacts,*,storage_kind,available_bytes,MemAvailable_bytes):
 assert storage_kind in ['shared_memory','disk']
 assert type(available_bytes) is int and available_bytes>=0
 assert type(MemAvailable_bytes) is int and MemAvailable_bytes>=0
 assert type(plan['all_materialized_member_bytes']) is int and plan['all_materialized_member_bytes']>=0
 sizes=[r['bytes'] for r in registered_artifacts.values()]
 assert sizes and all(type(n) is int and n>0 for n in sizes)
 # The selected frozen scorer input has an independently verified exact size.
 scorer_input_bytes=26690158;output_and_log_reserve_bytes=512*1024**2
 required=sum(sizes)+plan['all_materialized_member_bytes']+scorer_input_bytes+output_and_log_reserve_bytes
 floor=64*1024**2 if storage_kind=='shared_memory' else 8*1024**3
 admitted=available_bytes>required+floor
 if storage_kind=='shared_memory':admitted=admitted and MemAvailable_bytes>required+8*1024**3
 else:admitted=admitted and MemAvailable_bytes>8*1024**3
 return dict(admitted=admitted,storage_kind=storage_kind,registered_artifact_bytes=sum(sizes),all_extracted_bytes=plan['all_materialized_member_bytes'],selected_scorer_input_bytes=scorer_input_bytes,output_and_log_reserve_bytes=output_and_log_reserve_bytes,required_bytes=required,available_bytes=available_bytes,MemAvailable_bytes=MemAvailable_bytes,resource_caps_added=False,original_collector_and_per_member_SHA_still_required=True,numeric_or_model_executed=False)

def current_resources(path):
 path=Path(path);assert path.exists() and path.is_dir() and not path.is_symlink()
 mem=int(next(r.split()[1] for r in Path('/proc/meminfo').read_text().splitlines() if r.startswith('MemAvailable:')))*1024
 return dict(available_bytes=shutil.disk_usage(path).free,MemAvailable_bytes=mem)
