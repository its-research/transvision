"""Decode one existing qualified compact input and compare transport only."""
from pathlib import Path
import argparse,hashlib,importlib.util,json,os,sys,time,traceback
HERE=Path(__file__).resolve().parent

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()

def pinned(p,digest):
 assert p.is_file() and not any(x.is_symlink() for x in (p,*p.parents)) and sha(p)==digest
 return json.loads(p.read_bytes())

def write(p,value):
 with p.open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')

def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--contract',type=Path,required=True);ap.add_argument('--contract-sha256',required=True);a=ap.parse_args()
 assert sys.platform=='linux' and sys.version_info[:2]==(3,12) and not sys.flags.optimize
 c=pinned(a.contract,a.contract_sha256);assert c['kind']=='original1337_real0032_Linux_storage_transport_byte_comparison_v1'
 assert c['required_witnesses']==21861 and c['real_teacher_numeric_execution'] is False
 docs={k:pinned(Path('/metadata')/s['name'],s['sha256']) for k,s in c['metadata'].items()}
 sealed=docs['sealed'];storage=docs['storage'];assert sealed['decoded_sha256']==storage['output_sha256']=='e5722dc74b3b2d8d95efa5bd911d620245ffa1883c9f33ac81aef4d893c95aad'
 assert sealed['decoded_bytes']==storage['output_bytes']==1460817920
 assert sha(HERE/'original_reader.py')==c['reader_pins']['original_reader_SHA']
 assert sha(HERE/'candidate_reader.py')==c['reader_pins']['candidate_reader_SHA']
 assert sha(HERE/'qualified_linux_real0032_compare_core.py')==c['compare_core_SHA']
 old=load('original_real_Linux_transport_decoder',HERE/'original_reader.py')
 core=load('same_real_Linux_transport_comparison',HERE/'qualified_linux_real0032_compare_core.py')
 scratch=Path('/output/private-decoded');scratch.mkdir(exist_ok=False);start=time.monotonic();failure=None
 write(Path('/output/started.json'),dict(at=time.time(),contract_SHA=a.contract_sha256,CPU_affinity_observed=sorted(os.sched_getaffinity(0)),new_resource_caps=False,teacher_numeric_execution=False))
 try:
  with old.open_compressed('/sample/sequence-0.compact.sqlite.gz',stored_sha256=sealed['stored_sha256'],
     decoded_sha256=sealed['decoded_sha256'],decoded_bytes=sealed['decoded_bytes'],scratch_parent=scratch,
     max_scratch_bytes=2*1024**3,min_free_bytes=8*1024**3) as db:
   core.DB=Path(next(r[2] for r in db.execute('PRAGMA database_list') if r[1]=='main'))
   core.main()
   result=json.loads(Path('/output/full0032-storage-byte-comparison/result.json').read_bytes())
   assert result['all_witnesses_compared']==21861 and result['all_legacy_SQL_bytes_equal']
   assert result['all_raw_witness_SHA_passed'] and result['teacher_targets_recomputed'] is False
  assert not list(scratch.iterdir())
  assert sha(Path('/sample/sequence-0.compact.sqlite.gz'))==sealed['stored_sha256']
  assert sha(HERE/'candidate_reader.py')==c['reader_pins']['candidate_reader_SHA']
  assert sha(a.contract)==a.contract_sha256
  write(Path('/output/qualified-Linux-storage-only.json'),dict(all21861_legacy_SQL_bytes_equal=True,
   original_SQLite_SHA=storage['source_sha256'],physical_compact_SHA=sealed['decoded_sha256'],
   generated_and_full_real_transport_checks_passed=True,successful_private_scratch_released=True,
   original_compressed_input_preserved=True,teacher_targets_recomputed=False,teacher_numeric_acceptance=False,
   formal_resource_comparison=False,new_resource_caps=False,existing0060_modified=False,A100_modified=False))
 except BaseException:
  failure=traceback.format_exc();write(Path('/output/entry-failure.json'),dict(traceback=failure,automatic_retry=False));raise
 finally:
  write(Path('/output/entry-terminal.json'),dict(failure=failure,wall_seconds=time.monotonic()-start,
   teacher_numeric_execution=False,automatic_retry=False,source_deleted=False))

if __name__=='__main__':main()
