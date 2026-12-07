"""Storage-only comparison on sealed real witnesses. No replay, model, or labels recomputed."""
import ast,datetime,hashlib,importlib.util,json,shutil,sqlite3,statistics,tarfile,tempfile,time,types
from pathlib import Path
D=Path(__file__).resolve().parent
ARCHIVES=Path('/Volumes/Data/test/recover-before-fuse/teacher3407-sequence-precollection-20261021')
TMP=Path('/Volumes/Data/test/recover-before-fuse/monitor-tmp')
def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024**2),b''):h.update(b)
 return h.hexdigest()
def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def method(path,codec,new):
 tree=ast.parse(path.read_text());c=next(n for n in tree.body if isinstance(n,ast.ClassDef));f=next(n for n in c.body if isinstance(n,ast.FunctionDef) and n.name=='_store_witness')
 env=dict(time=time,canonical=codec.canonical,store=codec.store)
 if new:env['store_with_size']=codec.store_with_size
 exec(compile(ast.Module(body=[f],type_ignores=[]),str(path),'exec'),env)
 return env['_store_witness']
def tables(db):
 return {name:list(db.execute('SELECT sha,raw_bytes,payload FROM '+name+' ORDER BY sha')) for name in ('priority_probe_witnesses','priority_witness_chunks')}
def table_hash(db):
 h=hashlib.sha256()
 for name,rows in tables(db).items():
  h.update(name.encode())
  for sha,size,payload in rows:h.update(sha.encode());h.update(str(size).encode());h.update(hashlib.sha256(payload).digest())
 return h.hexdigest()
def new_state(codec):
 db=sqlite3.connect(':memory:');codec.create_tables(db);db.commit()
 return types.SimpleNamespace(db=db,_witness_encoding_seconds=0.,_witness_peak_raw_encoding_bytes=0)
def main():
 old=module('original_codec',D/'original_storage.py');new=module('candidate_codec',D/'compact_witness_storage.py')
 f=method(D/'original_teacher.py',old,False);g=method(D/'compact_teacher_probe_witness.py',new,True)
 pins=json.loads((D/'candidate-source-record.json').read_text())
 assert digest(D/'original_storage.py')==pins['original_storage_sha256'];assert digest(D/'compact_witness_storage.py')==pins['candidate_storage_sha256']
 assert digest(D/'original_teacher.py')==pins['original_teacher_sha256'];assert digest(D/'compact_teacher_probe_witness.py')==pins['candidate_teacher_sha256']
 fixtures=[];sources=[]
 with tempfile.TemporaryDirectory(prefix='teacher-witness-encoding-',dir=TMP) as temp:
  for key in ('replay-rank0-sequence0000','replay-rank3-sequence0004'):
   record=json.loads((ARCHIVES/(key+'-storage')).read_text());dbrow=next(x for x in record['members'] if x['path'].endswith('.sqlite'))
   assert shutil.disk_usage(temp).free>dbrow['bytes']+1024**3
   database=Path(temp)/(key+'.sqlite');matched=False
   with tarfile.open(ARCHIVES/key,'r|gz') as source:
    for m in source:
     if m.name!=record['archive_member_root']+'/'+dbrow['path']:continue
     assert m.isfile() and not matched;matched=True;h=hashlib.sha256();count=0
     with database.open('xb') as out:
      stream=source.extractfile(m)
      for chunk in iter(lambda:stream.read(1024**2),b''):out.write(chunk);h.update(chunk);count+=len(chunk)
     assert count==dbrow['bytes'] and h.hexdigest()==dbrow['sha256']
   assert matched
   db=sqlite3.connect(database.as_uri()+'?mode=ro&immutable=1',uri=True)
   count=db.execute('SELECT count(*) FROM priority_probe_witnesses').fetchone()[0]
   selections=[]
   for index in sorted({0,count//2,count-1}):
    sha,size=db.execute('SELECT sha,raw_bytes FROM priority_probe_witnesses ORDER BY raw_bytes,sha LIMIT 1 OFFSET ?',(index,)).fetchone()
    raw=old.read(db,sha);assert len(raw)==size and hashlib.sha256(raw).hexdigest()==sha
    value=json.loads(raw);assert old.canonical(value)==raw
    fixtures.append((key,index,sha,raw,value));selections.append(dict(size_order_index=index,sha256=sha,raw_bytes=size))
   db.close();database.unlink()
   sources.append(dict(archive=key,database_sha256=dbrow['sha256'],full_database_bytes_verified=True,witness_count=count,selections=selections))
   print(json.dumps(dict(stage='real_witness_fixture_readback',source=key,count=count,selected=selections)),flush=True)
 results=[]
 for key,index,pin,raw,value in fixtures:
  timings={'original':[],'candidate':[]};duplicates={'original':[],'candidate':[]};hashes=set()
  # Alternate execution order across three paired repetitions; includes complete method time.
  for rep in range(3):
   states={}
   for label,codec,fn in ([('original',old,f),('candidate',new,g)] if rep%2==0 else [('candidate',new,g),('original',old,f)]):
    state=new_state(codec);start=time.perf_counter();got=fn(state,value);timings[label].append(time.perf_counter()-start)
    assert got==pin and state._witness_peak_raw_encoding_bytes==len(raw)
    assert codec.read(state.db,pin)==raw;hashes.add(table_hash(state.db))
    before=tables(state.db);start=time.perf_counter();assert fn(state,value)==pin;duplicates[label].append(time.perf_counter()-start)
    assert tables(state.db)==before and state._witness_peak_raw_encoding_bytes==len(raw);states[label]=state
   assert tables(states['original'].db)==tables(states['candidate'].db)
   for s in states.values():s.db.close()
  assert len(hashes)==1
  results.append(dict(source=key,size_order_index=index,witness_sha256=pin,raw_bytes=len(raw),complete_method_seconds=timings,existing_witness_seconds=duplicates,identical_SQL_rows_and_payloads=True,identical_raw_bytes_and_SHA=True,identical_peak_raw_byte_accounting=True,table_sha256=hashes.pop()))
  print(json.dumps(dict(stage='paired_storage_comparison_complete',source=key,index=index,raw_bytes=len(raw))),flush=True)
 checks=[]
 for label,codec,fn in [('original',old,f),('candidate',new,g)]:
  state=new_state(codec);value={'items':[1,2,3],'kind':'software-control'}
  state.db.execute('SAVEPOINT probe');fn(state,value);state.db.execute('ROLLBACK TO probe');state.db.execute('RELEASE probe')
  assert all(not rows for rows in tables(state.db).values());checks.append(label+'_outer_rollback_preserved')
  pin=fn(state,value);state.db.execute('UPDATE priority_probe_witnesses SET raw_bytes=raw_bytes+1 WHERE sha=?',(pin,))
  try:fn(state,value)
  except ValueError:checks.append(label+'_reject_corrupt_existing_witness')
  else:raise AssertionError('accepted corrupt witness')
  try:fn(state,{'bad':float('nan')})
  except ValueError:checks.append(label+'_reject_nonfinite_JSON')
  else:raise AssertionError('accepted nonfinite JSON')
  state.db.close()
 # Public SHA-only API stays compatible with original callers.
 state=new_state(new);assert isinstance(new.store(state.db,{'x':[]}),str);state.db.close();checks.append('original_SHA_only_store_API_preserved')
 total={label:sum(statistics.median(r['complete_method_seconds'][label]) for r in results) for label in ('original','candidate')}
 duplicate_total={label:sum(statistics.median(r['existing_witness_seconds'][label]) for r in results) for label in ('original','candidate')}
 report=dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),sources=sources,comparisons=results,paired_repetitions=3,original_and_candidate_source_pins=pins,
  sum_paired_median_seconds=total,existing_witness_sum_paired_median_seconds=duplicate_total,observed_storage_method_reduction_fraction=1-total['candidate']/total['original'],
  controls=checks,scope='Local storage software microbenchmark on six real archived witnesses only. No model/replay/label computation; no full teacher speed claim.',
  CPU_environment='local macOS single process; not A100 performance acceptance',teacher_modified=False,full_teacher_targets_verified=False,scientific_acceptance=False)
 (D/'real-witness-storage-comparison.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps({k:v for k,v in report.items() if k not in ('sources','comparisons','original_and_candidate_source_pins')}))
if __name__=='__main__':main()
