"""Read terminal audit artifacts fully and independently rejoin report coverage."""
import datetime,hashlib,json,tarfile,zipfile
from pathlib import Path
from urllib.parse import urlsplit
import requests
from clearml import Task
from clearml.backend_api.session import Session
HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]/'recovery2027-a100-restart-20261020/full-replay-candidate'
import sys,inspect
sys.path.insert(0,str(BASE))

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024**2),b''):h.update(b)
 return h.hexdigest()

def frozen_events(job):
 # Parse the exact bytes whose digest was checked, avoiding a second file read.
 raw=Path(job['events_path']).read_bytes();spec=job['plan']['events']
 assert len(raw)==spec['bytes'] and hashlib.sha256(raw).hexdigest()==spec['sha256'], 'Frozen event bytes differ'
 return json.loads(raw)['events']

def main():
 s=json.loads((HERE/'replacement-submission.json').read_text());t=Task.get_task(task_id=s['task_id'])
 assert str(t.status) in ('completed','failed','stopped'),'Preserve running audit'
 assert hashlib.sha256(t.data.script.diff.encode()).hexdigest()==s['plan']['runner_sha256']
 assert json.loads(t.get_parameters()['General/plan'])==s['plan']
 root=Path('/Volumes/Data/test/recover-before-fuse/full46-CPU-output-terminal-20261021')/t.id;root.mkdir(parents=True,exist_ok=True)
 rows={}
 with requests.Session() as http:
  http.headers.update(Session().add_auth_headers({}))
  for key in ('full-output-input-admission','full-output-entry-report','full-factor-report','full-semantic-coverage','verification-reports','full-output-failure','verification-failure-reports'):
   if key not in t.artifacts:continue
   a=t.artifacts[key];u=urlsplit(a.url);assert u.scheme=='http' and u.netloc in ('10.100.34.118:8081','10.100.35.118:8081')
   path=root/(key+('.archive' if key in ('verification-reports','verification-failure-reports') else '.json'))
   if not path.exists():
    partial=path.with_name(path.name+'.partial')
    with http.get(a.url,headers={'Accept-Encoding':'identity'},stream=True,timeout=(15,120),allow_redirects=False) as q:
     q.raise_for_status();assert q.headers.get('Content-Encoding','identity')=='identity';size=0
     with partial.open('xb') as f:
      for b in q.iter_content(1024**2):size+=len(b);assert size<=a.size;f.write(b)
    assert size==a.size and sha(partial)==a.hash;partial.rename(path)
   assert path.stat().st_size==a.size and sha(path)==a.hash
   rows[key]=dict(path=str(path),bytes=a.size,sha256=a.hash)
 members={};reports={}
 for key in ('verification-reports','verification-failure-reports'):
  if key not in rows:continue
  path=Path(rows[key]['path'])
  def read(name,stream):
   assert not Path(name).is_absolute() and '..' not in Path(name).parts and name not in members
   h=hashlib.sha256();size=0;chunks=[];is_report=Path(name).name.startswith(('semantic-','factor-')) and name.endswith('.json')
   for b in iter(lambda:stream.read(1024**2),b''):
    h.update(b);size+=len(b)
    if is_report:chunks.append(b)
   members[name]=dict(bytes=size,sha256=h.hexdigest())
   if is_report:
    basename=Path(name).name;assert basename not in reports;reports[basename]=json.loads(b''.join(chunks))
  if zipfile.is_zipfile(path):
   with zipfile.ZipFile(path) as a:
    for item in a.infolist():
     if item.is_dir():continue
     with a.open(item) as f:read(item.filename,f)
  else:
   with tarfile.open(path,'r|*') as a:
    for item in a:
     if item.isdir():continue
     assert item.isfile()
     with a.extractfile(item) as f:read(item.name,f)
 passed=False
 if str(t.status)=='completed':
  assert all(k in rows for k in ('full-output-entry-report','full-factor-report','full-semantic-coverage','verification-reports'))
  entry=json.loads(Path(rows['full-output-entry-report']['path']).read_text());assert entry['task_id']==t.id and entry['full_pipeline_returned'] is True
  factors=json.loads(Path(rows['full-factor-report']['path']).read_text());coverage=json.loads(Path(rows['full-semantic-coverage']['path']).read_text())
  envelope=json.loads((HERE/'full-output-job.json').read_text());assert sha(HERE/'full-output-job.json')==s['plan']['job_artifact']['sha256'];job=envelope['job']
  assert all(sha(p)==pin for p,pin in job['source_files'].items())
  groups={}
  for e in frozen_events(job):groups.setdefault(e['sequence_id'],[]).append(e)
  semantics={sid:reports['semantic-'+sid+'.json'] for sid in groups}
  import join_semantic_reports as joining
  # Validate replacement provenance, not just a success flag.
  assert entry['optimization']['sources']==s['plan']['optimized_sources']
  assert entry['optimization']['workers']==8
  assert entry['optimization']['atol']==entry['optimization']['rtol']==1e-8
  preserved=HERE/'preserved-reports.tar.gz'
  assert sha(preserved)==s['plan']['preserved_reports']['sha256']
  with tarfile.open(preserved) as archive:
   old={Path(m.name).name:json.loads(archive.extractfile(m).read()) for m in archive if m.isfile() and m.name.startswith('verification/semantic-') and '/' not in m.name[len('verification/'): ]}
  from report_provenance import validate
  for sid,report in semantics.items():
   validate(report,old_report=old.get('semantic-'+sid+'.json'),old_task=s['old_task'],optimized_sha=s['plan']['optimized_sources']['optimized_fresh.py'])
  source=inspect.getsource(joining.join).replace('all_five_frozen_oracles_returned','all_five_independent_oracles_returned')
  namespace=dict(vars(joining));exec(compile(source,'independent_optimized_coverage','exec'),namespace);join=namespace['join']
  recomputed=join(factors,semantics,plan=job['plan'],groups=groups,verifier_sha256=job['source_files'][str(BASE/'streamed_CPU_pipeline.py')])
  assert all(coverage[k]==v for k,v in recomputed.items()) and entry['result']==recomputed
  assert sum(r['factor_rows'] for r in factors['sequences'])==225177
  for row in factors['sequences']:assert reports['factor-'+row['sequence']+'.json']==row
  passed=True
 out=dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),task_id=t.id,status=str(t.status),artifacts=rows,archive_members=members,full_registered_bytes_read_back=True,all46_factor_and_five_oracle_report_coverage_readback=passed,full_scientific_acceptance=False,automatic_retry=False)
 (HERE/'full-CPU-output-terminal-readback-20261021.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k not in ('artifacts','archive_members')}))
if __name__=='__main__':main()
